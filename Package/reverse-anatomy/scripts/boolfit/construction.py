"""Generic construction diagram, structured spec, PNG preview, and 4-panel compare exporter for boolfit.

Produces:
  - construction.svg  (layered semantic SVG: Background, Logo, Axes, ExtensionLines,
                       CirclesKeep, CirclesCut, Dimensions, Formula)
  - construction.png  (rendered via resvg_py with cairosvg fallback)
  - spec.json         (measured initial/tuned vs regularised radii, module u,
                       parallel straight-edge widths/gaps, roles, formula)
  - compare.png       (4-panel: Original RGB | Extracted Mask | Rebuilt Logo | Overlay)
"""
from __future__ import annotations

import html
import json
import math
import os
import textwrap
from typing import Any

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# 1. Symbolic AST tracer for spec.program(S, U, I, D)
# ---------------------------------------------------------------------------

class _Expr:
    def __init__(self, op: str, args: list[Any]):
        self.op = op      # "S", "U", "I", "D"
        self.args = args  # [name] for S; [child, ...] for U/I; [a, b] for D


def trace_program(spec) -> tuple[dict[str, str], str]:
    """Symbolically execute `spec.program(S, U, I, D)` to infer primitive roles and formula string.

    Returns
    -------
    roles : dict[str, str]
        Mapping from expanded primitive name -> "keep" | "cut" | "both".
    formula : str
        Human-readable boolean formula string using union/intersect/difference notation.
    """
    def S(name: str) -> _Expr:
        return _Expr("S", [str(name)])

    def U(a: _Expr, b: _Expr) -> _Expr:
        items = (a.args if a.op == "U" else [a]) + (b.args if b.op == "U" else [b])
        return _Expr("U", items)

    def I(a: _Expr, b: _Expr) -> _Expr:
        items = (a.args if a.op == "I" else [a]) + (b.args if b.op == "I" else [b])
        return _Expr("I", items)

    def D(a: _Expr, b: _Expr) -> _Expr:
        return _Expr("D", [a, b])

    root = spec.program(S, U, I, D)

    role_sets: dict[str, set[str]] = {}

    def walk(node: _Expr, polarity: int) -> None:
        if node.op == "S":
            name = node.args[0]
            role_sets.setdefault(name, set()).add("keep" if polarity > 0 else "cut")
        elif node.op in ("U", "I"):
            for ch in node.args:
                walk(ch, polarity)
        elif node.op == "D":
            walk(node.args[0], polarity)
            walk(node.args[1], -polarity)

    walk(root, +1)

    roles: dict[str, str] = {}
    for name, rset in role_sets.items():
        if rset == {"keep"}:
            roles[name] = "keep"
        elif rset == {"cut"}:
            roles[name] = "cut"
        else:
            roles[name] = "both"

    def fmt(node: _Expr, parent_op: str | None = None, is_rhs: bool = False) -> str:
        if node.op == "S":
            return node.args[0]
        if node.op == "U":
            s = " \u222a ".join(fmt(c, "U") for c in node.args)
            need_p = parent_op in ("I", "D")
            return f"({s})" if need_p else s
        if node.op == "I":
            s = " \u2229 ".join(fmt(c, "I") for c in node.args)
            need_p = (parent_op == "D" and is_rhs)
            return f"({s})" if need_p else s
        if node.op == "D":
            left = fmt(node.args[0], "D", is_rhs=False)
            right = fmt(node.args[1], "D", is_rhs=True)
            s = f"{left} \u2212 {right}"
            need_p = parent_op in ("I",) or (parent_op == "D" and is_rhs)
            return f"({s})" if need_p else s
        return ""

    return roles, fmt(root)


# ---------------------------------------------------------------------------
# 2. Geometric analysis: radii clustering, parallel half-planes, module u
# ---------------------------------------------------------------------------

def _cluster_radii(circles: dict[str, tuple[float, float, float]], tol_rel: float = 0.03, tol_abs: float = 2.5):
    """Group circles with equal/reused radii."""
    items = sorted(((r, name) for name, (_, _, r) in circles.items()), key=lambda x: -x[0])
    clusters: list[dict[str, Any]] = []
    for r, name in items:
        placed = False
        for cl in clusters:
            mean_r = cl["_sum"] / len(cl["members"])
            if abs(r - mean_r) <= max(tol_abs, tol_rel * mean_r):
                cl["members"].append(name)
                cl["_sum"] += r
                placed = True
                break
        if not placed:
            clusters.append({"members": [name], "_sum": r})

    groups = []
    prim_to_group = {}
    for idx, cl in enumerate(clusters, start=1):
        gname = f"R{idx}"
        mean_r = cl["_sum"] / len(cl["members"])
        members = sorted(cl["members"])
        groups.append({
            "group": gname,
            "radius_px": round(mean_r, 2),
            "count": len(members),
            "members": members,
        })
        for m in members:
            prim_to_group[m] = (gname, mean_r)
    return groups, prim_to_group


def _line_canonical(px: float, py: float, ang_deg: float) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Return canonical (theta_mod_180, unit_dir, unit_normal, signed_offset)."""
    theta = ang_deg % 180.0
    if abs(theta - 180.0) < 1e-6:
        theta = 0.0
    rad = math.radians(theta)
    d = np.array([math.cos(rad), math.sin(rad)], dtype=float)
    n = np.array([-d[1], d[0]], dtype=float)  # perpendicular
    # Canonical normal sign: prefer +x, else +y
    if n[0] < -1e-6 or (abs(n[0]) <= 1e-6 and n[1] < 0):
        n = -n
        d = -d
    s = float(px * n[0] + py * n[1])
    return theta, d, n, s


def _angle_diff_180(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def _analyze_parallel_halfplanes(
    halfplanes: dict[str, tuple[float, float, float]],
    rebuilt_mask: np.ndarray | None = None,
    logo_bbox: tuple[float, float, float, float] | None = None,
) -> list[dict[str, Any]]:
    """Detect parallel half-plane families and measure consecutive widths and gaps."""
    if len(halfplanes) < 2:
        return []

    parsed = []
    for name, (px, py, ang) in halfplanes.items():
        theta, d, n, s = _line_canonical(px, py, ang)
        parsed.append({"name": name, "px": px, "py": py, "ang": ang, "theta": theta, "d": d, "n": n, "s": s})

    families: list[list[dict[str, Any]]] = []
    for item in parsed:
        placed = False
        for fam in families:
            if _angle_diff_180(item["theta"], fam[0]["theta"]) <= 2.5:
                fam.append(item)
                placed = True
                break
        if not placed:
            families.append([item])

    results = []
    H, W = rebuilt_mask.shape[:2] if rebuilt_mask is not None else (0, 0)
    bx0, by0, bx1, by1 = logo_bbox if logo_bbox is not None else (0.0, 0.0, float(W), float(H))
    cx_b, cy_b = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
    span_b = max(bx1 - bx0, by1 - by0, 1.0)

    for fam in families:
        if len(fam) < 2:
            continue
        # Re-project onto mean canonical normal of the family
        n0 = fam[0]["n"]
        d0 = fam[0]["d"]
        ang_mean = float(np.degrees(math.atan2(d0[1], d0[0])) % 180.0)
        for it in fam:
            it["s_proj"] = float(it["px"] * n0[0] + it["py"] * n0[1])

        # Deduplicate coincident lines (within 2.0 px)
        fam.sort(key=lambda x: x["s_proj"])
        unique_lines = []
        for it in fam:
            if unique_lines and abs(it["s_proj"] - unique_lines[-1]["s_proj"]) < 2.0:
                unique_lines[-1]["names"].append(it["name"])
            else:
                unique_lines.append({"names": [it["name"]], "s_proj": it["s_proj"], "px": it["px"], "py": it["py"]})

        if len(unique_lines) < 2:
            continue

        intervals = []
        for a, b in zip(unique_lines, unique_lines[1:]):
            dist = float(b["s_proj"] - a["s_proj"])
            if dist < 2.0:
                continue
            kind = "span"
            if rebuilt_mask is not None and H > 0 and W > 0:
                # Sample along the midline between a and b near the half-planes' anchor span to classify width vs gap
                s_mid = 0.5 * (a["s_proj"] + b["s_proj"])
                ta = float(a["px"] * d0[0] + a["py"] * d0[1])
                tb = float(b["px"] * d0[0] + b["py"] * d0[1])
                t_center = 0.5 * (ta + tb)
                t_half = max(0.12 * span_b, abs(tb - ta) * 0.6)
                ts = np.linspace(t_center - t_half, t_center + t_half, 21)
                pts = s_mid * n0[None, :] + ts[:, None] * d0[None, :]
                xs = np.round(pts[:, 0]).astype(int)
                ys = np.round(pts[:, 1]).astype(int)
                valid = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
                if valid.any():
                    occ = float(rebuilt_mask[ys[valid], xs[valid]].mean())
                    kind = "width" if occ >= 0.35 else "gap"

            intervals.append({
                "from": "/".join(a["names"]),
                "to": "/".join(b["names"]),
                "s_from": round(a["s_proj"], 2),
                "s_to": round(b["s_proj"], 2),
                "distance_px": round(dist, 2),
                "kind": kind,
            })

        if intervals:
            results.append({
                "angle_deg": round(ang_mean, 2),
                "normal": [round(float(n0[0]), 4), round(float(n0[1]), 4)],
                "dir": [round(float(d0[0]), 4), round(float(d0[1]), 4)],
                "line_count": len(unique_lines),
                "lines": [{"names": u["names"], "offset_px": round(u["s_proj"], 2)} for u in unique_lines],
                "intervals": intervals,
            })

    return results


def _infer_module_u(radii_groups: list[dict], parallel_families: list[dict], canvas_size: float = 640.0) -> float | None:
    """Infer a common design module `u` (px) if radii and/or straight intervals quantize cleanly."""
    dims = []
    for fam in parallel_families:
        for iv in fam["intervals"]:
            if iv["distance_px"] >= 12.0:
                dims.append(iv["distance_px"])
    for rg in radii_groups:
        if rg["radius_px"] >= 12.0:
            dims.append(rg["radius_px"])

    if len(dims) < 3:
        return None

    arr = np.array(dims, dtype=float)
    min_d = float(arr.min())
    max_d = float(arr.max())
    min_u = max(16.0, 0.035 * canvas_size)

    # Generate candidate module values u from divisors 1..6 of each dimension
    cands = set()
    for d in dims:
        for k in range(1, 7):
            u = d / k
            if min_u <= u <= min_d * 1.05 and max_d / u <= 12.0:
                cands.add(round(u, 3))

    best_u = None
    best_score = None
    for u in sorted(cands, reverse=True):  # prefer largest clean module
        mults = np.maximum(np.round(arr / u), 1.0)
        u_opt = float(np.sum(arr * mults) / np.sum(mults * mults))
        if u_opt < min_u or max_d / u_opt > 12.0:
            continue
        abs_err = np.abs(arr - mults * u_opt)
        rel_err = abs_err / np.maximum(arr, 1.0)
        good = (rel_err <= 0.025) | (abs_err <= 1.8)
        frac = float(good.mean())
        if frac >= 0.90 and float(rel_err.mean()) <= 0.015:
            sc = (round(frac, 2), round(u_opt, 1), -float(rel_err.mean()))
            if best_score is None or sc > best_score:
                best_score = sc
                best_u = u_opt

    return round(best_u, 2) if best_u is not None else None


# ---------------------------------------------------------------------------
# 3. Structured spec.json builder
# ---------------------------------------------------------------------------

def build_spec_data(
    spec,
    Q_init: dict[str, tuple],
    Q_tuned: dict[str, tuple],
    roles: dict[str, str],
    formula: str,
    iou_start: float,
    iou_tuned: float,
    light: bool,
    mask_fg_ratio: float,
    rebuilt_mask: np.ndarray | None = None,
    logo_bbox: tuple[float, float, float, float] | None = None,
    fillet_qa: dict[str, Any] | None = None,
    alignment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble structured `spec.json` data with measured vs regularised values."""
    circles = {k: tuple(v[1:]) for k, v in Q_tuned.items() if v[0] == "c"}
    halfplanes = {k: tuple(v[1:]) for k, v in Q_tuned.items() if v[0] == "h"}
    fix_set = set(getattr(spec, "FIX", set()))
    rot_sym = getattr(spec, "ROT_SYMMETRY", None)

    radii_groups, prim_to_group = _cluster_radii(circles)
    parallel_families = _analyze_parallel_halfplanes(halfplanes, rebuilt_mask=rebuilt_mask, logo_bbox=logo_bbox)
    canvas_sz = float(max(rebuilt_mask.shape[:2])) if rebuilt_mask is not None else 640.0
    module_u = _infer_module_u(radii_groups, parallel_families, canvas_size=canvas_sz)

    # Annotate radii_groups with module multiples if module_u found
    for rg in radii_groups:
        if module_u:
            m = max(1, int(round(rg["radius_px"] / module_u)))
            err = abs(rg["radius_px"] - m * module_u) / max(rg["radius_px"], 1.0)
            if err <= 0.045:
                rg["regularised_radius_px"] = round(m * module_u, 2)
                rg["module_multiple"] = f"{m}u"
            else:
                rg["regularised_radius_px"] = rg["radius_px"]
                rg["module_multiple"] = None
        else:
            rg["regularised_radius_px"] = rg["radius_px"]
            rg["module_multiple"] = None

    # Annotate parallel_families intervals with ratios & module multiples
    for fam in parallel_families:
        min_iv = min(iv["distance_px"] for iv in fam["intervals"])
        for iv in fam["intervals"]:
            iv["ratio_to_min"] = round(iv["distance_px"] / max(min_iv, 1e-6), 2)
            if module_u:
                m = max(1, int(round(iv["distance_px"] / module_u)))
                err = abs(iv["distance_px"] - m * module_u) / max(iv["distance_px"], 1.0)
                if err <= 0.045:
                    iv["regularised_px"] = round(m * module_u, 2)
                    iv["module_multiple"] = f"{m}u"
                else:
                    iv["regularised_px"] = iv["distance_px"]
                    iv["module_multiple"] = None

    # Per-primitive measured (initial & tuned) vs regularised
    prims_out: dict[str, Any] = {}
    for name, val_t in Q_tuned.items():
        val_i = Q_init.get(name, val_t)
        ptype = val_t[0]
        init_nums = [round(float(x), 2) for x in val_i[1:]]
        tuned_nums = [round(float(x), 2) for x in val_t[1:]]
        delta_nums = [round(float(t - i), 2) for i, t in zip(val_i[1:], val_t[1:])]
        base_name = name[:-2] + "_L" if name.endswith("_R") and (name[:-2] + "_L") in fix_set else name
        if rot_sym is not None and "_" in name:
            prefix, suffix = name.rsplit("_", 1)
            if suffix.isdigit() and 1 <= int(suffix) < int(rot_sym[2]) and f"{prefix}_0" in fix_set:
                base_name = f"{prefix}_0"

        entry: dict[str, Any] = {
            "type": "circle" if ptype == "c" else "halfplane",
            "role": roles.get(name, "keep"),
            "fixed": (name in fix_set) or (base_name in fix_set),
            "initial": init_nums,
            "tuned": tuned_nums,
            "delta": delta_nums,
        }
        if ptype == "c":
            gname, mean_r = prim_to_group[name]
            reg_r = mean_r
            mod_str = None
            if module_u:
                m = max(1, int(round(mean_r / module_u)))
                if abs(mean_r - m * module_u) / max(mean_r, 1.0) <= 0.045:
                    reg_r = round(m * module_u, 2)
                    mod_str = f"{m}u"
            entry["regularised"] = {
                "cx": round(float(val_t[1]), 2),
                "cy": round(float(val_t[2]), 2),
                "r": round(float(reg_r), 2),
                "radius_group": gname,
                "module_multiple": mod_str,
            }
        else:
            # Snap angles within 1.5 deg of cardinal/45-deg multiples for regularised view
            ang = float(val_t[3])
            snap_ang = round(ang / 15.0) * 15.0
            reg_ang = snap_ang if abs(ang - snap_ang) <= 1.5 else round(ang, 2)
            entry["regularised"] = {
                "px": round(float(val_t[1]), 2),
                "py": round(float(val_t[2]), 2),
                "angle_deg": round(float(reg_ang), 2),
            }
        prims_out[name] = entry

    rot_out = None
    if rot_sym is not None:
        rot_out = {
            "cx": round(float(rot_sym[0]), 2),
            "cy": round(float(rot_sym[1]), 2),
            "n": int(rot_sym[2]),
        }

    return {
        "iou_start": round(float(iou_start), 4),
        "iou_tuned": round(float(iou_tuned), 4),
        "axis": round(float(spec.AXIS), 2) if getattr(spec, "AXIS", None) is not None else None,
        "rot_symmetry": rot_out,
        "light": bool(light),
        "mask_fg_ratio": round(float(mask_fg_ratio), 6),
        "formula": formula,
        "circle_count": len(circles),
        "halfplane_count": len(halfplanes),
        "unique_radii_count": len(radii_groups),
        "module_u_px": module_u,
        "alignment": alignment,
        "fillet_qa": fillet_qa if fillet_qa is not None else {},
        "primitives": prims_out,
        "radii_groups": radii_groups,
        "straight_edges": {
            "module_u_px": module_u,
            "parallel_families": parallel_families,
        },
    }


# ---------------------------------------------------------------------------
# 4. Layered construction.svg builder
# ---------------------------------------------------------------------------

def _clip_line_to_rect(px: float, py: float, dx: float, dy: float, x0: float, y0: float, x1: float, y1: float):
    """Clip an infinite line p + t*d to axis-aligned box [x0, x1] x [y0, y1]."""
    ts = []
    if abs(dx) > 1e-9:
        for xb in (x0, x1):
            t = (xb - px) / dx
            y = py + t * dy
            if y0 - 1e-6 <= y <= y1 + 1e-6:
                ts.append((t, xb, y))
    if abs(dy) > 1e-9:
        for yb in (y0, y1):
            t = (yb - py) / dy
            x = px + t * dx
            if x0 - 1e-6 <= x <= x1 + 1e-6:
                ts.append((t, x, yb))
    if len(ts) < 2:
        return None
    ts.sort(key=lambda z: z[0])
    a, b = ts[0], ts[-1]
    if math.hypot(b[1] - a[1], b[2] - a[2]) < 1.0:
        return None
    return (a[1], a[2]), (b[1], b[2])


def _line_intersection(p1, d1, p2, d2):
    det = d1[0] * (-d2[1]) - d1[1] * (-d2[0])
    if abs(det) < 1e-6:
        return None
    rhs = (p2[0] - p1[0], p2[1] - p1[1])
    t = (rhs[0] * (-d2[1]) - rhs[1] * (-d2[0])) / det
    return (p1[0] + t * d1[0], p1[1] + t * d1[1])


def _place_label(
    cx: float,
    cy: float,
    r: float,
    text: str,
    font_size: float,
    occupied: list[tuple[float, float, float, float]],
    bounds: tuple[float, float, float, float],
) -> tuple[float, float]:
    """Greedy 2D bounding-box collision-avoiding label placer near circle center or rim."""
    tw = max(len(text) * font_size * 0.58, font_size * 2.0)
    th = font_size * 1.25
    bx0, by0, bx1, by1 = bounds

    def fits(x: float, y: float) -> bool:
        x0, y0, x1, y1 = x, y - th * 0.85, x + tw, y + th * 0.25
        if x0 < bx0 + 4 or x1 > bx1 - 4 or y0 < by0 + 4 or y1 > by1 - 4:
            return False
        for ox0, oy0, ox1, oy1 in occupied:
            if not (x1 + 3 < ox0 or x0 - 3 > ox1 or y1 + 2 < oy0 or y0 - 2 > oy1):
                return False
        return True

    # Candidate positions: around center first, then along the circle rim
    cands = []
    off = font_size * 0.7
    for sx, sy in [(off, -off * 0.6), (off, th), (-tw - off, -off * 0.6), (-tw - off, th)]:
        cands.append((cx + sx, cy + sy))
    for deg in (315, 45, 225, 135, 0, 180, 270, 90):
        rad = math.radians(deg)
        rr = min(r + off, max(r * 0.65, off * 2.0))
        px = cx + rr * math.cos(rad)
        py = cy + rr * math.sin(rad)
        if math.cos(rad) < -0.2:
            px -= tw
        cands.append((px, py))
    # Fallback vertical nudge grid
    for step in range(1, 8):
        cands.append((cx + off, cy - off - step * th * 1.1))
        cands.append((cx + off, cy + off + step * th * 1.1))

    chosen = None
    for x, y in cands:
        if fits(x, y):
            chosen = (x, y)
            break
    if chosen is None:
        # Clamp inside drawing bounds
        x = min(max(cx + off, bx0 + 6), max(bx0 + 6, bx1 - tw - 6))
        y = min(max(cy - off, by0 + th + 6), max(by0 + th + 6, by1 - 6))
        chosen = (x, y)

    x, y = chosen
    occupied.append((x, y - th * 0.85, x + tw, y + th * 0.25))
    return chosen


def render_construction_svg(
    W: int,
    H: int,
    logo_d: str,
    spec,
    Q_tuned: dict[str, tuple],
    spec_data: dict[str, Any],
    logo_bbox: tuple[float, float, float, float] | None = None,
) -> str:
    """Generate a clean, unclipped, multi-layered `construction.svg` string."""
    S = max(W, H, 200)
    pad_l = max(56.0, 0.14 * S)
    pad_t = max(48.0, 0.12 * S)
    pad_b = max(68.0, 0.16 * S)
    pad_r = max(48.0, 0.12 * S)
    legend_w = max(210.0, 0.36 * S)

    # Drawing canvas bounds in original logo coordinates
    draw_x0 = -pad_l
    draw_y0 = -pad_t
    draw_x1 = W + pad_r
    draw_y1 = H + pad_b
    draw_w = draw_x1 - draw_x0
    draw_h = draw_y1 - draw_y0

    # Fonts & stroke weights scaled cleanly to image size
    sw_main = max(1.0, S / 420.0)
    sw_thin = max(0.8, S / 560.0)
    fs_label = max(9.5, S / 52.0)
    fs_dim = max(10.0, S / 48.0)
    fs_hdr = max(11.5, S / 42.0)
    fs_formula = max(10.5, S / 48.0)

    # Prepare footer text lines to size the footer box cleanly
    formula_str = spec_data["formula"]
    total_w = draw_w + legend_w + max(24.0, 0.04 * S)
    chars_per_line = max(48, int((total_w - 40.0) / (fs_formula * 0.56)))
    formula_lines = textwrap.wrap(f"Formula: {formula_str}", width=chars_per_line) or ["Formula: (empty)"]
    if len(formula_lines) > 4:
        formula_lines = formula_lines[:3] + [formula_lines[3][: max(10, chars_per_line - 3)] + "..."]

    footer_line_h = fs_formula * 1.45
    footer_h = max(62.0, fs_hdr * 1.8 + len(formula_lines) * footer_line_h + 24.0)

    vb_x0 = draw_x0
    vb_y0 = draw_y0
    vb_w = total_w
    vb_h = draw_h + footer_h + max(16.0, 0.03 * S)

    # Actual logo bbox inside [0, W] x [0, H]
    bx0, by0, bx1, by1 = logo_bbox if logo_bbox is not None else (0.0, 0.0, float(W), float(H))
    ext_margin = max(26.0, 0.09 * S)
    ex0 = max(draw_x0 + 8.0, bx0 - ext_margin)
    ey0 = max(draw_y0 + 8.0, by0 - ext_margin)
    ex1 = min(draw_x1 - 8.0, bx1 + ext_margin)
    ey1 = min(draw_y1 - 8.0, by1 + ext_margin)

    axis = getattr(spec, "AXIS", None)
    rot_sym = getattr(spec, "ROT_SYMMETRY", None)
    circles = {k: tuple(v[1:]) for k, v in Q_tuned.items() if v[0] == "c"}
    halfplanes = {k: tuple(v[1:]) for k, v in Q_tuned.items() if v[0] == "h"}
    prims_meta = spec_data["primitives"]

    def _is_rot_copy(name: str) -> bool:
        if rot_sym is None or "_" not in name:
            return False
        prefix, suffix = name.rsplit("_", 1)
        return suffix.isdigit() and 1 <= int(suffix) < int(rot_sym[2]) and f"{prefix}_0" in circles

    # --- Layer: Background ---
    bg_elems = [
        f'<rect x="{vb_x0:.1f}" y="{vb_y0:.1f}" width="{vb_w:.1f}" height="{vb_h:.1f}" fill="#ffffff"/>',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#fcfcfd" stroke="#e2e8f0" stroke-width="{sw_thin:.2f}"/>',
    ]

    # --- Layer: Logo ---
    logo_elems = [
        f'<path d="{logo_d}" fill="#1e293b" fill-opacity="0.22" stroke="#0f172a" stroke-opacity="0.50" '
        f'stroke-width="{sw_thin:.2f}" fill-rule="evenodd"/>'
    ]

    # --- Layer: Axes ---
    axes_elems = []
    if axis is not None:
        axes_elems.append(
            f'<line x1="{axis:.2f}" y1="{draw_y0 + 18:.2f}" x2="{axis:.2f}" y2="{draw_y1 - 12:.2f}" '
            f'stroke="#7c3aed" stroke-width="{sw_main * 1.05:.2f}" stroke-dasharray="{sw_main * 6:.1f} {sw_main * 4:.1f}"/>'
        )
        axes_elems.append(
            f'<text x="{axis + 6:.2f}" y="{draw_y0 + 18 + fs_label:.2f}" font-family="Segoe UI, Arial, sans-serif" '
            f'font-size="{fs_label:.1f}" font-weight="600" fill="#7c3aed">AXIS x={axis:.1f}</text>'
        )
    if rot_sym is not None:
        rcx, rcy, n_fold = float(rot_sym[0]), float(rot_sym[1]), int(rot_sym[2])
        ray_len = max(bx1 - bx0, by1 - by0, S * 0.6) * 0.62
        for m in range(n_fold):
            ang_rad = math.radians(-90.0 + m * (360.0 / n_fold))
            rx_end = rcx + ray_len * math.cos(ang_rad)
            ry_end = rcy + ray_len * math.sin(ang_rad)
            # Clip ray cleanly to drawing bounds
            seg_r = _clip_line_to_rect(rcx, rcy, math.cos(ang_rad), math.sin(ang_rad), draw_x0 + 12, draw_y0 + 12, draw_x1 - 12, draw_y1 - 12)
            if seg_r is not None:
                # Pick endpoint in positive ray direction, capped at ray_len
                cands_r = [p for p in seg_r if (p[0] - rcx) * math.cos(ang_rad) + (p[1] - rcy) * math.sin(ang_rad) > 0]
                if cands_r:
                    ex_c, ey_c = cands_r[0]
                    if math.hypot(ex_c - rcx, ey_c - rcy) < ray_len:
                        rx_end, ry_end = ex_c, ey_c
            axes_elems.append(
                f'<line x1="{rcx:.2f}" y1="{rcy:.2f}" x2="{rx_end:.2f}" y2="{ry_end:.2f}" '
                f'stroke="#7c3aed" stroke-width="{sw_main * 1.05:.2f}" stroke-opacity="0.82" '
                f'stroke-dasharray="{sw_main * 6:.1f} {sw_main * 4:.1f}"/>'
            )
        # Center rotational marker
        rm_r = max(5.5, sw_main * 4.5)
        axes_elems.append(
            f'<circle cx="{rcx:.2f}" cy="{rcy:.2f}" r="{rm_r:.2f}" fill="#ffffff" fill-opacity="0.85" '
            f'stroke="#7c3aed" stroke-width="{sw_main * 1.3:.2f}"/>'
        )
        axes_elems.append(
            f'<circle cx="{rcx:.2f}" cy="{rcy:.2f}" r="{rm_r * 0.35:.2f}" fill="#7c3aed"/>'
        )
        lbl_rot = f"{n_fold}-fold Rot ({rcx:.0f}, {rcy:.0f})"
        axes_elems.append(
            f'<text x="{rcx + 8:.2f}" y="{max(draw_y0 + 18 + fs_label, rcy - ray_len + fs_label):.2f}" '
            f'font-family="Segoe UI, Arial, sans-serif" font-size="{fs_label:.1f}" font-weight="600" '
            f'fill="#7c3aed">{html.escape(lbl_rot)}</text>'
        )

    # --- Layer: ExtensionLines ---
    ext_elems = []
    hp_lines = []
    for name, (px, py, ang) in halfplanes.items():
        rad = math.radians(ang)
        dx, dy = math.cos(rad), math.sin(rad)
        hp_lines.append((name, (px, py), (dx, dy)))
        seg = _clip_line_to_rect(px, py, dx, dy, ex0, ey0, ex1, ey1)
        if seg is not None:
            (x1, y1), (x2, y2) = seg
            ext_elems.append(
                f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
                f'stroke="#0d9488" stroke-width="{sw_thin * 1.1:.2f}" stroke-opacity="0.78" '
                f'stroke-dasharray="{sw_main * 5:.1f} {sw_main * 3.5:.1f}"/>'
            )

    # Intersection markers (line-line, line-axis, line passing near circle center)
    inter_pts: list[tuple[float, float]] = []

    def add_inter(pt):
        if pt is None:
            return
        ix, iy = pt
        if not (ex0 - 2 <= ix <= ex1 + 2 and ey0 - 2 <= iy <= ey1 + 2):
            return
        for ox, oy in inter_pts:
            if math.hypot(ix - ox, iy - oy) < 4.0:
                return
        inter_pts.append((ix, iy))

    for i in range(len(hp_lines)):
        _, p1, d1 = hp_lines[i]
        # Line vs AXIS
        if axis is not None:
            add_inter(_line_intersection(p1, d1, (axis, 0.0), (0.0, 1.0)))
        # Line vs circle centers
        for _, (cx, cy, _) in circles.items():
            dist = abs((cx - p1[0]) * (-d1[1]) + (cy - p1[1]) * d1[0])
            if dist <= 2.5:
                add_inter((cx, cy))
        # Line vs other non-parallel lines
        for j in range(i + 1, len(hp_lines)):
            _, p2, d2 = hp_lines[j]
            add_inter(_line_intersection(p1, d1, p2, d2))

    mr = max(2.8, sw_main * 2.4)
    for ix, iy in inter_pts[:60]:
        ext_elems.append(
            f'<polygon points="{ix:.2f},{iy - mr:.2f} {ix + mr:.2f},{iy:.2f} {ix:.2f},{iy + mr:.2f} {ix - mr:.2f},{iy:.2f}" '
            f'fill="#f59e0b" fill-opacity="0.85" stroke="#ffffff" stroke-width="{sw_thin * 0.7:.2f}"/>'
        )

    # --- Layers: CirclesKeep (blue) & CirclesCut (red) ---
    keep_elems = []
    cut_elems = []
    occupied_boxes: list[tuple[float, float, float, float]] = []
    draw_bounds = (draw_x0, draw_y0, draw_x1, draw_y1)
    cross_r = max(3.2, sw_main * 2.8)

    # Label priority: draw all circles, prioritize labeling left-half, _0 base, and singleton circles first
    circle_order = sorted(
        circles.items(),
        key=lambda kv: (1 if (kv[0].endswith("_R") or _is_rot_copy(kv[0])) else 0, kv[1][2]),
    )

    for name, (cx, cy, r) in circle_order:
        role = prims_meta[name]["role"]
        is_cut = (role == "cut")
        col = "#d93829" if is_cut else "#1d6fd8"
        target_list = cut_elems if is_cut else keep_elems
        dash = f'{sw_main * 4.5:.1f} {sw_main * 3.0:.1f}'

        target_list.append(
            f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="none" stroke="{col}" '
            f'stroke-width="{sw_main * 1.15:.2f}" stroke-opacity="0.85" stroke-dasharray="{dash}"/>'
        )
        # Center crosshair (+) if center falls inside drawing bounds
        if draw_x0 <= cx <= draw_x1 and draw_y0 <= cy <= draw_y1:
            target_list.append(
                f'<path d="M{cx - cross_r:.2f},{cy:.2f}H{cx + cross_r:.2f}M{cx:.2f},{cy - cross_r:.2f}V{cy + cross_r:.2f}" '
                f'stroke="{col}" stroke-width="{sw_main:.2f}"/>'
            )

            # Skip redundant label on mirrored _R circles (when cluttered) or rotated _1.._{N-1} copies
            skip_lbl = (name.endswith("_R") and len(circles) > 10) or _is_rot_copy(name)
            if not skip_lbl:
                rg_tag = prims_meta[name]["regularised"].get("radius_group", "")
                mod_tag = prims_meta[name]["regularised"].get("module_multiple")
                lbl = f"{name} ({mod_tag})" if mod_tag else f"{name} r={r:.0f}"
                lx, ly = _place_label(cx, cy, r, lbl, fs_label, occupied_boxes, draw_bounds)
                tw_bg = len(lbl) * fs_label * 0.56 + 6.0
                th_bg = fs_label * 1.2
                target_list.append(
                    f'<rect x="{lx - 2.5:.1f}" y="{ly - fs_label * 0.92:.1f}" width="{tw_bg:.1f}" height="{th_bg:.1f}" '
                    f'rx="2.5" fill="#ffffff" fill-opacity="0.82"/>'
                )
                target_list.append(
                    f'<text x="{lx:.1f}" y="{ly:.1f}" font-family="Segoe UI, Arial, sans-serif" '
                    f'font-size="{fs_label:.1f}" font-weight="600" fill="{col}">{html.escape(lbl)}</text>'
                )

    # --- Layer: Dimensions (parallel straight-edge callouts + right-side Radius Legend) ---
    dim_elems = []
    tick = max(4.5, sw_main * 4.0)
    h_offset_idx = 0
    v_offset_idx = 0

    for fam in spec_data["straight_edges"]["parallel_families"]:
        ang = fam["angle_deg"]
        # Vertical lines (angle ~ 90 deg -> horizontal spacing along x)
        if abs(ang - 90.0) <= 5.0:
            y_dim = min(draw_y1 - 14.0, by1 + max(24.0, 0.055 * S) + h_offset_idx * (fs_dim * 2.2))
            h_offset_idx += 1
            for iv in fam["intervals"]:
                x1, x2 = iv["s_from"], iv["s_to"]
                col = "#1e293b" if iv["kind"] == "width" else "#b91c1c"
                txt = iv.get("module_multiple") or f"{iv['distance_px']:.0f}"
                dim_elems.append(
                    f'<line x1="{x1:.2f}" y1="{y_dim:.2f}" x2="{x2:.2f}" y2="{y_dim:.2f}" stroke="{col}" stroke-width="{sw_main:.2f}"/>'
                    f'<line x1="{x1:.2f}" y1="{y_dim - tick:.2f}" x2="{x1:.2f}" y2="{y_dim + tick:.2f}" stroke="{col}" stroke-width="{sw_main:.2f}"/>'
                    f'<line x1="{x2:.2f}" y1="{y_dim - tick:.2f}" x2="{x2:.2f}" y2="{y_dim + tick:.2f}" stroke="{col}" stroke-width="{sw_main:.2f}"/>'
                    f'<text x="{0.5 * (x1 + x2):.2f}" y="{y_dim - tick - 3:.2f}" text-anchor="middle" '
                    f'font-family="Segoe UI, Arial, sans-serif" font-size="{fs_dim:.1f}" font-weight="600" fill="{col}">{html.escape(txt)}</text>'
                )
        # Horizontal lines (angle ~ 0 deg -> vertical spacing along y)
        elif min(ang, 180.0 - ang) <= 5.0:
            x_dim = max(draw_x0 + 28.0, bx0 - max(24.0, 0.055 * S) - v_offset_idx * (fs_dim * 3.0))
            v_offset_idx += 1
            for iv in fam["intervals"]:
                y1, y2 = iv["s_from"], iv["s_to"]
                col = "#1e293b" if iv["kind"] == "width" else "#b91c1c"
                txt = iv.get("module_multiple") or f"{iv['distance_px']:.0f}"
                dim_elems.append(
                    f'<line x1="{x_dim:.2f}" y1="{y1:.2f}" x2="{x_dim:.2f}" y2="{y2:.2f}" stroke="{col}" stroke-width="{sw_main:.2f}"/>'
                    f'<line x1="{x_dim - tick:.2f}" y1="{y1:.2f}" x2="{x_dim + tick:.2f}" y2="{y1:.2f}" stroke="{col}" stroke-width="{sw_main:.2f}"/>'
                    f'<line x1="{x_dim - tick:.2f}" y1="{y2:.2f}" x2="{x_dim + tick:.2f}" y2="{y2:.2f}" stroke="{col}" stroke-width="{sw_main:.2f}"/>'
                    f'<text x="{x_dim - tick - 4:.2f}" y="{0.5 * (y1 + y2) + fs_dim * 0.35:.2f}" text-anchor="end" '
                    f'font-family="Segoe UI, Arial, sans-serif" font-size="{fs_dim:.1f}" font-weight="600" fill="{col}">{html.escape(txt)}</text>'
                )
        else:
            # Diagonal parallel pair: callout perpendicular across center
            n0 = np.array(fam["normal"], dtype=float)
            d0 = np.array(fam["dir"], dtype=float)
            cx_b, cy_b = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
            t_c = float(cx_b * d0[0] + cy_b * d0[1])
            for iv in fam["intervals"]:
                p1 = iv["s_from"] * n0 + t_c * d0
                p2 = iv["s_to"] * n0 + t_c * d0
                pm = 0.5 * (p1 + p2)
                col = "#1e293b" if iv["kind"] == "width" else "#b91c1c"
                txt = iv.get("module_multiple") or f"{iv['distance_px']:.0f}px"
                dim_elems.append(
                    f'<line x1="{p1[0]:.2f}" y1="{p1[1]:.2f}" x2="{p2[0]:.2f}" y2="{p2[1]:.2f}" stroke="{col}" stroke-width="{sw_main * 1.1:.2f}"/>'
                    f'<text x="{pm[0] + 6:.2f}" y="{pm[1] - 6:.2f}" font-family="Segoe UI, Arial, sans-serif" '
                    f'font-size="{fs_dim:.1f}" font-weight="600" fill="{col}">{html.escape(txt)}</text>'
                )

    # Right-hand Radius Legend inside `Dimensions`
    leg_x = draw_x1 + max(12.0, 0.02 * S)
    leg_y = draw_y0 + 12.0
    leg_box_h = draw_h - 24.0
    dim_elems.append(
        f'<rect x="{leg_x:.1f}" y="{leg_y:.1f}" width="{legend_w:.1f}" height="{leg_box_h:.1f}" '
        f'rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="{sw_thin:.2f}"/>'
    )
    cy_leg = leg_y + fs_hdr * 1.5
    dim_elems.append(
        f'<text x="{leg_x + 12:.1f}" y="{cy_leg:.1f}" font-family="Segoe UI, Arial, sans-serif" '
        f'font-size="{fs_hdr:.1f}" font-weight="700" fill="#0f172a">Construction Key</text>'
    )
    cy_leg += fs_label * 1.65

    # Swatch key
    for sw_col, sw_txt in [
        ("#1d6fd8", "Blue dashed: Keep / Unite"),
        ("#d93829", "Red dashed: Cut (Minus)"),
        ("#0d9488", "Teal dashed: Extension lines"),
    ]:
        dim_elems.append(
            f'<line x1="{leg_x + 12:.1f}" y1="{cy_leg - fs_label * 0.35:.1f}" x2="{leg_x + 30:.1f}" '
            f'y2="{cy_leg - fs_label * 0.35:.1f}" stroke="{sw_col}" stroke-width="{sw_main * 1.4:.2f}" '
            f'stroke-dasharray="{sw_main * 3.5:.1f} {sw_main * 2:.1f}"/>'
            f'<text x="{leg_x + 36:.1f}" y="{cy_leg:.1f}" font-family="Segoe UI, Arial, sans-serif" '
            f'font-size="{fs_label * 0.92:.1f}" fill="#334155">{sw_txt}</text>'
        )
        cy_leg += fs_label * 1.45

    if axis is not None:
        dim_elems.append(
            f'<line x1="{leg_x + 12:.1f}" y1="{cy_leg - fs_label * 0.35:.1f}" x2="{leg_x + 30:.1f}" '
            f'y2="{cy_leg - fs_label * 0.35:.1f}" stroke="#7c3aed" stroke-width="{sw_main * 1.4:.2f}" '
            f'stroke-dasharray="{sw_main * 4:.1f} {sw_main * 2.5:.1f}"/>'
            f'<text x="{leg_x + 36:.1f}" y="{cy_leg:.1f}" font-family="Segoe UI, Arial, sans-serif" '
            f'font-size="{fs_label * 0.92:.1f}" fill="#334155">Mirror Axis (x={axis:.1f})</text>'
        )
        cy_leg += fs_label * 1.45

    if rot_sym is not None:
        rcx, rcy, n_fold = float(rot_sym[0]), float(rot_sym[1]), int(rot_sym[2])
        rot_key_txt = f"{n_fold}-fold Rot. Sym. ({rcx:.0f}, {rcy:.0f})"
        dim_elems.append(
            f'<line x1="{leg_x + 12:.1f}" y1="{cy_leg - fs_label * 0.35:.1f}" x2="{leg_x + 30:.1f}" '
            f'y2="{cy_leg - fs_label * 0.35:.1f}" stroke="#7c3aed" stroke-width="{sw_main * 1.4:.2f}" '
            f'stroke-dasharray="{sw_main * 4:.1f} {sw_main * 2.5:.1f}"/>'
            f'<text x="{leg_x + 36:.1f}" y="{cy_leg:.1f}" font-family="Segoe UI, Arial, sans-serif" '
            f'font-size="{fs_label * 0.92:.1f}" fill="#334155">{html.escape(rot_key_txt)}</text>'
        )
        cy_leg += fs_label * 1.45

    cy_leg += fs_label * 0.4
    dim_elems.append(
        f'<line x1="{leg_x + 12:.1f}" y1="{cy_leg:.1f}" x2="{leg_x + legend_w - 12:.1f}" y2="{cy_leg:.1f}" '
        f'stroke="#e2e8f0" stroke-width="{sw_thin:.2f}"/>'
    )
    cy_leg += fs_hdr * 1.35

    mod_u = spec_data.get("module_u_px")
    rad_title = f"Radii Groups (u = {mod_u:.1f}px)" if mod_u else f"Radii Groups ({spec_data['unique_radii_count']} unique)"
    dim_elems.append(
        f'<text x="{leg_x + 12:.1f}" y="{cy_leg:.1f}" font-family="Segoe UI, Arial, sans-serif" '
        f'font-size="{fs_hdr * 0.92:.1f}" font-weight="700" fill="#0f172a">{html.escape(rad_title)}</text>'
    )
    cy_leg += fs_label * 1.55

    max_leg_y = leg_y + leg_box_h - fs_label * 2.8
    for rg in spec_data["radii_groups"]:
        if cy_leg > max_leg_y:
            dim_elems.append(
                f'<text x="{leg_x + 14:.1f}" y="{leg_y + leg_box_h - fs_label * 0.9:.1f}" font-family="Segoe UI, Arial, sans-serif" '
                f'font-size="{fs_label * 0.86:.1f}" fill="#64748b">... (+more in spec.json)</text>'
            )
            break
        # Determine dominant color of group
        g_roles = {prims_meta[m]["role"] for m in rg["members"]}
        dot_col = "#d93829" if g_roles == {"cut"} else ("#1d6fd8" if g_roles == {"keep"} else "#7c3aed")
        mod_part = f" ({rg['module_multiple']})" if rg.get("module_multiple") else ""
        names_preview = ", ".join(rg["members"][:3]) + ("..." if len(rg["members"]) > 3 else "")
        line_a = f"{rg['group']}: r={rg['radius_px']:.1f}px{mod_part} [x{rg['count']}]"
        dim_elems.append(
            f'<circle cx="{leg_x + 17:.1f}" cy="{cy_leg - fs_label * 0.35:.1f}" r="{max(3.2, fs_label * 0.28):.1f}" fill="{dot_col}"/>'
            f'<text x="{leg_x + 26:.1f}" y="{cy_leg:.1f}" font-family="Segoe UI, Arial, sans-serif" '
            f'font-size="{fs_label * 0.92:.1f}" font-weight="600" fill="#1e293b">{html.escape(line_a)}</text>'
        )
        cy_leg += fs_label * 1.15
        if cy_leg <= max_leg_y:
            dim_elems.append(
                f'<text x="{leg_x + 26:.1f}" y="{cy_leg:.1f}" font-family="Segoe UI, Arial, sans-serif" '
                f'font-size="{fs_label * 0.80:.1f}" fill="#64748b">{html.escape(names_preview)}</text>'
            )
            cy_leg += fs_label * 1.35

    # --- Layer: Formula (footer box) ---
    foot_x = draw_x0 + 10.0
    foot_y = draw_y1 + 6.0
    foot_w = vb_w - 20.0
    sym_parts = []
    if axis is not None:
        sym_parts.append(f"AXIS x={axis:.1f}")
    if rot_sym is not None:
        sym_parts.append(f"{int(rot_sym[2])}-fold Rotational Symmetry ({float(rot_sym[0]):.1f}, {float(rot_sym[1]):.1f})")
    axis_str = " + ".join(sym_parts) if sym_parts else "Asymmetric"
    mod_str = f"  |  Module u = {mod_u:.1f} px" if mod_u else ""
    meta_line = (
        f"Circles: {spec_data['circle_count']} ({spec_data['unique_radii_count']} unique radii)"
        f"  |  Lines: {spec_data['halfplane_count']}"
        f"  |  {axis_str}{mod_str}"
        f"  |  IoU: {spec_data['iou_start']:.3f} -> {spec_data['iou_tuned']:.3f}"
    )
    formula_elems = [
        f'<rect x="{foot_x:.1f}" y="{foot_y:.1f}" width="{foot_w:.1f}" height="{footer_h:.1f}" '
        f'rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="{sw_thin:.2f}"/>',
        f'<text x="{foot_x + 14:.1f}" y="{foot_y + fs_hdr * 1.55:.1f}" font-family="Segoe UI, Arial, sans-serif" '
        f'font-size="{fs_hdr * 0.94:.1f}" font-weight="700" fill="#0f172a">{html.escape(meta_line)}</text>',
    ]
    fy = foot_y + fs_hdr * 1.55 + footer_line_h * 1.1
    for fl in formula_lines:
        formula_elems.append(
            f'<text x="{foot_x + 14:.1f}" y="{fy:.1f}" font-family="Consolas, DejaVu Sans Mono, monospace" '
            f'font-size="{fs_formula:.1f}" fill="#334155">{html.escape(fl)}</text>'
        )
        fy += footer_line_h

    # Assemble clean layered SVG with clipPath for drawing area
    clip_rect = (
        f'<defs><clipPath id="drawClip">'
        f'<rect x="{draw_x0:.1f}" y="{draw_y0:.1f}" width="{draw_w:.1f}" height="{draw_h:.1f}"/>'
        f'</clipPath></defs>'
    )

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vb_x0:.1f} {vb_y0:.1f} {vb_w:.1f} {vb_h:.1f}" '
        f'width="{vb_w:.0f}" height="{vb_h:.0f}">\n'
        f'{clip_rect}\n'
        f'<g id="Background">\n  ' + "\n  ".join(bg_elems) + '\n</g>\n'
        f'<g id="Logo" clip-path="url(#drawClip)">\n  ' + "\n  ".join(logo_elems) + '\n</g>\n'
        f'<g id="Axes" clip-path="url(#drawClip)">\n  ' + "\n  ".join(axes_elems) + '\n</g>\n'
        f'<g id="ExtensionLines" clip-path="url(#drawClip)">\n  ' + "\n  ".join(ext_elems) + '\n</g>\n'
        f'<g id="CirclesKeep" clip-path="url(#drawClip)">\n  ' + "\n  ".join(keep_elems) + '\n</g>\n'
        f'<g id="CirclesCut" clip-path="url(#drawClip)">\n  ' + "\n  ".join(cut_elems) + '\n</g>\n'
        f'<g id="Dimensions">\n  ' + "\n  ".join(dim_elems) + '\n</g>\n'
        f'<g id="Formula">\n  ' + "\n  ".join(formula_elems) + '\n</g>\n'
        f'</svg>\n'
    )
    return svg


# ---------------------------------------------------------------------------
# 5. Cross-platform SVG -> PNG renderer (resvg_py primary, cairosvg fallback)
# ---------------------------------------------------------------------------

def render_svg_to_png(svg_path: str, png_path: str, width: int = 1200) -> tuple[bool, str]:
    """Render an SVG file to PNG using `resvg_py` (primary) or `cairosvg` (fallback)."""
    try:
        import resvg_py

        png_bytes = resvg_py.svg_to_bytes(svg_path=str(svg_path), width=int(width), background="#ffffff")
        with open(png_path, "wb") as f:
            f.write(png_bytes)
        return True, "resvg_py"
    except ImportError:
        pass
    except Exception as exc:  # noqa: BLE001
        resvg_err = str(exc)
    else:
        resvg_err = ""

    try:
        import cairosvg

        cairosvg.svg2png(url=str(svg_path), write_to=str(png_path), output_width=int(width), background_color="white")
        return True, "cairosvg"
    except ImportError:
        msg = "neither resvg_py nor cairosvg is installed (install `resvg-py` for PNG previews)"
        if resvg_err:
            msg = f"resvg_py failed ({resvg_err}) and cairosvg is not installed"
        return False, msg
    except Exception as exc:  # noqa: BLE001
        return False, f"cairosvg failed: {exc}"


# ---------------------------------------------------------------------------
# 6. Upgraded 4-panel compare.png
# ---------------------------------------------------------------------------

def render_compare_4panel(
    orig_bgr: np.ndarray,
    mask: np.ndarray,
    rebuilt: np.ndarray,
    out_path: str,
    iou_start: float | None = None,
    iou_tuned: float | None = None,
) -> None:
    """Write 4-panel `compare.png`: Original RGB | Extracted Mask | Rebuilt Logo | Overlay."""
    H, W = mask.shape[:2]
    if orig_bgr.shape[:2] != (H, W):
        orig_bgr = cv2.resize(orig_bgr, (W, H), interpolation=cv2.INTER_AREA)

    def to_gray_panel(b: np.ndarray) -> np.ndarray:
        return np.dstack([np.where(b, 28, 255)] * 3).astype(np.uint8)

    ov = np.full((H, W, 3), 255, dtype=np.uint8)
    ov[mask & rebuilt] = (55, 55, 55)
    ov[mask & ~rebuilt] = (50, 50, 225)   # red = missing
    ov[rebuilt & ~mask] = (220, 110, 35)  # blue = extra

    panels = [
        ("Original RGB", orig_bgr),
        ("Extracted Mask", to_gray_panel(mask)),
        ("Rebuilt Logo", to_gray_panel(rebuilt)),
        (
            f"Overlay (IoU {iou_tuned:.3f})" if iou_tuned is not None else "Overlay (R:miss B:extra)",
            ov,
        ),
    ]

    hdr_h = max(30, int(round(H * 0.075)))
    div_w = max(2, int(round(W * 0.006)))
    total_w = 4 * W + 3 * div_w
    canvas = np.full((hdr_h + H, total_w, 3), (226, 232, 240), dtype=np.uint8)

    # Adaptive font scale so panel titles never clip on narrow images (e.g. 342px phoenix)
    font = cv2.FONT_HERSHEY_SIMPLEX
    fscale = max(0.38, min(0.75, W / 560.0))
    thick = 1 if fscale < 0.6 else 2

    for idx, (title, img) in enumerate(panels):
        x0 = idx * (W + div_w)
        cv2.rectangle(canvas, (x0, 0), (x0 + W - 1, hdr_h - 1), (30, 41, 59), -1)
        (tw, th), _ = cv2.getTextSize(title, font, fscale, thick)
        # Shrink slightly if title still exceeds panel width
        fs_use = fscale * min(1.0, (W - 14) / max(tw, 1))
        (tw, th), _ = cv2.getTextSize(title, font, fs_use, thick)
        tx = x0 + max(6, (W - tw) // 2)
        ty = (hdr_h + th) // 2
        cv2.putText(canvas, title, (tx, ty), font, fs_use, (248, 250, 252), thick, cv2.LINE_AA)
        canvas[hdr_h:hdr_h + H, x0:x0 + W] = img

    cv2.imwrite(str(out_path), canvas)


# ---------------------------------------------------------------------------
# 7. High-level export entry point called by boolfit/run.py
# ---------------------------------------------------------------------------

def export_deliverables(
    outdir: str,
    spec,
    Q_init: dict[str, tuple],
    Q_tuned: dict[str, tuple],
    logo_d: str,
    orig_bgr: np.ndarray,
    mask: np.ndarray,
    rebuilt: np.ndarray,
    iou_start: float,
    iou_tuned: float,
    light: bool,
    png_width: int = 1400,
    fillet_qa: dict[str, Any] | None = None,
    alignment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export construction.svg, construction.png, spec.json, and 4-panel compare.png."""
    H, W = mask.shape[:2]
    ys, xs = np.nonzero(rebuilt if rebuilt.any() else mask)
    if xs.size > 0:
        logo_bbox = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
    else:
        logo_bbox = (0.0, 0.0, float(W), float(H))

    roles, formula = trace_program(spec)
    spec_data = build_spec_data(
        spec=spec,
        Q_init=Q_init,
        Q_tuned=Q_tuned,
        roles=roles,
        formula=formula,
        iou_start=iou_start,
        iou_tuned=iou_tuned,
        light=light,
        mask_fg_ratio=float(mask.mean()),
        rebuilt_mask=rebuilt,
        logo_bbox=logo_bbox,
        fillet_qa=fillet_qa,
        alignment=alignment,
    )

    spec_json_path = os.path.join(outdir, "spec.json")
    with open(spec_json_path, "w", encoding="utf-8") as f:
        json.dump(spec_data, f, indent=2, ensure_ascii=False)

    cons_svg = render_construction_svg(
        W=W,
        H=H,
        logo_d=logo_d,
        spec=spec,
        Q_tuned=Q_tuned,
        spec_data=spec_data,
        logo_bbox=logo_bbox,
    )
    cons_svg_path = os.path.join(outdir, "construction.svg")
    with open(cons_svg_path, "w", encoding="utf-8") as f:
        f.write(cons_svg)

    cons_png_path = os.path.join(outdir, "construction.png")
    png_ok, png_backend = render_svg_to_png(cons_svg_path, cons_png_path, width=png_width)

    compare_path = os.path.join(outdir, "compare.png")
    render_compare_4panel(orig_bgr, mask, rebuilt, compare_path, iou_start=iou_start, iou_tuned=iou_tuned)

    return {
        "spec_json": spec_json_path,
        "construction_svg": cons_svg_path,
        "construction_png": cons_png_path if png_ok else None,
        "png_ok": png_ok,
        "png_backend": png_backend,
        "compare_png": compare_path,
        "spec_data": spec_data,
    }
