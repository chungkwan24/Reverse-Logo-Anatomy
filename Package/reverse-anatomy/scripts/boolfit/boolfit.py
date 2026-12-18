"""Boolean-program fit (scheme 2, generalised).

A logo spec (python file) defines:
  PRIMS = {name: ("c", cx, cy, r) | ("h", px, py, angle_deg)}   circle / half-plane (keeps the left side of the direction)
  AXIS  = x of a vertical mirror axis or None. Names ending in "_L" get a mirrored "_R" twin that shares their parameters.
  ROT_SYMMETRY = (cx, cy, N) or None. Names ending in "_0" expand into "_0".."_{N-1}" rotated by k * 360/N deg around (cx, cy).
  FIX   = set of names whose parameters are not tuned.
  FILLETS = optional set/list of fillet primitive names, OR dict {name: (parentA, parentB)} giving tangency hints.
  def program(S, U, I, D): returns the shape, built from S(name) with U (union), I (intersect), D (difference).
The program is written by a person (or Claude) from the drawing; this tool only tunes the numbers.
"""
import importlib.util
import math
import numpy as np
import cv2
from scipy.optimize import minimize
from shapely.geometry import Point, Polygon


def load_spec(path):
    sp = importlib.util.spec_from_file_location("spec", path)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def _rotate_prim(prim, rcx, rcy, ang_deg):
    rad = math.radians(ang_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    dx = prim[1] - rcx
    dy = prim[2] - rcy
    nx = rcx + dx * ca - dy * sa
    ny = rcy + dx * sa + dy * ca
    if prim[0] == "c":
        return ("c", nx, ny, prim[3])
    return ("h", nx, ny, prim[3] + ang_deg)


def expand(spec, P):
    P = dict(P)
    if hasattr(spec, "derive"):
        P = spec.derive(P)          # tangencies etc.: some radii follow from other circles
    out = dict(P)
    axis = getattr(spec, "AXIS", None)
    if axis is not None:
        a = float(axis)
        for k, v in list(out.items()):
            if k.endswith("_L"):
                if v[0] == "c":
                    out[k[:-2] + "_R"] = ("c", 2 * a - v[1], v[2], v[3])
                else:
                    out[k[:-2] + "_R"] = ("h", 2 * a - v[1], v[2], -v[3])
    rot = getattr(spec, "ROT_SYMMETRY", None)
    if rot is not None:
        rcx, rcy, n_fold = float(rot[0]), float(rot[1]), int(rot[2])
        if n_fold >= 2:
            step_deg = 360.0 / n_fold
            for k, v in list(out.items()):
                if k.endswith("_0"):
                    base = k[:-2]
                    for m in range(1, n_fold):
                        out[f"{base}_{m}"] = _rotate_prim(v, rcx, rcy, m * step_deg)
    return out


def sdf(prim, X, Y):
    if prim[0] == "c":
        return np.hypot(X - prim[1], Y - prim[2]) - prim[3]
    _, px, py, ang = prim
    t = math.radians(ang)
    dx, dy = math.cos(t), math.sin(t)
    return -((X - px) * dy - (Y - py) * dx)   # < 0 on the left of the direction (screen, y down)


def smin(a, b, k):
    """Smooth log-sum-exp minimum (exact np.minimum when k <= 0)."""
    if k <= 0.0:
        return np.minimum(a, b)
    return np.minimum(a, b) - k * np.log1p(np.exp(-np.abs(a - b) / k))


def smax(a, b, k):
    """Smooth log-sum-exp maximum (exact np.maximum when k <= 0)."""
    if k <= 0.0:
        return np.maximum(a, b)
    return np.maximum(a, b) + k * np.log1p(np.exp(-np.abs(a - b) / k))


def render(spec, P, X, Y, smooth_k=0.0):
    Q = expand(spec, P)
    if smooth_k <= 0.0:
        return spec.program(
            lambda n: sdf(Q[n], X, Y),
            np.minimum,
            np.maximum,
            lambda a, b: np.maximum(a, -b),
        )
    k = float(smooth_k)
    return spec.program(
        lambda n: sdf(Q[n], X, Y),
        lambda a, b: smin(a, b, k),
        lambda a, b: smax(a, b, k),
        lambda a, b: smax(a, -b, k),
    )


def iou(spec, P, mask):
    H, W = mask.shape
    Y, X = np.mgrid[:H, :W]
    r = render(spec, P, X, Y) < 0
    union = int((r | mask).sum())
    return float((r & mask).sum() / union) if union > 0 else 0.0


def _prim_bounds(p, bound):
    if p[0] == "c":
        return [
            (p[1] - bound, p[1] + bound),
            (p[2] - bound, p[2] + bound),
            (max(1.0, p[3] * 0.85), p[3] * 1.15),
        ]
    return [
        (p[1] - bound, p[1] + bound),
        (p[2] - bound, p[2] + bound),
        (p[3] - 8.0, p[3] + 8.0),
    ]


def fit(
    spec,
    mask,
    step=2,
    rounds=((3, 300), (1.5, 300), (0.8, 200)),
    bound=12,
    weights=None,
    smooth_k=0.0,
    ftol=None,
):
    H, W = mask.shape
    fix = set(getattr(spec, "FIX", set()))
    keys = [k for k in spec.PRIMS if k not in fix]
    if not keys:
        return dict(spec.PRIMS)

    if step > 1:
        ms = cv2.resize(mask.astype(float), (W // step, H // step), interpolation=cv2.INTER_AREA)
        Y, X = np.mgrid[:H // step, :W // step] * step + step / 2 - 0.5
        if weights is not None:
            ws = cv2.resize(weights.astype(float), (W // step, H // step), interpolation=cv2.INTER_AREA)
        else:
            ws = None
    else:
        ms = mask.astype(float)
        Y, X = np.mgrid[:H, :W].astype(float)
        ws = weights.astype(float) if weights is not None else None

    if ws is not None:
        w_mean = float(ws.mean())
        ws = ws / w_mean if w_mean > 1e-8 else None

    v0 = np.array([x for k in keys for x in spec.PRIMS[k][1:]], float)
    bnds = []
    for k in keys:
        bnds += _prim_bounds(spec.PRIMS[k], bound)

    def unpack(v):
        P = dict(spec.PRIMS)
        for i, k in enumerate(keys):
            P[k] = (spec.PRIMS[k][0],) + tuple(float(z) for z in v[3 * i:3 * i + 3])
        return P

    def loss(v, tau, sk):
        sd = render(spec, unpack(v), X, Y, smooth_k=sk)
        occ = 1.0 / (1.0 + np.exp(np.clip(sd / tau, -50.0, 50.0)))
        diff2 = (occ - ms) ** 2
        if ws is not None:
            return float((ws * diff2).mean())
        return float(diff2.mean())

    v = v0.copy()
    for idx, (tau, it) in enumerate(rounds):
        opts = {"maxiter": it}
        if ftol is not None:
            opts["ftol"] = float(ftol)
        v = minimize(loss, v, args=(tau, float(smooth_k)), method="L-BFGS-B", bounds=bnds, options=opts).x
        # Zero-gradient dead-zone escape: if any circle primitive barely moved after round 1,
        # probe its radius bounds to wake up oversized/undersized non-intersecting circles (e.g. Frame).
        if idx == 0 and len(rounds) >= 2:
            cur_loss = loss(v, tau, float(smooth_k))
            for i, k in enumerate(keys):
                if spec.PRIMS[k][0] != "c":
                    continue
                sl = slice(3 * i, 3 * i + 3)
                if np.max(np.abs(v[sl] - v0[sl])) < 0.05:
                    x_lo, x_hi = bnds[3 * i]
                    y_lo, y_hi = bnds[3 * i + 1]
                    r_lo, r_hi = bnds[3 * i + 2]
                    best_xyz = v[sl].copy()
                    best_l = cur_loss
                    centers_p = [(float(v[3 * i]), float(v[3 * i + 1]))]
                    rot = getattr(spec, "ROT_SYMMETRY", None)
                    if rot is not None:
                        rcx, rcy = float(rot[0]), float(rot[1])
                        if x_lo <= rcx <= x_hi and y_lo <= rcy <= y_hi:
                            centers_p.append((rcx, rcy))
                    for xt, yt in centers_p:
                        for rt in np.linspace(r_lo, r_hi, 9):
                            v_try = v.copy()
                            v_try[3 * i] = xt
                            v_try[3 * i + 1] = yt
                            v_try[3 * i + 2] = float(rt)
                            l_try = loss(v_try, tau, float(smooth_k))
                            if l_try < best_l - 1e-7:
                                best_l = l_try
                                best_xyz = v_try[sl].copy()
                    if best_l < cur_loss - 1e-7:
                        v[sl] = best_xyz
                        cur_loss = best_l
    return unpack(v)


# ---------------------------------------------------------------------------
# Two-stage tangent-aware smooth fillet solver
# ---------------------------------------------------------------------------

def parse_fillets(spec, cli_fillets=None):
    """Resolve `spec.FILLETS` + optional CLI `--fillets` into {name: (parentA, parentB) | None}."""
    resolved = {}
    spec_f = getattr(spec, "FILLETS", None)
    if isinstance(spec_f, dict):
        for k, v in spec_f.items():
            if v is not None and len(v) >= 2:
                resolved[str(k)] = (str(v[0]), str(v[1]))
            else:
                resolved[str(k)] = None
    elif spec_f is not None:
        for k in spec_f:
            resolved[str(k)] = None

    if cli_fillets:
        if isinstance(cli_fillets, str):
            items = [tok.strip() for tok in cli_fillets.split(",") if tok.strip()]
        elif isinstance(cli_fillets, dict):
            items = []
            for k, v in cli_fillets.items():
                resolved[str(k)] = (str(v[0]), str(v[1])) if (v is not None and len(v) >= 2) else None
        else:
            items = [str(x).strip() for x in cli_fillets if str(x).strip()]
        for tok in items:
            if ":" in tok:
                name, pair = tok.split(":", 1)
                parents = [p.strip() for p in pair.replace("+", "/").split("/") if p.strip()]
                resolved[name.strip()] = (parents[0], parents[1]) if len(parents) >= 2 else None
            else:
                resolved.setdefault(tok, None)

    fix = set(getattr(spec, "FIX", set()))
    return {k: v for k, v in resolved.items() if k in spec.PRIMS and k not in fix}


def _line_normal_offset(prim):
    """Return unit direction d, outward unit normal n (so sdf = n·x - c), and offset c = n·p."""
    _, px, py, ang = prim
    t = math.radians(ang)
    dx, dy = math.cos(t), math.sin(t)
    nx, ny = -dy, dx
    c = nx * px + ny * py
    return (dx, dy), (nx, ny), c


def _analytic_tangent_centers(prim_a, prim_b, r):
    """Return all exact candidate centers (cx, cy) of a circle of radius r tangent to prim_a and prim_b."""
    pts = []
    ta, tb = prim_a[0], prim_b[0]

    if ta == "c" and tb == "c":
        _, x1, y1, r1 = prim_a
        _, x2, y2, r2 = prim_b
        D = math.hypot(x2 - x1, y2 - y1)
        if D < 1e-6:
            return pts
        ux, uy = (x2 - x1) / D, (y2 - y1) / D
        for d1 in (r1 + r, abs(r1 - r)):
            for d2 in (r2 + r, abs(r2 - r)):
                if d1 < 1e-6 or d2 < 1e-6:
                    continue
                if abs(d1 - d2) - 1e-6 <= D <= d1 + d2 + 1e-6:
                    a = (d1 * d1 - d2 * d2 + D * D) / (2.0 * D)
                    h2 = d1 * d1 - a * a
                    if h2 < -1e-4:
                        continue
                    h = math.sqrt(max(0.0, h2))
                    px, py = x1 + a * ux, y1 + a * uy
                    pts.append((px - h * uy, py + h * ux))
                    if h > 1e-6:
                        pts.append((px + h * uy, py - h * ux))
        return pts

    if ta == "h" and tb == "h":
        _, (n1x, n1y), c1 = _line_normal_offset(prim_a)
        _, (n2x, n2y), c2 = _line_normal_offset(prim_b)
        det = n1x * n2y - n1y * n2x
        if abs(det) < 1e-6:
            return pts
        for s1 in (-1.0, 1.0):
            rhs1 = c1 + s1 * r
            for s2 in (-1.0, 1.0):
                rhs2 = c2 + s2 * r
                cx = (rhs1 * n2y - rhs2 * n1y) / det
                cy = (n1x * rhs2 - n2x * rhs1) / det
                pts.append((cx, cy))
        return pts

    # Circle-Line (canonicalize so prim_c is circle, prim_h is half-plane)
    prim_c, prim_h = (prim_a, prim_b) if ta == "c" else (prim_b, prim_a)
    _, xc, yc, rc = prim_c
    (dx, dy), (nx, ny), c_line = _line_normal_offset(prim_h)
    for d1 in (rc + r, abs(rc - r)):
        if d1 < 1e-6:
            continue
        for s_line in (-1.0, 1.0):
            c_off = c_line + s_line * r
            dist = nx * xc + ny * yc - c_off
            if abs(dist) <= d1 + 1e-6:
                qx = xc - dist * nx
                qy = yc - dist * ny
                h = math.sqrt(max(0.0, d1 * d1 - dist * dist))
                pts.append((qx + h * dx, qy + h * dy))
                if h > 1e-6:
                    pts.append((qx - h * dx, qy - h * dy))
    return pts


def _kasa_circle_fit(xs, ys):
    """Algebraic least-squares circle fit to 2D points (xs, ys)."""
    if len(xs) < 6:
        return None
    A = np.column_stack([2.0 * xs, 2.0 * ys, np.ones_like(xs)])
    b = xs * xs + ys * ys
    try:
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx, cy, c = float(sol[0]), float(sol[1]), float(sol[2])
    r2 = c + cx * cx + cy * cy
    if r2 <= 1.0:
        return None
    return (cx, cy, math.sqrt(r2))


def _fillet_roi_bbox(spec, P_ref, fk, H, W, bound):
    """Compute cropped ROI [x0, y0, x1, y1] covering fillet fk (and any mirrored/rotated twins)."""
    Q = expand(spec, P_ref)
    copies = [Q[fk]]
    if fk.endswith("_L") and getattr(spec, "AXIS", None) is not None:
        rk = fk[:-2] + "_R"
        if rk in Q:
            copies.append(Q[rk])
    if fk.endswith("_0") and getattr(spec, "ROT_SYMMETRY", None) is not None:
        n_fold = int(spec.ROT_SYMMETRY[2])
        for m in range(1, n_fold):
            mk = f"{fk[:-2]}_{m}"
            if mk in Q:
                copies.append(Q[mk])

    # Use primary copy for tight local ROI (or union only if small; for _L/_R, primary half suffices cleanly)
    p = Q[fk]
    cx, cy = float(p[1]), float(p[2])
    r = float(p[3]) if p[0] == "c" else 48.0
    pad = max(24.0, r * 1.25 + bound + 16.0)
    x0 = max(0, int(math.floor(cx - pad)))
    y0 = max(0, int(math.floor(cy - pad)))
    x1 = min(W, int(math.ceil(cx + pad)) + 1)
    y1 = min(H, int(math.ceil(cy + pad)) + 1)
    return (x0, y0, x1, y1)


def _compute_boundary_weights(mask_roi):
    """High weight on pixels near the target mask contour (|dist_to_edge| <= 6 px)."""
    m_u8 = mask_roi.astype(np.uint8)
    if m_u8.all() or not m_u8.any():
        return np.ones(mask_roi.shape, dtype=float)
    dt_in = cv2.distanceTransform(m_u8, cv2.DIST_L2, 3)
    dt_out = cv2.distanceTransform(1 - m_u8, cv2.DIST_L2, 3)
    dist_edge = np.maximum(np.maximum(dt_in, dt_out) - 0.5, 0.0)
    w = 1.0 + 4.0 * np.exp(-0.5 * (dist_edge / 4.0) ** 2)
    return w / float(w.mean())


def _stage1_sensitivity_weights(spec, P_init, fillet_keys, mask, bound):
    """Build Stage-1 pixel weight map that downweights regions controlled by perturbed fillets."""
    H, W = mask.shape
    step = 2
    Y, X = np.mgrid[:H // step, :W // step] * step + step / 2 - 0.5
    affected = np.zeros(X.shape, dtype=bool)
    for fk in fillet_keys:
        p = P_init[fk]
        if p[0] != "c":
            continue
        cx, cy, r = p[1], p[2], p[3]
        P_min = dict(P_init)
        P_max = dict(P_init)
        P_min[fk] = ("c", cx, cy, 0.0)
        P_max[fk] = ("c", cx, cy, r + bound + 2.0)
        occ_min = render(spec, P_min, X, Y) < 0
        occ_max = render(spec, P_max, X, Y) < 0
        affected |= (occ_min != occ_max)

    if affected.any():
        affected = cv2.dilate(affected.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0

    # Safety guard: only downweight if affected region leaves >= 50% of foreground pixels intact
    ms_small = cv2.resize(mask.astype(np.float32), (W // step, H // step), interpolation=cv2.INTER_AREA) > 0.5
    fg_total = int(ms_small.sum())
    fg_affected = int((ms_small & affected).sum())
    if fg_total == 0 or fg_affected > 0.45 * fg_total:
        return None

    w_small = np.where(affected, 0.0, 1.0).astype(np.float32)
    w_mask = cv2.resize(w_small, (W, H), interpolation=cv2.INTER_NEAREST)
    return w_mask * _compute_boundary_weights(mask)


def compute_fillet_qa(spec, P_init, P_tuned, mask, fillets, seed_methods=None, bound=12.0):
    """Compute local ROI IoU and local boundary edge error metrics for each fillet primitive."""
    H, W = mask.shape
    Q_init = expand(spec, P_init)
    Q_tuned = expand(spec, P_tuned)
    qa = {}

    for fk, parents in fillets.items():
        if fk not in P_tuned or P_tuned[fk][0] != "c":
            continue
        p0 = P_init[fk]
        p1 = P_tuned[fk]
        x0, y0, x1, y1 = _fillet_roi_bbox(spec, P_tuned, fk, H, W, bound)
        Y_roi, X_roi = np.mgrid[y0:y1, x0:x1].astype(float)
        m_roi = mask[y0:y1, x0:x1]

        reb_init = render(spec, P_init, X_roi, Y_roi) < 0
        reb_tuned = render(spec, P_tuned, X_roi, Y_roi) < 0

        u_init = int((reb_init | m_roi).sum())
        roi_iou_init = float((reb_init & m_roi).sum() / u_init) if u_init > 0 else 0.0
        u_tuned = int((reb_tuned | m_roi).sum())
        roi_iou = float((reb_tuned & m_roi).sum() / u_tuned) if u_tuned > 0 else 0.0

        # Active fillet zone: pixels where toggling fillet f (0 vs tuned + 6 px) changes occupancy
        P_off = dict(P_tuned)
        P_off[fk] = ("c", p1[1], p1[2], 0.0)
        P_big = dict(P_tuned)
        P_big[fk] = ("c", p1[1], p1[2], p1[3] + 6.0)
        zone = (render(spec, P_off, X_roi, Y_roi) < 0) != (render(spec, P_big, X_roi, Y_roi) < 0)
        if zone.any():
            zone = cv2.dilate(zone.astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1) > 0
        else:
            zone = np.hypot(X_roi - p1[1], Y_roi - p1[2]) <= (p1[3] + 8.0)

        ker = np.ones((3, 3), np.uint8)
        m_u8 = m_roi.astype(np.uint8)
        r_u8 = reb_tuned.astype(np.uint8)
        m_edge = (m_u8 - cv2.erode(m_u8, ker)) > 0
        r_edge = (r_u8 - cv2.erode(r_u8, ker)) > 0

        if m_edge.any() and r_edge.any():
            dt_m = cv2.distanceTransform((~m_edge).astype(np.uint8), cv2.DIST_L2, 3)
            dt_r = cv2.distanceTransform((~r_edge).astype(np.uint8), cv2.DIST_L2, 3)
            e_r2m = dt_m[r_edge & zone]
            e_m2r = dt_r[m_edge & zone]
            if e_r2m.size == 0 and e_m2r.size == 0:
                e_r2m = dt_m[r_edge]
                e_m2r = dt_r[m_edge]
            errs = np.concatenate([e_r2m, e_m2r]) if (e_r2m.size or e_m2r.size) else np.array([0.0])
            mean_edge = float(np.mean(errs))
            p95_edge = float(np.percentile(errs, 95))
        else:
            mean_edge = 0.0
            p95_edge = 0.0

        qa[fk] = {
            "parents": list(parents) if parents is not None else None,
            "seed_method": (seed_methods or {}).get(fk, "none"),
            "roi_bbox": [int(x0), int(y0), int(x1), int(y1)],
            "roi_iou_init": round(roi_iou_init, 4),
            "roi_iou": round(roi_iou, 4),
            "roi_iou_delta": round(roi_iou - roi_iou_init, 4),
            "local_mean_edge_err_px": round(mean_edge, 3),
            "local_p95_edge_err_px": round(p95_edge, 3),
            "initial": [round(float(x), 2) for x in Q_init[fk][1:]],
            "tuned": [round(float(x), 2) for x in Q_tuned[fk][1:]],
            "delta": [round(float(t - i), 2) for i, t in zip(Q_init[fk][1:], Q_tuned[fk][1:])],
        }
    return qa


def _tangent_gap_and_point(prim, cx, cy, r, branch=None):
    """Signed tangency residual (px) and tangency contact point for circle (cx, cy, r) against prim."""
    if prim[0] == "c":
        _, xp, yp, rp = prim
        d = math.hypot(cx - xp, cy - yp)
        if branch is None:
            e_ext = abs(d - (rp + r))
            e_int = abs(d - abs(rp - r))
            branch = "ext" if e_ext <= e_int else "int"
        if branch == "ext":
            gap = d - (rp + r)
            if d > 1e-6:
                tx = xp + (cx - xp) * (rp / d)
                ty = yp + (cy - yp) * (rp / d)
            else:
                tx, ty = xp, yp
        else:
            target = abs(rp - r)
            gap = d - target
            if d > 1e-6:
                sgn = 1.0 if rp >= r else -1.0
                tx = xp + sgn * (cx - xp) * (rp / d)
                ty = yp + sgn * (cy - yp) * (rp / d)
            else:
                tx, ty = xp, yp
        return gap, (tx, ty), branch

    _, (nx, ny), c_line = _line_normal_offset(prim)
    sd = nx * cx + ny * cy - c_line
    if branch is None:
        branch = "pos" if sd >= 0 else "neg"
    target = r if branch == "pos" else -r
    gap = sd - target
    tx = cx - sd * nx
    ty = cy - sd * ny
    return gap, (tx, ty), branch


def _auto_detect_tangent_parents(spec, P_cur, fk, fillet_keys_set, seed_xyz, mask_roi, X_roi, Y_roi, bnds):
    """Detect the best pair of non-fillet parent primitives (A, B) that are C1-tangent to fillet fk."""
    Q_cur = expand(spec, P_cur)
    cx0, cy0, r0 = float(P_cur[fk][1]), float(P_cur[fk][2]), float(P_cur[fk][3])
    cx_lo, cx_hi = bnds[0]
    cy_lo, cy_hi = bnds[1]
    r_lo, r_hi = bnds[2]
    bound_r = max(cx_hi - cx0, cy_hi - cy0, 12.0)

    # Distance map to actual target mask boundary inside ROI
    H_r, W_r = mask_roi.shape
    x0_r, y0_r = float(X_roi[0, 0]), float(Y_roi[0, 0])
    ker = np.ones((3, 3), np.uint8)
    m_u8 = mask_roi.astype(np.uint8)
    m_edge = ((m_u8 - cv2.erode(m_u8, ker)) > 0) | ((cv2.dilate(m_u8, ker) - m_u8) > 0)
    if not m_edge.any():
        return None, []
    dt_edge = cv2.distanceTransform((~m_edge).astype(np.uint8), cv2.DIST_L2, 3)

    def edge_dist(tx, ty):
        ix = int(round(tx - x0_r))
        iy = int(round(ty - y0_r))
        if 0 <= ix < W_r and 0 <= iy < H_r:
            return float(dt_edge[iy, ix])
        return 999.0

    # Collect nearby non-fillet primitives
    excluded = set(fillet_keys_set)
    for f in list(fillet_keys_set):
        if f.endswith("_L"):
            excluded.add(f[:-2] + "_R")
        if f.endswith("_0"):
            for m in range(1, 16):
                excluded.add(f"{f[:-2]}_{m}")

    nearby = []
    tol_near = bound_r + 0.25 * r0 + 6.0
    for k, prim in Q_cur.items():
        if k in excluded:
            continue
        gap0, _, _ = _tangent_gap_and_point(prim, cx0, cy0, r0)
        if abs(gap0) <= tol_near:
            nearby.append((k, prim))

    if len(nearby) < 2:
        return None, []

    # Generate analytic tangent candidates from all nearby pairs whose contact points lie on mask edge
    auto_cands = []
    pair_candidates = []
    radii = np.linspace(r_lo, r_hi, 15)
    for i in range(len(nearby)):
        ka, pa = nearby[i]
        for j in range(i + 1, len(nearby)):
            kb, pb = nearby[j]
            # Skip near-coincident duplicate lines/circles (e.g. StemR and BarL both at x=240)
            if pa[0] == "h" and pb[0] == "h":
                _, na, _ = _line_normal_offset(pa)
                _, nb, _ = _line_normal_offset(pb)
                if abs(na[0] * nb[1] - na[1] * nb[0]) < 0.2:
                    continue
            if pa[0] == "c" and pb[0] == "c":
                if math.hypot(pa[1] - pb[1], pa[2] - pb[2]) < 4.0:
                    continue

            best_pair_pt = None
            for r_cand in radii:
                for cx_t, cy_t in _analytic_tangent_centers(pa, pb, float(r_cand)):
                    if not (cx_lo - 2.0 <= cx_t <= cx_hi + 2.0 and cy_lo - 2.0 <= cy_t <= cy_hi + 2.0):
                        continue
                    cx_c = float(min(max(cx_t, cx_lo), cx_hi))
                    cy_c = float(min(max(cy_t, cy_lo), cy_hi))
                    _, (txa, tya), ba = _tangent_gap_and_point(pa, cx_c, cy_c, float(r_cand))
                    _, (txb, tyb), bb = _tangent_gap_and_point(pb, cx_c, cy_c, float(r_cand))
                    # Tangency contact points must be distinct and lie close to actual mask contour
                    if math.hypot(txa - txb, tya - tyb) < max(6.0, 0.25 * r0):
                        continue
                    da = edge_dist(txa, tya)
                    db = edge_dist(txb, tyb)
                    if da <= 3.5 and db <= 3.5:
                        cand = (cx_c, cy_c, float(r_cand))
                        auto_cands.append(cand)
                        if best_pair_pt is None or (da + db) < best_pair_pt[0]:
                            best_pair_pt = (da + db, (ka, kb), cand, (ba, bb))
            if best_pair_pt is not None:
                pair_candidates.append(best_pair_pt)

    return pair_candidates, auto_cands


def _reseed_fillet(spec, P_cur, fk, parents, fillet_keys_set, mask_roi, X_roi, Y_roi, W_roi, bnds):
    """Step 2a: Analytic tangency re-seeding (explicit or auto-detected) + residual-guided coarse grid."""
    p0 = P_cur[fk]
    cx_lo, cx_hi = bnds[0]
    cy_lo, cy_hi = bnds[1]
    r_lo, r_hi = bnds[2]
    cx0, cy0, r0 = float(p0[1]), float(p0[2]), float(p0[3])

    # Downsample ROI 2x for fast candidate scoring
    H_r, W_r = mask_roi.shape
    ds = 2 if min(H_r, W_r) >= 48 else 1
    if ds > 1:
        X_c = X_roi[::ds, ::ds]
        Y_c = Y_roi[::ds, ::ds]
        m_c = mask_roi[::ds, ::ds].astype(float)
        w_c = W_roi[::ds, ::ds]
    else:
        X_c, Y_c, m_c, w_c = X_roi, Y_roi, mask_roi.astype(float), W_roi

    def score_candidate(cx, cy, r, full_res=False):
        P_try = dict(P_cur)
        P_try[fk] = ("c", cx, cy, r)
        if full_res:
            sd = render(spec, P_try, X_roi, Y_roi, smooth_k=0.0)
            occ = 1.0 / (1.0 + np.exp(np.clip(sd / 1.0, -50.0, 50.0)))
            return float((W_roi * (occ - mask_roi.astype(float)) ** 2).mean())
        sd = render(spec, P_try, X_c, Y_c, smooth_k=0.0)
        occ = 1.0 / (1.0 + np.exp(np.clip(sd / 1.2, -50.0, 50.0)))
        return float((w_c * (occ - m_c) ** 2).mean())

    def clamp_cand(cx, cy, r):
        return (
            float(min(max(cx, cx_lo), cx_hi)),
            float(min(max(cy, cy_lo), cy_hi)),
            float(min(max(r, r_lo), r_hi)),
        )

    candidates = [(cx0, cy0, r0)]
    seed_method = "residual_grid"
    active_parents = None  # (parentA_name, parentB_name, branchA, branchB) if confirmed

    # (1) Analytic tangency candidates when explicit parent hints (A, B) are available
    Q_cur = expand(spec, P_cur)
    analytic_cands = []
    if parents is not None and len(parents) >= 2 and parents[0] in Q_cur and parents[1] in Q_cur:
        prim_a = Q_cur[parents[0]]
        prim_b = Q_cur[parents[1]]
        radii = np.linspace(r_lo, r_hi, 19)
        for r_cand in radii:
            for cx_t, cy_t in _analytic_tangent_centers(prim_a, prim_b, float(r_cand)):
                if (cx_lo - 4.0 <= cx_t <= cx_hi + 4.0) and (cy_lo - 4.0 <= cy_t <= cy_hi + 4.0):
                    analytic_cands.append(clamp_cand(cx_t, cy_t, float(r_cand)))
        if analytic_cands:
            seed_method = "analytic_tangent"
            candidates.extend(analytic_cands)

    # (2) Residual-guided Kasa circle fit candidate (works for both concave & convex fillets)
    P_off = dict(P_cur)
    P_off[fk] = ("c", cx0, cy0, 0.0)
    reb_off = render(spec, P_off, X_roi, Y_roi, smooth_k=0.0) < 0
    resid = (mask_roi != reb_off) & (np.hypot(X_roi - cx0, Y_roi - cy0) <= (r_hi + (cx_hi - cx_lo) * 0.5 + 8.0))
    if resid.sum() >= 12:
        ker = np.ones((3, 3), np.uint8)
        m_u8 = mask_roi.astype(np.uint8)
        m_edge = ((m_u8 - cv2.erode(m_u8, ker)) > 0) | ((cv2.dilate(m_u8, ker) - m_u8) > 0)
        res_dil = cv2.dilate(resid.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
        arc_pts = m_edge & res_dil
        ys_a, xs_a = np.nonzero(arc_pts)
        if xs_a.size >= 8:
            gx = X_roi[ys_a, xs_a]
            gy = Y_roi[ys_a, xs_a]
            fit_c = _kasa_circle_fit(gx, gy)
            if fit_c is not None:
                candidates.append(clamp_cand(*fit_c))

    # (3) When no explicit parent hints given: auto-detect nearby tangent parent pairs + 7x7x5 coarse grid
    auto_pairs = []
    if seed_method != "analytic_tangent":
        auto_pairs, auto_cands = _auto_detect_tangent_parents(
            spec, P_cur, fk, fillet_keys_set, (cx0, cy0, r0), mask_roi, X_roi, Y_roi, bnds
        )
        candidates.extend(auto_cands)
        cxs = np.linspace(cx_lo, cx_hi, 7)
        cys = np.linspace(cy_lo, cy_hi, 7)
        rs = np.linspace(r_lo, r_hi, 5)
        for r_g in rs:
            for cy_g in cys:
                for cx_g in cxs:
                    candidates.append((float(cx_g), float(cy_g), float(r_g)))

    # Score coarse candidates
    scored = []
    for cand in candidates:
        scored.append((score_candidate(*cand, full_res=False), cand))
    scored.sort(key=lambda t: t[0])

    # Local 3x3x3 micro-refinement around top-2 winners
    dx_step = max(1.0, (cx_hi - cx_lo) / 12.0)
    dy_step = max(1.0, (cy_hi - cy_lo) / 12.0)
    dr_step = max(0.8, (r_hi - r_lo) / 10.0)
    top_refine = [scored[0][1]]
    if len(scored) > 1:
        top_refine.append(scored[1][1])

    fine_cands = list(top_refine)
    for bx, by, br in top_refine:
        for ox in (-dx_step, 0.0, dx_step):
            for oy in (-dy_step, 0.0, dy_step):
                for orad in (-dr_step, 0.0, dr_step):
                    fine_cands.append(clamp_cand(bx + ox, by + oy, br + orad))

    best_loss = float("inf")
    best_cand = top_refine[0]
    for cand in fine_cands:
        sc = score_candidate(*cand, full_res=True)
        if sc < best_loss:
            best_loss = sc
            best_cand = cand

    # Determine confirmed tangent constraint (explicit parents or verified auto-detected tangent pair)
    if seed_method == "analytic_tangent":
        # Pick best analytic candidate directly for branch detection
        best_an = min(analytic_cands, key=lambda c: score_candidate(*c, full_res=True))
        best_an_loss = score_candidate(*best_an, full_res=True)
        if best_an_loss <= best_loss * 1.15 + 0.002:
            best_cand = best_an
            best_loss = best_an_loss
        _, _, ba = _tangent_gap_and_point(Q_cur[parents[0]], *best_cand)
        _, _, bb = _tangent_gap_and_point(Q_cur[parents[1]], *best_cand)
        active_parents = (parents[0], parents[1], ba, bb, True)
    elif auto_pairs:
        # Check if an auto-detected tangent pair achieves competitive ROI loss (resolves shallow-arc ambiguity)
        best_pair_res = None
        for edge_sum, (ka, kb), _, _ in auto_pairs:
            pa, pb = Q_cur[ka], Q_cur[kb]
            for r_cand in np.linspace(r_lo, r_hi, 15):
                for cx_t, cy_t in _analytic_tangent_centers(pa, pb, float(r_cand)):
                    if not (cx_lo - 1.5 <= cx_t <= cx_hi + 1.5 and cy_lo - 1.5 <= cy_t <= cy_hi + 1.5):
                        continue
                    cand = clamp_cand(cx_t, cy_t, float(r_cand))
                    sc = score_candidate(*cand, full_res=True)
                    if best_pair_res is None or sc < best_pair_res[0]:
                        _, _, ba = _tangent_gap_and_point(pa, *cand)
                        _, _, bb = _tangent_gap_and_point(pb, *cand)
                        best_pair_res = (sc, cand, (ka, kb, ba, bb, False))
        if best_pair_res is not None and best_pair_res[0] <= best_loss * 1.25 + 0.003:
            best_cand = best_pair_res[1]
            active_parents = best_pair_res[2]
            seed_method = "auto_tangent+residual"

    return best_cand, seed_method, active_parents


def _optimize_single_fillet(spec, P_cur, fk, parents, fillet_keys_set, mask, bound, bnds_orig=None):
    """Step 2a + 2b: Re-seed and optimize one fillet primitive in its full-res local ROI."""
    H, W = mask.shape
    p0 = P_cur[fk]
    bnds = bnds_orig if bnds_orig is not None else _prim_bounds(p0, bound)

    if p0[0] != "c":
        x0, y0, x1, y1 = _fillet_roi_bbox(spec, P_cur, fk, H, W, bound)
        Y_roi, X_roi = np.mgrid[y0:y1, x0:x1].astype(float)
        m_roi = mask[y0:y1, x0:x1].astype(float)
        w_roi = _compute_boundary_weights(mask[y0:y1, x0:x1])

        def loss_hp(v, sm_k, beta):
            P_try = dict(P_cur)
            P_try[fk] = (p0[0], float(v[0]), float(v[1]), float(v[2]))
            sd = render(spec, P_try, X_roi, Y_roi, smooth_k=sm_k)
            occ = 1.0 / (1.0 + np.exp(np.clip(sd / beta, -50.0, 50.0)))
            return float((w_roi * (occ - m_roi) ** 2).mean())

        v = np.array(p0[1:], dtype=float)
        for sm_k, beta, it in ((8.0, 3.0, 60), (2.0, 1.5, 80), (0.0, 0.7, 100)):
            v = minimize(loss_hp, v, args=(sm_k, beta), method="L-BFGS-B", bounds=bnds, options={"maxiter": it}).x
        return (p0[0], float(v[0]), float(v[1]), float(v[2])), "roi_smooth"

    x0, y0, x1, y1 = _fillet_roi_bbox(spec, P_cur, fk, H, W, bound)
    Y_roi, X_roi = np.mgrid[y0:y1, x0:x1].astype(float)
    m_roi_bool = mask[y0:y1, x0:x1]
    m_roi = m_roi_bool.astype(float)
    w_roi = _compute_boundary_weights(m_roi_bool)

    # Step 2a: Re-seeding (analytic tangent / auto-tangent + residual Kasa + coarse grid)
    seed_xyz, seed_method, active_parents = _reseed_fillet(
        spec, P_cur, fk, parents, fillet_keys_set, m_roi_bool, X_roi, Y_roi, w_roi, bnds
    )
    Q_cur = expand(spec, P_cur)

    # Step 2b: Local ROI smooth continuation + boundary-weighted loss + gentle tangency tie-breaker
    def tan_penalty(v):
        if active_parents is None:
            return 0.0
        ka, kb, ba, bb, is_explicit = active_parents
        ga, _, _ = _tangent_gap_and_point(Q_cur[ka], float(v[0]), float(v[1]), float(v[2]), branch=ba)
        gb, _, _ = _tangent_gap_and_point(Q_cur[kb], float(v[0]), float(v[1]), float(v[2]), branch=bb)
        w_t = 1.2e-4 if is_explicit else 8e-5
        return w_t * (ga * ga + gb * gb)

    def loss_c(v, sm_k, beta, use_tan=True):
        P_try = dict(P_cur)
        P_try[fk] = ("c", float(v[0]), float(v[1]), float(v[2]))
        sd = render(spec, P_try, X_roi, Y_roi, smooth_k=sm_k)
        occ = 1.0 / (1.0 + np.exp(np.clip(sd / beta, -50.0, 50.0)))
        val = float((w_roi * (occ - m_roi) ** 2).mean())
        if use_tan:
            val += tan_penalty(v)
        return val

    v = np.array(seed_xyz, dtype=float)
    for sm_k, beta, it in ((8.0, 3.0, 60), (2.0, 1.5, 80), (0.0, 0.5, 100)):
        v = minimize(
            loss_c, v, args=(sm_k, beta, sm_k == 0.0), method="L-BFGS-B", bounds=bnds,
            options={"maxiter": it, "ftol": 1e-10},
        ).x

    # Direct polish from seed (avoids coarse smooth_k=8 offset in tight concave pockets)
    v_direct = np.array(seed_xyz, dtype=float)
    for sm_k, beta, it in ((2.0, 1.5, 50), (0.0, 0.5, 100)):
        v_direct = minimize(
            loss_c, v_direct, args=(sm_k, beta, sm_k == 0.0), method="L-BFGS-B", bounds=bnds,
            options={"maxiter": it, "ftol": 1e-10},
        ).x

    best_v = min(
        [np.array(p0[1:], float), np.array(seed_xyz, float), v, v_direct],
        key=lambda cand: loss_c(cand, 0.0, 0.5, True),
    )
    return ("c", float(best_v[0]), float(best_v[1]), float(best_v[2])), seed_method


def fit_two_stage(
    spec,
    mask,
    fillets=None,
    step=2,
    bound=12,
    stage1_rounds=((3, 300), (1.5, 300), (0.8, 200)),
    return_info=False,
):
    """Two-stage tangent-aware smooth fillet solver.

    Stage 1: Freeze all fillet primitives and downweight their boolean sensitivity zones so
             perturbed fillets cannot distort main body circles/lines.
    Stage 2: Freeze main body and recover each fillet one-by-one via analytic/residual
             re-seeding + full-res local ROI smooth SDF continuation + boundary-weighted loss.
    """
    resolved_fillets = parse_fillets(spec, cli_fillets=fillets)
    if not resolved_fillets:
        P = fit(spec, mask, step=step, rounds=stage1_rounds, bound=bound)
        if return_info:
            return P, {"two_stage": False, "iou_after_stage1": iou(spec, P, mask), "fillet_qa": {}}
        return P

    P_init = dict(spec.PRIMS)
    orig_fix = set(getattr(spec, "FIX", set()))
    fillet_keys = list(resolved_fillets.keys())

    # Store original per-fillet bounds before Stage 1
    fillet_bnds = {fk: _prim_bounds(P_init[fk], bound) for fk in fillet_keys}

    # --- Stage 1: Main Body Protection ---
    s1_weights = _stage1_sensitivity_weights(spec, P_init, fillet_keys, mask, bound)
    if s1_weights is None:
        s1_weights = _compute_boundary_weights(mask)
    spec.FIX = orig_fix | set(fillet_keys)
    try:
        P_s1 = fit(spec, mask, step=step, rounds=stage1_rounds, bound=bound, weights=s1_weights, ftol=1e-10)
    finally:
        spec.FIX = orig_fix

    iou_s1 = iou(spec, P_s1, mask)

    # --- Stage 2: Sequential One-by-One Fillet Recovery ---
    P_cur = dict(P_s1)
    fillet_keys_set = set(fillet_keys)
    seed_methods = {}
    stage2_steps = []
    for fk in fillet_keys:
        parents = resolved_fillets[fk]
        tuned_prim, smethod = _optimize_single_fillet(
            spec, P_cur, fk, parents, fillet_keys_set, mask, bound=bound, bnds_orig=fillet_bnds[fk]
        )
        P_cur[fk] = tuned_prim
        seed_methods[fk] = smethod
        stage2_steps.append({"fillet": fk, "seed_method": smethod, "iou_after": round(iou(spec, P_cur, mask), 4)})

    if return_info:
        fillet_qa = compute_fillet_qa(spec, P_init, P_cur, mask, resolved_fillets, seed_methods=seed_methods, bound=bound)
        return P_cur, {
            "two_stage": True,
            "iou_after_stage1": round(iou_s1, 4),
            "stage2_steps": stage2_steps,
            "fillet_qa": fillet_qa,
        }
    return P_cur


# ---------------------------------------------------------------------------
# 2D Rigid / Similarity Pre-Alignment into Spec Canonical Upright Frame
# ---------------------------------------------------------------------------

def align_mask(
    spec,
    mask,
    mode="rigid",
    orig_bgr=None,
    max_angle=12.0,
    max_shift=25.0,
    scale_range=(0.92, 1.08),
    min_gain=None,
):
    """Pre-align a tilted/shifted photo mask (and optional BGR image) into spec's canonical upright frame.

    Parameters
    ----------
    mode : "rigid" | "similarity" | "auto"
        - "rigid": optimize (dx, dy, angle_deg)
        - "similarity": optimize (dx, dy, angle_deg, scale)
        - "auto": optimize (dx, dy, angle_deg, scale), apply only if IoU gain >= 0.005
    """
    H, W = mask.shape[:2]
    P_init = dict(spec.PRIMS)
    iou_before = iou(spec, P_init, mask)

    if mode not in ("rigid", "similarity", "auto"):
        raise ValueError(f"Unsupported align mode: {mode}")

    use_scale = mode in ("similarity", "auto")
    if min_gain is None:
        min_gain = 0.005 if mode == "auto" else 0.003

    # Precompute spec canonical SDF at full-res and 2x downsample (only once!)
    Y1, X1 = np.mgrid[:H, :W].astype(float)
    sd1 = render(spec, P_init, X1, Y1, smooth_k=0.0)
    spec_bin1 = sd1 < 0
    if not spec_bin1.any() or not mask.any():
        info = {
            "mode": mode,
            "applied": False,
            "dx": 0.0,
            "dy": 0.0,
            "angle_deg": 0.0,
            "scale": 1.0,
            "iou_before_align": round(iou_before, 4),
            "iou_after_align": round(iou_before, 4),
        }
        return mask, orig_bgr, info

    ys_s, xs_s = np.nonzero(spec_bin1)
    cx_s, cy_s = float(xs_s.mean()), float(ys_s.mean())
    ys_m, xs_m = np.nonzero(mask)
    cx_m, cy_m = float(xs_m.mean()), float(ys_m.mean())

    # 2x downsampled tensors for fast coarse search
    W2, H2 = max(32, W // 2), max(32, H // 2)
    sx_ds, sy_ds = W2 / float(W), H2 / float(H)
    occ1 = (1.0 / (1.0 + np.exp(np.clip(sd1 / 1.4, -50.0, 50.0)))).astype(np.float32)
    occ2 = cv2.resize(occ1, (W2, H2), interpolation=cv2.INTER_AREA)
    mask_f1 = mask.astype(np.float32)
    mask_f2 = cv2.resize(mask_f1, (W2, H2), interpolation=cv2.INTER_AREA)
    cx2, cy2 = cx_s * sx_ds, cy_s * sy_ds

    def build_M(dx, dy, ang, sc, scale_xy=1.0):
        M = cv2.getRotationMatrix2D((cx_s * scale_xy, cy_s * scale_xy), ang, sc)
        M[0, 2] += dx * scale_xy
        M[1, 2] += dy * scale_xy
        return M

    def soft_iou_loss(params, full_res=False):
        dx, dy, ang = float(params[0]), float(params[1]), float(params[2])
        sc = float(params[3]) if use_scale else 1.0
        if (
            abs(dx) > max_shift
            or abs(dy) > max_shift
            or abs(ang) > max_angle
            or (use_scale and not (scale_range[0] <= sc <= scale_range[1]))
        ):
            return 1.0
        if full_res:
            M = build_M(dx, dy, ang, sc, scale_xy=1.0)
            w = cv2.warpAffine(mask_f1, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            inter = float((w * occ1).sum())
            union = float(w.sum() + occ1.sum() - inter)
        else:
            M = cv2.getRotationMatrix2D((cx2, cy2), ang, sc)
            M[0, 2] += dx * sx_ds
            M[1, 2] += dy * sy_ds
            w = cv2.warpAffine(mask_f2, M, (W2, H2), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            inter = float((w * occ2).sum())
            union = float(w.sum() + occ2.sum() - inter)
        return 1.0 - (inter / (union + 1e-6))

    # Stage A: Coarse angle (+ optional scale) sweep with analytic centroid alignment + zero-shift
    dx0 = float(np.clip(cx_s - cx_m, -max_shift, max_shift))
    dy0 = float(np.clip(cy_s - cy_m, -max_shift, max_shift))
    angles = np.linspace(-max_angle, max_angle, 25)
    scales = [0.96, 1.00, 1.04] if use_scale else [1.00]

    coarse = []
    for sc in scales:
        for ang in angles:
            # Analytic centroid shift after rotating+scaling around (cx_s, cy_s)
            rad = math.radians(-ang)  # OpenCV getRotationMatrix2D uses screen-CCW (+ang rotates y-down vector by -ang)
            rx = (cx_m - cx_s) * math.cos(rad) - (cy_m - cy_s) * math.sin(rad)
            ry = (cx_m - cx_s) * math.sin(rad) + (cy_m - cy_s) * math.cos(rad)
            dx_c = float(np.clip(-sc * rx, -max_shift, max_shift))
            dy_c = float(np.clip(-sc * ry, -max_shift, max_shift))
            for cand_dx, cand_dy in ((dx_c, dy_c), (0.0, 0.0)):
                p = [cand_dx, cand_dy, float(ang), sc] if use_scale else [cand_dx, cand_dy, float(ang)]
                coarse.append((soft_iou_loss(p, full_res=False), p))

    coarse.sort(key=lambda t: t[0])
    # Also sweep a 5x5 shift grid around top-2 angles (protects against cropped/asymmetric masks)
    shift_cands = list(coarse[:4])
    seen_ang = []
    for _, p in coarse:
        if all(abs(p[2] - a) >= 2.0 for a in seen_ang):
            seen_ang.append(p[2])
            for ox in (-12.0, -6.0, 0.0, 6.0, 12.0):
                for oy in (-12.0, -6.0, 0.0, 6.0, 12.0):
                    cand = list(p)
                    cand[0] = float(np.clip(p[0] + ox, -max_shift, max_shift))
                    cand[1] = float(np.clip(p[1] + oy, -max_shift, max_shift))
                    shift_cands.append((soft_iou_loss(cand, full_res=False), cand))
        if len(seen_ang) >= 2:
            break
    shift_cands.sort(key=lambda t: t[0])

    # Stage B: Powell refinement at 2x downsample from top-2 distinct starts
    bnds_opt = [(-max_shift, max_shift), (-max_shift, max_shift), (-max_angle, max_angle)]
    if use_scale:
        bnds_opt.append(scale_range)

    best_2x = shift_cands[0]
    starts = [shift_cands[0][1]]
    for _, cand in shift_cands[1:]:
        if abs(cand[2] - starts[0][2]) >= 1.5 or math.hypot(cand[0] - starts[0][0], cand[1] - starts[0][1]) >= 4.0:
            starts.append(cand)
            break

    for st in starts:
        res = minimize(
            soft_iou_loss,
            np.array(st, float),
            args=(False,),
            method="Powell",
            bounds=bnds_opt,
            options={"maxfev": 160, "xtol": 2e-2, "ftol": 2e-4},
        )
        if res.fun < best_2x[0]:
            best_2x = (float(res.fun), [float(x) for x in res.x])

    # Stage C: Final full-resolution Powell polish
    res_full = minimize(
        soft_iou_loss,
        np.array(best_2x[1], float),
        args=(True,),
        method="Powell",
        bounds=bnds_opt,
        options={"maxfev": 100, "xtol": 1e-2, "ftol": 1e-4},
    )
    dx_f, dy_f, ang_f = float(res_full.x[0]), float(res_full.x[1]), float(res_full.x[2])
    sc_f = float(res_full.x[3]) if use_scale else 1.0

    # Apply warp to binary mask and evaluate exact hard IoU gain
    M_full = build_M(dx_f, dy_f, ang_f, sc_f, scale_xy=1.0)
    mask_warped = cv2.warpAffine(
        mask_f1, M_full, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
    ) > 0.5
    iou_after = iou(spec, P_init, mask_warped)

    applied = bool(iou_after >= iou_before + min_gain)
    if applied:
        if orig_bgr is not None:
            orig_out = cv2.warpAffine(
                orig_bgr, M_full, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
        else:
            orig_out = None
        info = {
            "mode": mode,
            "applied": True,
            "dx": round(dx_f, 2),
            "dy": round(dy_f, 2),
            "angle_deg": round(ang_f, 3),
            "scale": round(sc_f, 4),
            "iou_before_align": round(iou_before, 4),
            "iou_after_align": round(iou_after, 4),
        }
        return mask_warped, orig_out, info

    info = {
        "mode": mode,
        "applied": False,
        "dx": 0.0,
        "dy": 0.0,
        "angle_deg": 0.0,
        "scale": 1.0,
        "iou_before_align": round(iou_before, 4),
        "iou_after_align": round(iou_before, 4),
    }
    return mask, orig_bgr, info


def to_shapely(spec, P, big=5000):
    Q = expand(spec, P)
    G = {}
    for k, p in Q.items():
        if p[0] == "c":
            G[k] = Point(p[1], p[2]).buffer(p[3], resolution=512)
        else:
            _, px, py, ang = p
            t = math.radians(ang)
            d = np.array([math.cos(t), math.sin(t)])
            nrm = np.array([d[1], -d[0]])  # left side (y down)
            o = np.array([px, py])
            G[k] = Polygon([o - d * big, o + d * big, o + d * big + nrm * big, o - d * big + nrm * big])
    g = spec.program(lambda n: G[n], lambda a, b: a.union(b), lambda a, b: a.intersection(b), lambda a, b: a.difference(b))
    circles = {k: p[1:] for k, p in Q.items() if p[0] == "c"}
    return g, circles, Q
