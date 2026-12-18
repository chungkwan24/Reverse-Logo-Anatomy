#!/usr/bin/env python3
"""Centre-line mode for brush-stroke / monoline logos.

Fits circles to the middle of each stroke instead of to both outline edges, so one circle
describes one stroke. Stroke width (and taper) is measured from the drawing and kept.
Solid blobs (pupils, filled areas) are handed to the outline method in anatomy.py.

Usage:
  python centerline.py SKETCH.png OUTDIR [--modes faithful,balanced,strict] [--threshold 215] [--tol 0.015]
"""
import argparse, json, math, os, sys, base64
import numpy as np
import cv2
from skimage.morphology import skeletonize
from shapely.geometry import Polygon, Point, LineString
from shapely.ops import unary_union
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import anatomy as A  # noqa: E402

PHI = A.PHI
NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


# ---------------------------------------------------------------- skeleton -> branches
def trace_branches(skel):
    H, W = skel.shape
    pts = set(zip(*np.nonzero(skel)))
    nbrs = lambda p: [(p[0] + dy, p[1] + dx) for dy, dx in NB if (p[0] + dy, p[1] + dx) in pts]
    deg = {p: len(nbrs(p)) for p in pts}
    nodes = {p for p in pts if deg[p] != 2}
    seen_edges, branches = set(), []
    for n in nodes:
        for q in nbrs(n):
            if (n, q) in seen_edges:
                continue
            path = [n, q]; seen_edges |= {(n, q), (q, n)}
            prev, cur = n, q
            while cur not in nodes:
                nx = [r for r in nbrs(cur) if r != prev and (cur, r) not in seen_edges]
                if not nx:
                    break
                r = nx[0]; seen_edges |= {(cur, r), (r, cur)}
                path.append(r); prev, cur = cur, r
            branches.append({"pix": path, "closed": False})
    # pure loops (no nodes)
    left = pts - {p for b in branches for p in b["pix"]}
    while left:
        s = next(iter(left)); path = [s]; prev = None; cur = s
        while True:
            nx = [r for r in nbrs(cur) if r != prev and r in left and r not in path[-3:]]
            if not nx or (len(path) > 3 and s in nbrs(cur) and nx[0] == s):
                break
            prev, cur = cur, nx[0]
            if cur == s:
                break
            path.append(cur)
        left -= set(path)
        if len(path) > 8:
            branches.append({"pix": path, "closed": True})
    return branches, deg


def prune(branches, deg, dist, min_len_factor=2.5):
    out = []
    for b in branches:
        p = b["pix"]
        if b["closed"]:
            out.append(b); continue
        end_free = deg[p[0]] == 1 or deg[p[-1]] == 1
        hw = max(dist[p[0]], dist[p[-1]], 1.0)
        if end_free and len(p) < min_len_factor * hw:
            continue  # spur from a blobby end
        out.append(b)
    return out


# ---------------------------------------------------------------- fit
def resample_open(c, step):
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
    n = max(int(d[-1] / step), 6)
    t = np.linspace(0, d[-1], n)
    return np.c_[np.interp(t, d, c[:, 0]), np.interp(t, d, c[:, 1])]


def smooth_open(p, s):
    if len(p) < 7:
        return p
    k = int(3 * s) | 1
    pad = np.vstack([np.repeat(p[:1], k, 0), p, np.repeat(p[-1:], k, 0)])
    w = np.exp(-0.5 * (np.arange(-k, k + 1) / s) ** 2); w /= w.sum()
    q = np.c_[np.convolve(pad[:, 0], w, "same"), np.convolve(pad[:, 1], w, "same")][k:-k]
    q[0], q[-1] = p[0], p[-1]
    return q


def width_at(dist, pts):
    h, w = dist.shape
    ix = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1); iy = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
    return dist[iy, ix]


def build_centerline_model(mask, tol_rel):
    ys, xs = np.nonzero(mask); size = max(np.ptp(xs), np.ptp(ys)); tol = tol_rel * size
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    skel = skeletonize(mask > 0)
    hw_med = float(np.median(dist[skel]))
    # skeleton inside solid blobs is not a stroke
    blob_core = skel & (dist > 2.2 * hw_med)
    # a whole component whose skeleton is short for its thickness is a blob (pupil, dot, solid horn)
    n, lab = cv2.connectedComponents(mask)
    for i in range(1, n):
        comp = lab == i
        L, md = int((skel & comp).sum()), float(dist[comp].max())
        if L < 5 * md:
            blob_core |= skel & comp
    skel_s = skel & ~cv2.dilate(blob_core.astype(np.uint8), np.ones((3, 3)), iterations=int(2 * hw_med)).astype(bool)
    branches, deg = trace_branches(skel_s)
    branches = prune(branches, deg, dist)
    step = size / 400
    strokes = []
    for b in branches:
        c = np.array([(x, y) for y, x in b["pix"]], float)
        if len(c) < 6:
            continue
        if b["closed"]:
            p = A.smooth(A.resample(c, step), 2.0)
            segs, full = A.segment_contour(p, tol, size)
        else:
            p = smooth_open(resample_open(c, step), 2.0)
            segs = A.split_fit(p, tol, size, max(5, len(p) // 40))
            segs = A.merge_runs(segs, tol * 1.15, size, closed=False)
            full = False
        hw = width_at(dist, p)
        strokes.append({"points": p, "hw": hw, "segs": segs, "closed": b["closed"], "full": full})
    # one circle per distinct centre-line arc; merge duplicates across strokes
    circles = []
    for S in strokes:
        S["prims"] = []
        for q, (kind, g) in S["segs"]:
            L = float(np.hypot(*np.diff(q, axis=0).T).sum())
            hq = width_at(dist, q)
            if kind == "circle":
                cx, cy, r = g; hit = None
                for k, K in enumerate(circles):
                    if math.hypot(K["cx"] - cx, K["cy"] - cy) < 2 * tol and abs(K["r"] - r) < 2 * tol:
                        hit = k; break
                if hit is None:
                    circles.append({"cx": cx, "cy": cy, "r": r, "w": L, "pts": [], "adj": set(), "ops": ["stroke"]}); hit = len(circles) - 1
                else:
                    K = circles[hit]; w = K["w"] + L
                    for key, v in (("cx", cx), ("cy", cy), ("r", r)):
                        K[key] = (K[key] * K["w"] + v * L) / w
                    K["w"] = w
                circles[hit]["pts"].append(q)
                S["prims"].append(("circle", hit, q, hq))
            else:
                S["prims"].append(("line", g, q, hq))
    return strokes, circles, size, tol, dist, hw_med


# ---------------------------------------------------------------- rebuild strokes
def sample_prim(prim, a, b, mid, step=1.0):
    if prim[0] == "circle":
        cx, cy, r = prim[1]
        la, sw, span = A.arc_flags(cx, cy, a, b, mid)
        t0 = math.atan2(a[1] - cy, a[0] - cx); sgn = 1 if sw else -1
        t = t0 + sgn * np.linspace(0, span, max(8, int(span * r / step)))
        return np.c_[cx + r * np.cos(t), cy + r * np.sin(t)]
    return np.linspace(a, b, max(2, int(np.hypot(*(np.array(b) - a)) / step)))


def stroke_polygon(line, hw0, hw1):
    if len(line) < 2:
        return None
    d = np.gradient(line, axis=0); n = np.c_[-d[:, 1], d[:, 0]]; n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    w = np.linspace(hw0, hw1, len(line))[:, None]
    left, right = line + n * w, line - n * w
    poly = Polygon(np.vstack([left, right[::-1]])).buffer(0)
    caps = [Point(*line[0]).buffer(hw0, 32), Point(*line[-1]).buffer(hw1, 32)]
    return unary_union([poly] + caps)


def rebuild_strokes(strokes, circles, size):
    shapes, centre_paths = [], []
    for S in strokes:
        prims = []
        for kind, ref, q, hq in S["prims"]:
            if kind == "circle":
                K = circles[ref]; prims.append((("circle", (K["cx"], K["cy"], K["r"])), q, hq, ref))
            else:
                prims.append((("line", ref), q, hq, None))
        n = len(prims)
        if n == 0:
            continue
        if S["full"]:
            prim, q, hq, ref = prims[0]
            cx, cy, r = prim[1]; t = np.linspace(0, 2 * np.pi, 256)
            ring = Point(cx, cy).buffer(r + np.median(hq), 128).difference(Point(cx, cy).buffer(max(r - np.median(hq), 0.1), 128))
            shapes.append(ring)
            centre_paths.append({"d": f"M{cx - r:.2f},{cy:.2f}A{r:.2f},{r:.2f} 0 1 1 {cx + r:.2f},{cy:.2f}A{r:.2f},{r:.2f} 0 1 1 {cx - r:.2f},{cy:.2f}Z", "w": float(2 * np.median(hq))})
            continue
        J = []
        rng = range(n) if S["closed"] else range(n - 1)
        for i in rng:
            P, q, _, _ = prims[i]; Q = prims[(i + 1) % n][0]
            J.append(A.joint(P, Q, q[-1], size)[0])
        d = []
        for i, (prim, q, hq, ref) in enumerate(prims):
            if S["closed"]:
                a, b = J[i - 1], J[i]
            else:
                a = A.proj(prim, q[0]) if i == 0 else J[i - 1]
                b = A.proj(prim, q[-1]) if i == n - 1 else J[i]
            line = sample_prim(prim, a, b, q[len(q) // 2])
            k = max(1, len(hq) // 6)
            poly = stroke_polygon(line, float(np.median(hq[:k])), float(np.median(hq[-k:])))
            if poly is not None:
                shapes.append(poly)
            if not d:
                d.append(f"M{a[0]:.2f},{a[1]:.2f}")
            if prim[0] == "circle":
                cx, cy, r = prim[1]; la, sw, _ = A.arc_flags(cx, cy, a, b, q[len(q) // 2])
                d.append(f"A{r:.2f},{r:.2f} 0 {la} {sw} {b[0]:.2f},{b[1]:.2f}")
            else:
                d.append(f"L{b[0]:.2f},{b[1]:.2f}")
        centre_paths.append({"d": "".join(d) + ("Z" if S["closed"] else ""), "w": float(2 * np.median(np.concatenate([p[2] for p in prims])))})
    return shapes, centre_paths


# ---------------------------------------------------------------- blobs via outline method
def blob_shapes(mask, stroke_union, mode, tol_rel):
    H, W = mask.shape
    sm = np.zeros_like(mask)
    for g in getattr(stroke_union, "geoms", [stroke_union]):
        if g.is_empty:
            continue
        cv2.fillPoly(sm, [np.round(np.array(g.exterior.coords)).astype(np.int32)], 255)
        for hole in g.interiors:
            cv2.fillPoly(sm, [np.round(np.array(hole.coords)).astype(np.int32)], 0)
    res = cv2.bitwise_and(mask, cv2.bitwise_not(cv2.dilate(sm, np.ones((5, 5), np.uint8))))
    res = cv2.morphologyEx(res, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(res)
    keep = np.zeros_like(res)
    ys, xs = np.nonzero(mask); size = max(np.ptp(xs), np.ptp(ys))
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] > (0.035 * size) ** 2:
            keep[lab == i] = 255
    # grow blobs back into the stroke a little so they weld on
    keep = cv2.bitwise_and(cv2.dilate(keep, np.ones((5, 5), np.uint8), iterations=2), mask)
    if keep.max() == 0:
        return [], [], None
    contours, circles, bsize, tol = A.build_model(keep, tol_rel)
    snapped, r0 = A.snap(circles, bsize, tol, mode)
    paths = A.rebuild(contours, snapped, bsize)
    polys = A.sample_paths(paths)
    # even-odd assemble
    shp = None
    for p in polys:
        if len(p) < 4:
            continue
        g = Polygon(p).buffer(0)
        shp = g if shp is None else shp.symmetric_difference(g)
    return [shp] if shp is not None else [], snapped, paths


# ---------------------------------------------------------------- snap centre-line circles
def snap_centre(circles, size, tol, mode, r0=None):
    out = [dict(K) for K in circles]
    if not out:
        return out, r0
    if r0 is None:
        r0 = A.phi_ladder([K for K in circles if K["r"] < 1.5 * size] or circles, size)
    limit = {"faithful": 0.0, "balanced": 0.16, "strict": 1e9}[mode]
    for K in out:
        K["r_fit"] = K["r"]; K["n"] = round(math.log(K["r"] / r0, PHI)); target = r0 * PHI ** K["n"]
        K["on_ladder"] = abs(target - K["r"]) / K["r"] < 0.01
        if K["r"] < 1.5 * size and abs(target - K["r"]) / K["r"] <= limit:
            K["r"] = target; K["on_ladder"] = True
            p = np.vstack(K["pts"]); r = K["r"]
            K["cx"], K["cy"] = least_squares(lambda q: np.hypot(p[:, 0] - q[0], p[:, 1] - q[1]) - r, [K["cx"], K["cy"]]).x.tolist()
    return out, r0


# ---------------------------------------------------------------- output
def to_svg_d(geom):
    d = []
    for g in getattr(geom, "geoms", [geom]):
        if g.is_empty or g.geom_type != "Polygon":
            continue
        for ring in [g.exterior] + list(g.interiors):
            c = np.array(ring.simplify(0.35).coords)
            d.append("M" + "L".join(f"{x:.2f},{y:.2f}" for x, y in c[:-1]) + "Z")
    return " ".join(d)


def raster(geom, shape):
    m = np.zeros(shape, np.uint8)
    for g in getattr(geom, "geoms", [geom]):
        if g.is_empty or g.geom_type != "Polygon":
            continue
        cv2.fillPoly(m, [np.round(np.array(g.exterior.coords)).astype(np.int32)], 255)
        for h in g.interiors:
            cv2.fillPoly(m, [np.round(np.array(h.coords)).astype(np.int32)], 0)
    return m


def run(sketch, outdir, modes, threshold, invert, tol_rel):
    os.makedirs(outdir, exist_ok=True)
    gray, mask = A.load_mask(sketch, invert, threshold)
    H, W = mask.shape
    strokes, circles, size, tol, dist, hw_med = build_centerline_model(mask, tol_rel)
    with open(sketch, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    ext = os.path.splitext(sketch)[1].lower().strip(".").replace("jpg", "jpeg") or "png"
    summary = {}
    for mode in modes:
        snapped, r0 = snap_centre(circles, size, tol, mode)
        sh, centre_paths = rebuild_strokes(strokes, snapped, size)
        stroke_union = unary_union(sh).buffer(0)
        bsh, bcircles, _ = blob_shapes(mask, stroke_union, mode, tol_rel)
        logo = unary_union([stroke_union] + bsh).buffer(0)
        rec = raster(logo, mask.shape)
        a, b = mask > 0, rec > 0
        iou = float((a & b).sum() / max((a | b).sum(), 1))
        used = sorted({ref for S in strokes for kind, ref, q, hq in S["prims"] if kind == "circle"})
        d = to_svg_d(logo)
        open(os.path.join(outdir, f"logo-{mode}.svg"), "w").write(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}"><g id="Logo"><path d="{d}" fill="#1a1a1a" fill-rule="evenodd"/></g></svg>\n')
        fs = max(10, size / 60)
        circ_svg = []
        for i in used:
            K = snapped[i]
            dash = "" if K.get("on_ladder") else ' stroke-dasharray="6 4"'
            circ_svg.append(f'<g id="S{i}"><circle cx="{K["cx"]:.2f}" cy="{K["cy"]:.2f}" r="{K["r"]:.2f}" fill="none" stroke="#2e86ab" stroke-width="1"{dash}/>'
                            f'<circle cx="{K["cx"]:.2f}" cy="{K["cy"]:.2f}" r="2.5" fill="#2e86ab"/>'
                            f'<text x="{K["cx"] + 5:.1f}" y="{K["cy"] - 5:.1f}" font-family="Arial" font-size="{fs:.0f}" fill="#2e86ab">S{i} {A.phi_label(K["n"])}{"" if K.get("on_ladder") else " (off)"}</text></g>')
        blob_svg = []
        for j, K in enumerate(bcircles or []):
            col = "#d1495b" if K["ops"] == ["-"] else "#8a5cf6"
            blob_svg.append(f'<circle cx="{K["cx"]:.2f}" cy="{K["cy"]:.2f}" r="{K["r"]:.2f}" fill="none" stroke="{col}" stroke-width="1"/>')
        cl = "\n".join(f'<path d="{c["d"]}" fill="none" stroke="#e07a1f" stroke-width="{c["w"]:.1f}" stroke-linecap="round" stroke-linejoin="round" opacity="0.55"/>' for c in centre_paths)
        cons = (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 {W} {H}" width="{W}" height="{H}">\n'
                f'<g id="00_Sketch_reference" opacity="0.3"><image width="{W}" height="{H}" xlink:href="data:image/{ext};base64,{b64}"/></g>\n'
                f'<g id="01_Logo" opacity="0.8"><path d="{d}" fill="#1a1a1a" fill-rule="evenodd"/></g>\n'
                f'<g id="02_Centre_lines_editable_strokes">\n{cl}\n</g>\n'
                f'<g id="03_Stroke_circles">\n' + "\n".join(circ_svg) + "\n</g>\n"
                f'<g id="04_Fill_circles">\n' + "\n".join(blob_svg) + "\n</g>\n"
                f'<g id="05_Legend" font-family="Arial" font-size="{max(11, size / 50):.0f}">'
                f'<text x="16" y="{H - 52}" fill="#2e86ab">blue S: centre-line circle of a stroke, radius r₀·φⁿ</text>'
                f'<text x="16" y="{H - 34}" fill="#e07a1f">orange: centre-line as a real stroke with true arcs (edit in Illustrator, add a width profile)</text>'
                f'<text x="16" y="{H - 16}" fill="#444">r₀ = {r0:.2f}px · stroke half-width median {hw_med:.1f}px · dashed = kept off the ladder</text></g>\n</svg>\n')
        open(os.path.join(outdir, f"construction-{mode}.svg"), "w").write(cons)
        ov = cv2.addWeighted(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), 0.45, np.full((H, W, 3), 255, np.uint8), 0.55, 0)
        for i in used:
            K = snapped[i]; cv2.circle(ov, (int(K["cx"]), int(K["cy"])), int(K["r"]), (180, 130, 40), 1, cv2.LINE_AA)
        cs, _ = cv2.findContours(rec, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(ov, cs, -1, (40, 40, 220), 2, cv2.LINE_AA)
        nb = len(bcircles or [])
        cv2.putText(ov, f"centre-line {mode}: IoU {iou:.3f}  stroke circles {len(used)} + fill {nb}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.imwrite(os.path.join(outdir, f"overlay-{mode}.png"), ov)
        data = {"mode": mode, "method": "centre-line", "r0": r0, "iou": round(iou, 4), "stroke_half_width_median": hw_med,
                "stroke_circles": [{"id": f"S{i}", "cx": round(snapped[i]["cx"], 2), "cy": round(snapped[i]["cy"], 2), "r": round(snapped[i]["r"], 2),
                                    "r_fitted": round(snapped[i]["r_fit"], 2), "n": snapped[i]["n"], "on_ladder": bool(snapped[i].get("on_ladder"))} for i in used],
                "fill_circles": [{"cx": round(K["cx"], 2), "cy": round(K["cy"], 2), "r": round(K["r"], 2), "role": K["ops"], "n": K.get("n")} for K in (bcircles or [])],
                "centre_paths": centre_paths}
        json.dump(data, open(os.path.join(outdir, f"anatomy-{mode}.json"), "w"), ensure_ascii=False, indent=1)
        summary[mode] = {"iou": round(iou, 4), "stroke_circles": len(used), "fill_circles": nb,
                         "on_ladder": sum(1 for i in used if snapped[i].get("on_ladder")),
                         "distinct_sizes": len({snapped[i]["n"] if snapped[i].get("on_ladder") else round(snapped[i]["r"]) for i in used}), "r0_px": round(r0, 2)}
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sketch"); ap.add_argument("outdir")
    ap.add_argument("--modes", default="faithful,balanced,strict")
    ap.add_argument("--threshold", type=int, default=None)
    ap.add_argument("--light", "--invert", dest="light", action="store_true", help="logo is light on a dark/coloured background (--invert kept as alias)")
    ap.add_argument("--tol", type=float, default=0.015)
    a = ap.parse_args()
    print(json.dumps(run(a.sketch, a.outdir, a.modes.split(","), a.threshold, a.light, a.tol), indent=1))


if __name__ == "__main__":
    main()
