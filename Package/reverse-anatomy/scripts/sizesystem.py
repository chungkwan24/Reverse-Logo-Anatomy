#!/usr/bin/env python3
"""Size-system mode (v2 idea, from the Apple comparison): few circle sizes, reused many times.

1. Find the frame (enclosing circle / box) and test mirror symmetry.
2. Segment by curvature with a fine tolerance so small blend arcs survive.
3. Cluster all radii into the fewest sizes K that keep the shape (IoU within --keep of the fine fit).
   Big arcs near the frame share the frame circle. Arcs that no size can hold keep their own radius ("free").
4. Rebuild (true arcs, booleans where the drawing has real corners), score IoU, sizes used, corners.

Usage: python -I sizesystem.py SKETCH.png OUTDIR [--threshold 215] [--tol 0.006] [--keep 0.03] [--kmax 7]
"""
import argparse, json, math, os, sys, base64
import numpy as np, cv2
from scipy.optimize import least_squares
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import anatomy as A

COLS = ["#2e86ab", "#d1495b", "#3b9c5a", "#e0a100", "#8a5cf6", "#ef6f2e", "#1f9eaa", "#a23b72", "#555555"]


def symmetry(mask):
    ys, xs = np.nonzero(mask); cx, cy = xs.mean(), ys.mean(); best = (0, 0)
    for ang in range(0, 180, 2):
        M = cv2.getRotationMatrix2D((cx, cy), ang, 1); r = cv2.warpAffine(mask, M, mask.shape[::-1])
        f = np.roll(r[:, ::-1], int(round(2 * cx - mask.shape[1] + 1)), axis=1)
        iou = ((r > 0) & (f > 0)).sum() / max(((r > 0) | (f > 0)).sum(), 1)
        best = max(best, (float(iou), ang))
    return {"mirror_iou": round(best[0], 3), "axis_deg_from_vertical": best[1], "symmetric": best[0] > 0.9}


def frame(mask):
    ys, xs = np.nonzero(mask)
    (fx, fy), fr = cv2.minEnclosingCircle(np.c_[xs, ys].astype(np.float32))
    x, y, w, h = cv2.boundingRect(np.c_[xs, ys].astype(np.int32))
    return {"cx": fx, "cy": fy, "r": fr, "box": [x, y, w, h]}


def kmeans_log(r, w, K, it=60):
    lr = np.log(r); c = np.quantile(lr, np.linspace(0.05, 0.95, K))
    for _ in range(it):
        lab = np.argmin(np.abs(lr[:, None] - c[None]), 1)
        for k in range(K):
            if (lab == k).any():
                c[k] = np.average(lr[lab == k], weights=w[lab == k])
    return np.exp(np.sort(c))


def refit_centre(K, r):
    p = np.vstack(K["pts"])
    res = least_squares(lambda q: np.hypot(p[:, 0] - q[0], p[:, 1] - q[1]) - r, [K["cx"], K["cy"]])
    return res.x.tolist(), float(np.abs(np.hypot(p[:, 0] - res.x[0], p[:, 1] - res.x[1]) - r).max())


def apply_sizes(circles, sizes, fr, size, tol, free_tol):
    out = [dict(K) for K in circles]
    for K in out:
        K["r_fit"] = K["r"]; K["size_id"] = None; K["rel"] = []
        if K["r"] > 1.5 * size:
            K["rel"].append("near-straight, kept"); continue
        # frame circle: big arc hugging the enclosing circle
        if abs(K["r"] - fr["r"]) / fr["r"] < 0.1 and math.hypot(K["cx"] - fr["cx"], K["cy"] - fr["cy"]) < 0.08 * size:
            p = np.vstack(K["pts"]); e = np.abs(np.hypot(p[:, 0] - fr["cx"], p[:, 1] - fr["cy"]) - fr["r"]).max()
            if e < free_tol:
                K["cx"], K["cy"], K["r"] = fr["cx"], fr["cy"], fr["r"]; K["size_id"] = "F"; K["rel"].append("= frame circle"); continue
        order = np.argsort(np.abs(np.log(sizes / K["r"])))
        for k in order[:2]:  # nearest size, else the next one, if the arc still fits
            if abs(math.log(sizes[k] / K["r"])) > 0.35:
                break
            c, e = refit_centre(K, sizes[k])
            if e < free_tol:
                K["cx"], K["cy"] = c; K["r"] = float(sizes[k]); K["size_id"] = int(k); break
        if K["size_id"] is None:
            K["rel"].append("free radius (no size fits the drawn arc)")
    # reuse one circle instance: same size and nearly the same centre -> one circle drawn once
    for i, P in enumerate(out):
        for Q in out[i + 1:]:
            if P["size_id"] is not None and P["size_id"] == Q["size_id"] and math.hypot(P["cx"] - Q["cx"], P["cy"] - Q["cy"]) < 3 * tol:
                pts = P["pts"] + Q["pts"]; p = np.vstack(pts)
                res = least_squares(lambda q: np.hypot(p[:, 0] - q[0], p[:, 1] - q[1]) - P["r"], [P["cx"], P["cy"]])
                if np.abs(np.hypot(p[:, 0] - res.x[0], p[:, 1] - res.x[1]) - P["r"]).max() < free_tol:
                    P["cx"], P["cy"] = Q["cx"], Q["cy"] = res.x.tolist(); Q["same_as"] = out.index(P)
    return out


def corner_count(poly, size):
    p = A.resample(poly, size / 400)
    return len(A.corners(p, max(4, len(p) // 60)))


def render_svg_mask(d, W, H):
    try:
        import cairosvg
    except ImportError:
        return None
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}"><path d="{d}" fill="#000" fill-rule="evenodd"/></svg>'
    png = cairosvg.svg2png(bytestring=svg.encode(), output_width=W, output_height=H, background_color="white")
    return cv2.imdecode(np.frombuffer(png, np.uint8), 0) < 128


def evaluate(mask, contours, circ, size):
    paths = A.rebuild(contours, circ, size)
    sc, _ = A.score(mask, paths, contours, size)
    d = A.svg_path(paths)
    m = render_svg_mask(d, mask.shape[1], mask.shape[0])
    if m is not None:
        sc["svg_iou"] = round(float((m & (mask > 0)).sum() / max((m | (mask > 0)).sum(), 1)), 4)
    sc["corners"] = sum(corner_count(p, size) for p in A.sample_paths(paths))
    return paths, sc, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sketch"); ap.add_argument("outdir")
    ap.add_argument("--invert", action="store_true"); ap.add_argument("--threshold", type=int, default=None)
    ap.add_argument("--tol", type=float, default=0.006); ap.add_argument("--keep", type=float, default=0.03)
    ap.add_argument("--kmax", type=int, default=7)
    a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True)
    gray, mask = A.load_mask(a.sketch, a.invert, a.threshold)
    contours, circles, size, tol = A.build_model(mask, a.tol)
    fr = frame(mask); sym = symmetry(mask)
    src_corners = sum(corner_count(C["points"], size) for C in contours)
    for K in circles:
        K["ops"] = K.get("ops") or ["+"]
    base = [dict(K, r_fit=K["r"], size_id=None, rel=[]) for K in circles]
    _, sc0, _ = evaluate(mask, contours, base, size)
    r = np.array([K["r"] for K in circles if K["r"] <= 1.5 * size]); w = np.array([K["w"] for K in circles if K["r"] <= 1.5 * size])
    trials = []
    for K_ in range(2, a.kmax + 1):
        sizes = kmeans_log(r, w, K_)
        for ft in (2.5, 3.5):
            circ = apply_sizes(circles, sizes, fr, size, tol, ft * tol)
            paths, sc, d = evaluate(mask, contours, circ, size)
            used = {K["size_id"] for K in circ if K["size_id"] is not None}
            free = sum(1 for K in circ if K["size_id"] is None and K["r"] <= 1.5 * size)
            trials.append({"K": K_, "free_tol": ft, "sizes": sizes, "circ": circ, "paths": paths, "sc": sc, "d": d, "used": used, "free": free})
            print(f"K={K_} ft={ft} sizes={np.round(sizes,1).tolist()} iou={sc['iou']} svg={sc.get('svg_iou')} free={free} corners={sc['corners']}", file=sys.stderr)
    ok = [t for t in trials if t["sc"]["iou"] >= sc0["iou"] - a.keep]
    # fewest distinct radii in use (sizes + free ones), then best IoU
    pick = min(ok or trials, key=lambda t: (len(t["used"]) + t["free"], -t["sc"]["iou"]))
    write(a, gray, mask, pick, sc0, fr, sym, src_corners, size, len(circles))


def write(a, gray, mask, t, sc0, fr, sym, src_corners, size, n_circ):
    H, W = mask.shape; circ = t["circ"]; d = t["d"]; sizes = t["sizes"]
    used_ids = sorted({i for P in t["paths"] for i in P["circle_ids"]})
    labels = {}
    for k in sorted(t["used"], key=lambda k: (k != "F", -sizes[k] if k != "F" else 0)):
        labels[k] = "F" if k == "F" else f"S{len(labels) + (0 if 'F' in labels else 1)}"
    inst = [i for i in used_ids if "same_as" not in circ[i] or circ[i]["same_as"] not in used_ids]
    count = {k: sum(1 for i in inst if circ[i]["size_id"] == k) for k in labels}
    open(os.path.join(a.outdir, "logo.svg"), "w").write(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">\n<g id="Logo"><path d="{d}" fill="#1a1a1a" fill-rule="evenodd"/></g>\n</svg>\n')
    b64 = base64.b64encode(open(a.sketch, "rb").read()).decode()
    g = []
    for i in inst:
        K = circ[i]; k = K["size_id"]; lab = labels.get(k, "free")
        col = COLS[list(labels).index(k) % len(COLS)] if k in labels else "#999999"
        dash = ' stroke-dasharray="2 3"' if K["ops"] == ["-"] else ""
        g.append(f'<g id="C{i}_{lab}"><circle cx="{K["cx"]:.2f}" cy="{K["cy"]:.2f}" r="{K["r"]:.2f}" fill="none" stroke="{col}" stroke-width="1.2"{dash}/>'
                 f'<circle cx="{K["cx"]:.2f}" cy="{K["cy"]:.2f}" r="2" fill="{col}"/></g>')
    leg = [f'<text x="12" y="{16 + 15 * j}" fill="{COLS[j % len(COLS)]}">{labels[k]} r={fr["r"] if k == "F" else sizes[k]:.1f}px ×{count[k]}'
           f'{"" if k == "F" or j == 0 else ""}</text>' for j, k in enumerate(labels)]
    nfree = sum(1 for i in used_ids if circ[i]["size_id"] is None and circ[i]["r"] <= 1.5 * size)
    leg.append(f'<text x="12" y="{16 + 15 * len(labels)}" fill="#999">grey = free radius ×{nfree}; dotted = cut away (−)</text>')
    fx, fy, frr = fr["cx"], fr["cy"], fr["r"]; bx, by, bw, bh = fr["box"]
    cons = (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 {W} {H}" width="{W}" height="{H}">\n'
            f'<g id="00_Source" opacity="0.3"><image width="{W}" height="{H}" xlink:href="data:image/png;base64,{b64}"/></g>\n'
            f'<g id="01_Logo" opacity="0.8"><path d="{d}" fill="#1a1a1a" fill-rule="evenodd"/></g>\n'
            f'<g id="02_Frame"><rect x="{bx}" y="{by}" width="{bw}" height="{bh}" fill="none" stroke="#bbb" stroke-width="0.8"/>'
            f'<circle cx="{fx:.2f}" cy="{fy:.2f}" r="{frr:.2f}" fill="none" stroke="#bbb" stroke-width="0.8"/></g>\n'
            f'<g id="03_Circles">\n' + "\n".join(g) + '\n</g>\n<g id="04_Legend" font-family="Arial" font-size="11">' + "".join(leg) + '</g>\n</svg>\n')
    open(os.path.join(a.outdir, "construction.svg"), "w").write(cons)
    ov = cv2.addWeighted(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), 0.45, np.full((H, W, 3), 255, np.uint8), 0.55, 0)
    for p in A.sample_paths(t["paths"]):
        cv2.polylines(ov, [np.round(p).astype(np.int32)], True, (40, 40, 220), 2, cv2.LINE_AA)
    cv2.imwrite(os.path.join(a.outdir, "overlay.png"), ov)
    sc = t["sc"]
    summary = {"frame": {"circle_r": round(fr["r"], 1), "box": fr["box"]}, "symmetry": sym,
               "fine_fit": {"circles": n_circ, "distinct_radii": n_circ, "iou": sc0["iou"], "svg_iou": sc0.get("svg_iou"), "corners": sc0["corners"]},
               "size_system": {"sizes": {labels[k]: round(fr["r"] if k == "F" else float(sizes[k]), 1) for k in labels},
                               "uses": {labels[k]: count[k] for k in labels}, "free_radii": nfree,
                               "ratios_to_smallest": {labels[k]: round((fr["r"] if k == "F" else float(sizes[k])) / min(float(sizes[j]) for j in labels if j != "F"), 2) for k in labels} if any(k != "F" for k in labels) else {},
                               "circles": len(inst), "arcs": len(used_ids), "iou": sc["iou"], "svg_iou": sc.get("svg_iou"), "hausdorff_pct": sc["hausdorff_pct"], "corners": sc["corners"]},
               "source_corners": src_corners}
    summary["circles"] = [{"id": f"C{i}", "size": labels.get(circ[i]["size_id"], "free"), "r": round(circ[i]["r"], 1), "r_fitted": round(circ[i]["r_fit"], 1),
                           "cx": round(circ[i]["cx"], 1), "cy": round(circ[i]["cy"], 1), "role": circ[i]["ops"], "notes": circ[i]["rel"]} for i in used_ids]
    json.dump(summary, open(os.path.join(a.outdir, "anatomy.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "circles"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
