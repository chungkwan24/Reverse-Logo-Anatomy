#!/usr/bin/env python3
"""Reverse logo anatomy: hand-drawn sketch -> circles on a golden-ratio ladder -> boolean-built vector logo.

Usage:
  python anatomy.py SKETCH.png OUTDIR [--modes faithful,balanced,strict] [--invert] [--tol 0.012]

Writes per mode: logo-<mode>.svg, construction-<mode>.svg, overlay-<mode>.png, and anatomy-<mode>.json.
"""
import argparse, json, math, os, sys, base64
import numpy as np
import cv2
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import preprocess  # noqa: E402

PHI = (1 + 5 ** 0.5) / 2


# ---------------------------------------------------------------- 1. clean
def load_mask(path, invert=False, threshold=None, light=False):
    return preprocess.load_mask(path, light=bool(light or invert), threshold=threshold, smooth_edges=True)


# ---------------------------------------------------------------- 2. vectorize + segment
def resample(c, step):
    c = np.vstack([c, c[:1]]).astype(float)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
    n = max(int(d[-1] / step), 24)
    t = np.linspace(0, d[-1], n, endpoint=False)
    return np.c_[np.interp(t, d, c[:, 0]), np.interp(t, d, c[:, 1])]


def smooth(p, s):
    k = int(3 * s) | 1
    pad = np.vstack([p[-k:], p, p[:k]])
    w = np.exp(-0.5 * (np.arange(-k, k + 1) / s) ** 2); w /= w.sum()
    return np.c_[np.convolve(pad[:, 0], w, "same"), np.convolve(pad[:, 1], w, "same")][k:-k]


def fit_circle(p):
    x, y = p[:, 0], p[:, 1]
    A = np.c_[2 * x, 2 * y, np.ones(len(p))]
    sol, *_ = np.linalg.lstsq(A, x * x + y * y, rcond=None)
    cx, cy = sol[:2]; r = math.sqrt(max(sol[2] + cx * cx + cy * cy, 1e-9))
    res = least_squares(lambda q: np.hypot(x - q[0], y - q[1]) - q[2], [cx, cy, r])
    cx, cy, r = res.x
    err = np.abs(np.hypot(x - cx, y - cy) - abs(r))
    return (cx, cy, abs(r)), err


def fit_line(p):
    m = p.mean(0); u, s, vt = np.linalg.svd(p - m)
    d = vt[0]; nrm = np.array([-d[1], d[0]])
    return (m, d), np.abs((p - m) @ nrm)


def corners(p, k, thresh_deg=38):
    n = len(p)
    a = p[(np.arange(n) - k) % n]; b = p[(np.arange(n) + k) % n]
    v1, v2 = p - a, b - p
    ang = np.degrees(np.abs(np.arctan2(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0], (v1 * v2).sum(1))))
    h = max(1, k // 2)
    idx = [i for i in range(n) if ang[i] > thresh_deg and ang[i] >= ang[(np.arange(i - h, i + h + 1)) % n].max()]
    # simple non-max suppression
    out = []
    for i in sorted(idx, key=lambda i: -ang[i]):
        if all(min(abs(i - j), n - abs(i - j)) > k for j in out):
            out.append(i)
    return sorted(out)


def classify(p, tol, size):
    """Return ('circle', (cx,cy,r)) or ('line', (m,d)) or None if nothing fits."""
    circ, ce = fit_circle(p)
    lin, le = fit_line(p)
    seglen = np.hypot(*(p[-1] - p[0]))
    if le.max() < tol and (ce.max() >= tol * 0.6 or circ[2] > 6 * size):
        return ("line", lin), le.max()
    if ce.max() < tol and circ[2] < 6 * size:
        return ("circle", circ), ce.max()
    return None, min(ce.max(), le.max())


def split_fit(p, tol, size, minpts):
    prim, e = classify(p, tol, size)
    if prim or len(p) < 2 * minpts:
        if not prim:  # tiny piece: force a circle/line
            circ, ce = fit_circle(p); lin, le = fit_line(p)
            prim = ("line", lin) if le.max() <= ce.max() else ("circle", circ)
        return [(p, prim)]
    # split where the chord deviation is largest
    a, b = p[0], p[-1]; ab = b - a
    dev = np.abs(ab[0] * (p - a)[:, 1] - ab[1] * (p - a)[:, 0]) / (np.hypot(*ab) + 1e-9)
    i = int(np.clip(np.argmax(dev[minpts:-minpts]) + minpts, minpts, len(p) - minpts)) if len(p) > 2 * minpts else len(p) // 2
    if dev.max() < tol:  # nearly straight chord but not fitting: split in half
        i = len(p) // 2
    return split_fit(p[: i + 1], tol, size, minpts) + split_fit(p[i:], tol, size, minpts)


def merge_runs(segs, tol, size, closed=True):
    changed = True
    while changed and len(segs) > 1:
        changed = False
        rng = range(len(segs)) if closed else range(len(segs) - 1)
        best = None
        for i in rng:
            j = (i + 1) % len(segs)
            p = np.vstack([segs[i][0], segs[j][0][1:]])
            prim, e = classify(p, tol, size)
            if prim and (best is None or e < best[0]):
                best = (e, i, j, p, prim)
        if best:
            _, i, j, p, prim = best
            if j == 0:
                segs = [(p, prim)] + segs[1:i]
            else:
                segs = segs[:i] + [(p, prim)] + segs[j + 1:]
            changed = True
    return segs


def segment_contour(p, tol, size):
    n = len(p)
    whole, e = classify(p, tol, size)
    if whole and whole[0] == "circle":
        return [(p, whole)], True
    k = max(4, n // 60)
    cs = corners(p, k)
    if len(cs) < 2:
        cs = [0, n // 2] if not cs else [cs[0], (cs[0] + n // 2) % n]
    cs = sorted(cs)
    pieces = []
    for a, b in zip(cs, cs[1:] + [cs[0] + n]):
        idx = np.arange(a, b + 1) % n
        pieces.append(p[idx])
    segs = []
    for q in pieces:
        segs += split_fit(q, tol, size, max(6, n // 80))
    return merge_runs(segs, tol * 1.15, size), False


# ---------------------------------------------------------------- 3. primitives + relations
def build_model(mask, tol_rel):
    cnts, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    ys, xs = np.nonzero(mask)
    size = max(np.ptp(xs), np.ptp(ys))
    tol = tol_rel * size
    step = size / 400
    contours = []
    for ci, c in enumerate(cnts):
        c = c[:, 0, :].astype(float)
        if cv2.contourArea(c.astype(np.float32)) < (0.02 * size) ** 2:
            continue
        p = smooth(resample(c, step), 2.5)
        segs, full = segment_contour(p, tol, size)
        contours.append({"hole": bool(hier[0][ci][3] >= 0), "points": p, "segs": segs, "full": full})
    # collect circles across all contours and merge duplicates
    circles = []
    for C in contours:
        C["prims"] = []
        for q, (kind, g) in C["segs"]:
            L = float(np.hypot(*np.diff(q, axis=0).T).sum())
            if kind == "circle":
                cx, cy, r = g
                hit = None
                for k, K in enumerate(circles):
                    if math.hypot(K["cx"] - cx, K["cy"] - cy) < 1.5 * tol and abs(K["r"] - r) < 1.5 * tol:
                        hit = k; break
                if hit is None:
                    circles.append({"cx": cx, "cy": cy, "r": r, "w": L, "pts": [], "adj": set()}); hit = len(circles) - 1
                else:
                    K = circles[hit]; w = K["w"] + L
                    for key, v in (("cx", cx), ("cy", cy), ("r", r)):
                        K[key] = (K[key] * K["w"] + v * L) / w
                    K["w"] = w
                circles[hit]["pts"].append(q)
                C["prims"].append(("circle", hit, q))
            else:
                C["prims"].append(("line", g, q))
    for C in contours:
        ids = [ref for kind, ref, q in C["prims"] if kind == "circle"]
        for a, b in zip(ids, ids[1:] + ids[:1]):
            if a != b:
                circles[a]["adj"].add(b); circles[b]["adj"].add(a)
    # mark each circle use as + (material inside circle) or - (circle cuts away)
    for C in contours:
        for kind, ref, q in C["prims"]:
            if kind != "circle":
                continue
            K = circles[ref]
            m = q[len(q) // 2]
            v = np.array([K["cx"], K["cy"]]) - m; v /= np.linalg.norm(v) + 1e-9
            t = (m + v * max(3, 0.01 * size)).astype(int)
            inside = mask[np.clip(t[1], 0, mask.shape[0] - 1), np.clip(t[0], 0, mask.shape[1] - 1)] > 0
            K.setdefault("ops", set()).add("+" if inside else "-")
    for K in circles:
        K["ops"] = sorted(K.get("ops", []))
    return contours, circles, size, tol


# ---------------------------------------------------------------- 4. snap to the phi ladder
def phi_ladder(circles, size):
    rs = np.array([K["r"] for K in circles]); ws = np.array([K["w"] for K in circles])
    lg = np.log(rs) / np.log(PHI)
    best = None
    for u in np.linspace(0, 1, 2000, endpoint=False):
        f = lg - u; d = f - np.round(f)
        cost = float((ws * d * d).sum())
        if best is None or cost < best[0]:
            best = (cost, u)
    u = best[1]
    n_min = math.floor(lg.min() - u + 0.5)
    r0 = PHI ** (u + n_min)
    return r0


def stroke_pairs(circles, size):
    """Two outline arcs of one drawn stroke = two near-concentric circles whose radii differ by the stroke width."""
    pairs, used = [], set()
    cand = []
    for i, A in enumerate(circles):
        for j in range(i + 1, len(circles)):
            B = circles[j]
            dc = math.hypot(A["cx"] - B["cx"], A["cy"] - B["cy"]); dr = abs(A["r"] - B["r"])
            if dc < 0.05 * size and 0.008 * size < dr < 0.15 * size and max(A["r"], B["r"]) < 1.5 * size:
                cand.append((dc + 0.2 * dr, i, j))
    for _, i, j in sorted(cand):
        if i not in used and j not in used:
            pairs.append((i, j)); used |= {i, j}
    return pairs


def snap(circles, size, tol, mode, allow=None):
    out = [dict(K) for K in circles]
    if not out:
        return out, None
    pairs = stroke_pairs(circles, size)
    paired = {i for p in pairs for i in p}
    # the ladder is fitted to design radii: stroke centre-lines and single circles (very flat arcs excluded)
    design = [{"r": (circles[i]["r"] + circles[j]["r"]) / 2, "w": circles[i]["w"] + circles[j]["w"]} for i, j in pairs]
    design += [K for k, K in enumerate(circles) if k not in paired and K["r"] < 1.5 * size]
    r0 = phi_ladder(design or circles, size)
    limit = {"faithful": 0.0, "balanced": 0.16, "strict": 1e9}[mode]
    lad = lambda r: (round(math.log(r / r0, PHI)), r0 * PHI ** round(math.log(r / r0, PHI)))
    widths = [abs(circles[i]["r"] - circles[j]["r"]) for i, j in pairs]
    w_glob = float(np.median(widths)) if widths else None
    for K in out:
        K["r_fit"] = K["r"]; K["n"], target = lad(K["r"])
        K["on_ladder"] = abs(target - K["r"]) / K["r"] < 0.01
        if K["r"] >= 1.5 * size:  # near-straight: leave it alone
            continue
        if out.index(K) not in paired and abs(target - K["r"]) / K["r"] <= limit and (allow is None or out.index(K) in allow):
            K["r"] = target; K["on_ladder"] = True
    for i, j in pairs:
        A, B = out[i], out[j]
        mid = (A["r_fit"] + B["r_fit"]) / 2; w = abs(A["r_fit"] - B["r_fit"])
        n, target = lad(mid)
        if mode != "faithful" and abs(target - mid) / mid <= limit and (allow is None or (i in allow and j in allow)):
            mid = target
            # move both edges by the same amount: the stroke keeps its width and its taper (off-centre pair)
            delta = mid - (A["r_fit"] + B["r_fit"]) / 2
            for K in (A, B):
                K["r"] = K["r_fit"] + delta; K["on_ladder"] = True; K["pair_kept"] = True
        for K, other in ((A, j), (B, i)):
            K["n"] = n; K["stroke"] = round(w, 2)
            K.setdefault("rel", []).append(f"stroke pair with C{other} (centre-line r = {phi_label(n)})")
    if mode == "faithful":
        return out, r0
    # radius changed: slide the centre so the circle still runs through the drawn arc
    for i, j in pairs:
        A, B = out[i], out[j]
        if A.get("pair_kept"):  # slide the pair together so its centre-line still runs through the drawn stroke
            pa, pb = np.vstack(A["pts"]), np.vstack(B["pts"]); off = np.array([B["cx"] - A["cx"], B["cy"] - A["cy"]])
            f = lambda q: np.r_[np.hypot(pa[:, 0] - q[0], pa[:, 1] - q[1]) - A["r"], np.hypot(pb[:, 0] - q[0] - off[0], pb[:, 1] - q[1] - off[1]) - B["r"]]
            q = least_squares(f, [A["cx"], A["cy"]]).x
            A["cx"], A["cy"] = q.tolist(); B["cx"], B["cy"] = (q + off).tolist()
    for K in out:
        if abs(K["r"] - K["r_fit"]) > 1e-6 and not K.get("pair_kept"):
            p = np.vstack(K["pts"]); r = K["r"]
            res = least_squares(lambda q: np.hypot(p[:, 0] - q[0], p[:, 1] - q[1]) - r, [K["cx"], K["cy"]])
            K["cx"], K["cy"] = res.x.tolist()
    # concentric groups share one centre
    for i, A in enumerate(out):
        for B in out[i + 1:]:
            if out.index(B) not in A["adj"] and not (A["adj"] & B["adj"]):
                continue
            if math.hypot(A["cx"] - B["cx"], A["cy"] - B["cy"]) < 2.5 * tol:
                w = A["w"] + B["w"]
                cx = (A["cx"] * A["w"] + B["cx"] * B["w"]) / w; cy = (A["cy"] * A["w"] + B["cy"] * B["w"]) / w
                A["cx"] = B["cx"] = cx; A["cy"] = B["cy"] = cy
                A.setdefault("rel", []).append(f"concentric with C{out.index(B)}")
    # restore tangencies that were present before radii moved (move the lighter circle)
    for i, A in enumerate(circles):
        for j in range(i + 1, len(circles)):
            B = circles[j]
            if j not in A["adj"]:
                continue  # only arcs that actually meet in the drawing can be tangent
            d = math.hypot(A["cx"] - B["cx"], A["cy"] - B["cy"])
            for kind, val in (("outer", A["r"] + B["r"]), ("inner", abs(A["r"] - B["r"]))):
                if d > 2.5 * tol and abs(d - val) < 2.5 * tol:
                    a, b = out[i], out[j]
                    mv, fx = (a, b) if a["w"] < b["w"] else (b, a)
                    need = a["r"] + b["r"] if kind == "outer" else abs(a["r"] - b["r"])
                    v = np.array([mv["cx"] - fx["cx"], mv["cy"] - fx["cy"]]); dd = np.linalg.norm(v)
                    if dd > 1e-6 and abs(need - dd) < 0.08 * size:
                        mv["cx"], mv["cy"] = (np.array([fx["cx"], fx["cy"]]) + v / dd * need).tolist()
                        a.setdefault("rel", []).append(f"{kind} tangent to C{j}")
    return out, r0


# ---------------------------------------------------------------- 5. boolean rebuild (arcs joined at circle intersections)
def circ_circ(A, B):
    x0, y0, r0 = A; x1, y1, r1 = B
    d = math.hypot(x1 - x0, y1 - y0)
    if d < 1e-9 or d > r0 + r1 or d < abs(r0 - r1):
        return []
    a = (r0 * r0 - r1 * r1 + d * d) / (2 * d); h = math.sqrt(max(r0 * r0 - a * a, 0))
    xm, ym = x0 + a * (x1 - x0) / d, y0 + a * (y1 - y0) / d
    return [(xm + h * (y1 - y0) / d, ym - h * (x1 - x0) / d), (xm - h * (y1 - y0) / d, ym + h * (x1 - x0) / d)]


def line_circ(L, C):
    (m, d) = L; cx, cy, r = C
    f = np.array(m) - (cx, cy); b = 2 * f @ d; c = f @ f - r * r
    disc = b * b - 4 * c
    if disc < 0:
        return []
    s = math.sqrt(disc)
    return [tuple(np.array(m) + d * t) for t in ((-b - s) / 2, (-b + s) / 2)]


def line_line(L1, L2):
    (m1, d1), (m2, d2) = L1, L2
    M = np.array([d1, -d2]).T
    if abs(np.linalg.det(M)) < 1e-9:
        return []
    t = np.linalg.solve(M, np.array(m2) - np.array(m1))
    return [tuple(np.array(m1) + d1 * t[0])]


def proj(prim, p):
    kind, g = prim
    if kind == "circle":
        cx, cy, r = g; v = np.array(p) - (cx, cy); return np.array((cx, cy)) + v / (np.linalg.norm(v) + 1e-9) * r
    m, d = g; return np.array(m) + d * ((np.array(p) - m) @ d)


def joint(P, Q, near, size):
    kinds = (P[0], Q[0])
    if kinds == ("circle", "circle"):
        pts = circ_circ(P[1], Q[1])
    elif kinds == ("line", "line"):
        pts = line_line(P[1], Q[1])
    else:
        L, C = (P[1], Q[1]) if P[0] == "line" else (Q[1], P[1])
        pts = line_circ(L, C)
    near = np.array(near)
    if pts:
        best = min(pts, key=lambda t: np.hypot(*(np.array(t) - near)))
        if np.hypot(*(np.array(best) - near)) < 0.2 * size:
            return np.array(best), True
    # no true intersection: meet halfway between the two projections
    return (proj(P, near) + proj(Q, near)) / 2, False


def rebuild(contours, circles, size):
    paths = []
    for C in contours:
        prims = []
        for kind, ref, q in C["prims"]:
            if kind == "circle":
                K = circles[ref]; prims.append((("circle", (K["cx"], K["cy"], K["r"])), q, ref))
            else:
                prims.append((("line", ref), q, None))
        if C["full"] or len(prims) == 1 and prims[0][0][0] == "circle":
            cx, cy, r = prims[0][0][1]
            paths.append({"hole": C["hole"], "full_circle": (cx, cy, r), "circle_ids": [prims[0][2]], "exact": True})
            continue
        n = len(prims); J = []; exact = True
        for i in range(n):
            P, q, _ = prims[i]; Q, q2, _ = prims[(i + 1) % n]
            pt, ok = joint(P, Q, q[-1], size); exact &= ok; J.append(pt)
        segs = []
        for i in range(n):
            prim, q, ref = prims[i]
            a, b = J[i - 1], J[i]
            segs.append({"prim": prim, "from": a, "to": b, "mid": q[len(q) // 2], "circle": ref})
        paths.append({"hole": C["hole"], "segs": segs, "circle_ids": [s["circle"] for s in segs if s["circle"] is not None], "exact": exact})
    return paths


def arc_flags(cx, cy, a, b, mid):
    ang = lambda p: math.atan2(p[1] - cy, p[0] - cx)
    ta, tb, tm = ang(a), ang(b), ang(mid)
    cw = (tb - ta) % (2 * math.pi)  # increasing angle (clockwise on screen, sweep=1)
    on_cw = (tm - ta) % (2 * math.pi) < cw
    sweep = 1 if on_cw else 0
    span = cw if on_cw else 2 * math.pi - cw
    return (1 if span > math.pi else 0), sweep, span


def svg_path(paths):
    d = []
    for P in paths:
        if "full_circle" in P:
            cx, cy, r = P["full_circle"]
            d.append(f"M{cx - r:.2f},{cy:.2f}A{r:.2f},{r:.2f} 0 1 1 {cx + r:.2f},{cy:.2f}A{r:.2f},{r:.2f} 0 1 1 {cx - r:.2f},{cy:.2f}Z")
            continue
        s0 = P["segs"][0]["from"]; out = [f"M{s0[0]:.2f},{s0[1]:.2f}"]
        for s in P["segs"]:
            b = s["to"]
            if s["prim"][0] == "circle":
                cx, cy, r = s["prim"][1]
                la, sw, _ = arc_flags(cx, cy, s["from"], b, s["mid"])
                # put both ends exactly on the circle: an SVG arc whose ends are off its circle is drawn
                # around a different centre, so the file would not match the construction
                a = proj(s["prim"], s["from"]); b = proj(s["prim"], b)
                if np.hypot(*(np.array(a) - s["from"])) > 0.01:
                    out.append(f"L{a[0]:.2f},{a[1]:.2f}")
                out.append(f"A{r:.2f},{r:.2f} 0 {la} {sw} {b[0]:.2f},{b[1]:.2f}")
            else:
                out.append(f"L{b[0]:.2f},{b[1]:.2f}")
        d.append("".join(out) + "Z")
    return " ".join(d)


def sample_paths(paths, step=1.0):
    polys = []
    for P in paths:
        pts = []
        if "full_circle" in P:
            cx, cy, r = P["full_circle"]
            t = np.linspace(0, 2 * np.pi, max(64, int(2 * np.pi * r / step)))
            pts = np.c_[cx + r * np.cos(t), cy + r * np.sin(t)]
        else:
            for s in P["segs"]:
                a, b = s["from"], s["to"]
                if s["prim"][0] == "circle":
                    cx, cy, r = s["prim"][1]
                    la, sw, span = arc_flags(cx, cy, a, b, s["mid"])
                    t0 = math.atan2(a[1] - cy, a[0] - cx); sgn = 1 if sw else -1
                    t = t0 + sgn * np.linspace(0, span, max(8, int(span * r / step)))
                    pts.append(np.c_[cx + r * np.cos(t), cy + r * np.sin(t)])
                else:
                    pts.append(np.linspace(a, b, max(2, int(np.hypot(*(b - a)) / step))))
            pts = np.vstack(pts)
        polys.append(pts)
    return polys


# ---------------------------------------------------------------- 6. score
def score(mask, paths, contours, size):
    rec = np.zeros_like(mask)
    polys = sample_paths(paths)
    cv2.fillPoly(rec, [np.round(p).astype(np.int32) for p in polys], 255)  # even-odd style via XOR below
    rec = np.zeros_like(mask)
    for p in polys:
        tmp = np.zeros_like(mask); cv2.fillPoly(tmp, [np.round(p).astype(np.int32)], 255)
        rec = cv2.bitwise_xor(rec, tmp)
    a, b = mask > 0, rec > 0
    iou = float((a & b).sum() / max((a | b).sum(), 1))
    A = np.vstack([C["points"] for C in contours]); B = np.vstack(polys)
    from scipy.spatial import cKDTree
    h = max(cKDTree(B).query(A)[0].max(), cKDTree(A).query(B)[0].max())
    def comps(m):
        n, lab, st, cen = cv2.connectedComponentsWithStats(m)
        return n - 1, cen[1:]
    na, ca = comps(mask); nb, cb = comps(rec)
    shift = 0.0
    if na == nb and na:
        from scipy.spatial import cKDTree as T
        shift = float(T(cb).query(ca)[0].max() / size * 100)
    return {"iou": round(iou, 4), "hausdorff_pct": round(float(h / size * 100), 2),
            "components_sketch": int(na), "components_rebuilt": int(nb),
            "max_centroid_shift_pct": round(shift, 2)}, rec


# ---------------------------------------------------------------- output
def phi_label(n):
    return "r₀" if n == 0 else f"r₀·φ{''.join('⁻⁰¹²³⁴⁵⁶⁷⁸⁹'[0] if ch == '-' else '⁰¹²³⁴⁵⁶⁷⁸⁹'[int(ch)] for ch in str(n))}"


def write_outputs(outdir, mode, gray, mask, circles, r0, paths, sc, size, sketch_path):
    H, W = mask.shape
    d = svg_path(paths)
    used = sorted({i for P in paths for i in P["circle_ids"]})
    os.makedirs(outdir, exist_ok=True)
    logo = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">\n'
            f'<g id="Logo"><path d="{d}" fill="#1a1a1a" fill-rule="evenodd"/></g>\n</svg>\n')
    open(os.path.join(outdir, f"logo-{mode}.svg"), "w").write(logo)
    with open(sketch_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    ext = os.path.splitext(sketch_path)[1].lower().strip(".").replace("jpg", "jpeg") or "png"
    g = []
    for i in used:
        K = circles[i]
        col = "#d1495b" if K["ops"] == ["-"] else "#2e86ab" if K["ops"] == ["+"] else "#8a5cf6"
        dash = "" if K.get("on_ladder") else ' stroke-dasharray="6 4"'
        g.append(f'<g id="C{i}"><circle cx="{K["cx"]:.2f}" cy="{K["cy"]:.2f}" r="{K["r"]:.2f}" fill="none" stroke="{col}" stroke-width="1.2"{dash}/>'
                 f'<circle cx="{K["cx"]:.2f}" cy="{K["cy"]:.2f}" r="2.5" fill="{col}"/>'
                 f'<text x="{K["cx"] + 5:.1f}" y="{K["cy"] - 5:.1f}" font-family="Arial" font-size="{max(10, size / 60):.0f}" fill="{col}">C{i} {"".join(K["ops"])} {phi_label(K["n"])}{"" if K.get("on_ladder") else " (off ladder)"}</text></g>')
    cons = (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 {W} {H}" width="{W}" height="{H}">\n'
            f'<g id="00_Sketch_reference" opacity="0.35"><image width="{W}" height="{H}" xlink:href="data:image/{ext};base64,{b64}"/></g>\n'
            f'<g id="01_Logo" opacity="0.85"><path d="{d}" fill="#1a1a1a" fill-rule="evenodd"/></g>\n'
            f'<g id="02_Construction_circles">\n' + "\n".join(g) + "\n</g>\n"
            f'<g id="03_Legend" font-family="Arial" font-size="{max(11, size / 50):.0f}"><text x="16" y="{H - 52}" fill="#2e86ab">blue + : keep inside this circle (unite / intersect)</text>'
            f'<text x="16" y="{H - 34}" fill="#d1495b">red − : cut this circle away (minus front)</text>'
            f'<text x="16" y="{H - 16}" fill="#444">r₀ = {r0:.2f}px, φ = 1.618…  dashed = kept off the ladder to protect the shape</text></g>\n</svg>\n')
    open(os.path.join(outdir, f"construction-{mode}.svg"), "w").write(cons)
    # overlay png
    ov = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    ov = cv2.addWeighted(ov, 0.45, np.full_like(ov, 255), 0.55, 0)
    for p in sample_paths(paths):
        cv2.polylines(ov, [np.round(p).astype(np.int32)], True, (40, 40, 220), 2, cv2.LINE_AA)
    for i in used:
        K = circles[i]
        cv2.circle(ov, (int(K["cx"]), int(K["cy"])), int(K["r"]), (180, 130, 40), 1, cv2.LINE_AA)
    txt = f"{mode}: IoU {sc['iou']:.3f}  Hausdorff {sc['hausdorff_pct']:.1f}%  r0={r0:.1f}px"
    cv2.putText(ov, txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.imwrite(os.path.join(outdir, f"overlay-{mode}.png"), ov)
    data = {"mode": mode, "phi": PHI, "r0": r0, "score": sc,
            "circles": [{"id": f"C{i}", "cx": round(circles[i]["cx"], 2), "cy": round(circles[i]["cy"], 2),
                         "r": round(circles[i]["r"], 2), "r_fitted": round(circles[i]["r_fit"], 2),
                         "n": circles[i]["n"], "on_ladder": bool(circles[i].get("on_ladder")),
                         "role": circles[i]["ops"], "relations": circles[i].get("rel", []), "stroke_width": circles[i].get("stroke")} for i in used],
            "contours": [{"hole": P["hole"], "exact_joints": bool(P["exact"]),
                          "boundary": ([f"C{P['circle_ids'][0]} full"] if "full_circle" in P else
                                       [f"C{s['circle']}" if s["circle"] is not None else "line" for s in P["segs"]])} for P in paths]}
    json.dump(data, open(os.path.join(outdir, f"anatomy-{mode}.json"), "w"), ensure_ascii=False, indent=1)
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sketch"); ap.add_argument("outdir")
    ap.add_argument("--modes", default="faithful,balanced,strict")
    ap.add_argument("--light", "--invert", dest="light", action="store_true", help="logo is light on a dark/coloured background (--invert kept as alias)")
    ap.add_argument("--threshold", type=int, default=None, help="optional manual threshold 0-255 (default: auto Lab+luminance)")
    ap.add_argument("--tol", type=float, default=0.012, help="fit tolerance as a fraction of logo size")
    ap.add_argument("--guard", type=float, default=0.03, help="balanced: max IoU loss vs faithful before snaps are added one by one (0 = off)")
    a = ap.parse_args()
    gray, mask = load_mask(a.sketch, light=a.light, threshold=a.threshold)
    os.makedirs(a.outdir, exist_ok=True)
    cv2.imwrite(os.path.join(a.outdir, "mask.png"), mask)
    contours, circles, size, tol = build_model(mask, a.tol)
    summary = {}; base = None
    for mode in a.modes.split(","):
        snapped, r0 = snap(circles, size, tol, mode)
        paths = rebuild(contours, snapped, size)
        sc, _ = score(mask, paths, contours, size)
        if mode == "balanced" and a.guard and base and sc["iou"] < base["iou"] - a.guard:
            # fidelity guard: snap circles one at a time (heaviest first), keep a snap only if the shape survives
            allow = set()
            for k in sorted(range(len(circles)), key=lambda k: -circles[k]["w"]):
                s2, _ = snap(circles, size, tol, mode, allow | {k})
                p2 = rebuild(contours, s2, size); c2, _ = score(mask, p2, contours, size)
                if c2["iou"] >= base["iou"] - a.guard and c2["components_rebuilt"] == base["components_rebuilt"]:
                    allow.add(k)
            snapped, r0 = snap(circles, size, tol, mode, allow)
            paths = rebuild(contours, snapped, size)
            sc, _ = score(mask, paths, contours, size)
            sc["guard_reverted"] = [f"C{k}" for k in range(len(circles)) if k not in allow]
        if mode == "faithful":
            base = sc
        write_outputs(a.outdir, mode, gray, mask, snapped, r0, paths, sc, size, a.sketch)
        on = sum(1 for K in snapped if K.get("on_ladder"))
        summary[mode] = {**sc, "circles": len(snapped), "on_phi_ladder": on, "r0_px": round(r0, 2)}
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
