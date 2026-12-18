"""Scheme 1: free-curve rebuild. Corners kept, every piece between corners fitted with few cubic Beziers (G1 inside a piece)."""
import sys, os, json, math
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import anatomy as A

def bez(P, t):
    t = t[:, None]; mt = 1 - t
    return mt**3*P[0] + 3*mt**2*t*P[1] + 3*mt*t**2*P[2] + t**3*P[3]

def chord_t(p):
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; return d / d[-1]

def fit_one(p, t, t1, t2):
    # least squares for the two inner control-point distances along fixed tangents
    p0, p3 = p[0], p[-1]
    b = lambda t: (3*(1-t)**2*t, 3*(1-t)*t**2)
    A1 = np.outer(3*(1-t)**2*t, t1); A2 = np.outer(3*(1-t)*t**2, t2)
    C = np.array([[np.sum(A1*A1), np.sum(A1*A2)], [np.sum(A1*A2), np.sum(A2*A2)]])
    base = np.outer((1-t)**3 + 3*(1-t)**2*t, p0) + np.outer(3*(1-t)*t**2 + t**3, p3)
    X = np.array([np.sum(A1*(p-base)), np.sum(A2*(p-base))])
    seg = np.hypot(*(p3-p0))
    try:
        a1, a2 = np.linalg.solve(C, X)
    except np.linalg.LinAlgError:
        a1 = a2 = seg/3
    if a1 < 1e-3*seg or a2 < 1e-3*seg or a1 > 2*seg or a2 > 2*seg:
        a1 = a2 = seg/3
    return np.array([p0, p0 + a1*t1, p3 + a2*t2, p3])

def reparam(P, p, t):
    for _ in range(3):
        q = bez(P, t)
        d1 = 3*((1-t)[:,None]**2*(P[1]-P[0]) + 2*((1-t)*t)[:,None]*(P[2]-P[1]) + (t**2)[:,None]*(P[3]-P[2]))
        d2 = 6*((1-t)[:,None]*(P[2]-2*P[1]+P[0]) + t[:,None]*(P[3]-2*P[2]+P[1]))
        num = ((q-p)*d1).sum(1); den = (d1*d1).sum(1) + ((q-p)*d2).sum(1)
        t = np.clip(t - num/np.where(abs(den) < 1e-9, 1e-9, den), 0, 1)
    return t

def tangent(p, i, k=4, fwd=True):
    if fwd: v = p[min(i+k, len(p)-1)] - p[i]
    else: v = p[max(i-k, 0)] - p[i]
    return v / (np.linalg.norm(v) + 1e-9)

def fit(p, tol, t1=None, t2=None, depth=0):
    t1 = tangent(p, 0, fwd=True) if t1 is None else t1
    t2 = tangent(p, len(p)-1, fwd=False) if t2 is None else t2
    if len(p) <= 4:
        return [fit_one(p, chord_t(p), t1, t2)]
    t = chord_t(p); P = fit_one(p, t, t1, t2)
    for _ in range(4):
        t = reparam(P, p, t); P = fit_one(p, t, t1, t2)
    err = np.hypot(*(bez(P, t) - p).T)
    if err.max() < tol or depth > 12:
        return [P]
    i = int(np.clip(np.argmax(err), 2, len(p)-3))
    tc = p[i+1] - p[i-1]; tc /= np.linalg.norm(tc) + 1e-9
    return fit(p[:i+1], tol, t1, -tc, depth+1) + fit(p[i:], tol, tc, t2, depth+1)

def curvature_profile(p):
    d1 = np.gradient(p, axis=0); d2 = np.gradient(d1, axis=0)
    return (d1[:,0]*d2[:,1]-d1[:,1]*d2[:,0]) / (np.hypot(*d1.T)**3 + 1e-9)

def main(src, out, thr=215, tol_rel=0.004):
    os.makedirs(out, exist_ok=True)
    g, mask = A.load_mask(src, False, thr)
    cnts, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    ys, xs = np.nonzero(mask); size = max(np.ptp(xs), np.ptp(ys)); tol = tol_rel*size
    paths = []; info = []; nseg = 0; anchors = []
    for c in cnts:
        c = c[:, 0, :].astype(float)
        if cv2.contourArea(c.astype(np.float32)) < (0.01*size)**2: continue
        p = A.smooth(A.resample(c, size/500), float(os.environ.get("SM","2.0")))
        n = len(p); cs = A.corners(p, max(4, n//60), thresh_deg=45)
        if not cs: cs = [0]
        segs = []
        for a, b in zip(cs, cs[1:] + [cs[0] + n]):
            q = p[np.arange(a, b+1) % n]
            if len(q) < 3: continue
            bz = fit(q, tol); segs += bz
            k = curvature_profile(A.smooth(q, 3) if len(q) > 20 else q)
            r = 1/np.maximum(np.abs(k[len(k)//10: -len(k)//10 or None]), 1e-6) if len(q) > 20 else np.array([0])
            info.append({"len_px": round(float(np.hypot(*np.diff(q, axis=0).T).sum()), 1), "beziers": len(bz)})
        d = f"M{segs[0][0][0]:.2f},{segs[0][0][1]:.2f}" + "".join(f"C{P[1][0]:.2f},{P[1][1]:.2f} {P[2][0]:.2f},{P[2][1]:.2f} {P[3][0]:.2f},{P[3][1]:.2f}" for P in segs) + "Z"
        paths.append(d); nseg += len(segs); anchors += [P[0] for P in segs]
    H, W = mask.shape; dd = " ".join(paths)
    open(f"{out}/logo.svg", "w").write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}"><g id="Logo"><path d="{dd}" fill="#1a1a1a" fill-rule="evenodd"/></g></svg>\n')
    # construction: path + anchors + handles
    hs = []
    for d in paths: pass
    import cairosvg
    png = cairosvg.svg2png(url=f"{out}/logo.svg", output_width=W, output_height=H, background_color="white")
    m = cv2.imdecode(np.frombuffer(png, np.uint8), 0) < 128
    iou = float((m & (mask > 0)).sum() / ((m | (mask > 0)).sum()))
    res = {"beziers": nseg, "anchors": len(anchors), "svg_iou": round(iou, 4), "corners_kept": sum(1 for _ in anchors)}
    print(json.dumps(res)); return res

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], tol_rel=float(sys.argv[3]) if len(sys.argv) > 3 else 0.004)
