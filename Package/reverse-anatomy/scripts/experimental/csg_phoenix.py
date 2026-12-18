"""Scheme 2: intent-first circle construction. A hand-written boolean program of circles, tuned to the drawing."""
import sys, json, math, os
import numpy as np, cv2
from scipy.optimize import minimize

# name: (cx, cy, r)  initial guesses read off the drawing (padded 342x348 image)
INIT = {
 "D":   (168.6,171.2,153.2),   # the frame: one big disc
 "Ring":(163,138,123),   # cut: hollows the disc -> outer ring + right outer wing, tips at the top
 "Inner":(165,152,118),  # body + inner wings (its lune with Ring gives both side slits)
 "Neck":(180,123,84),    # cut: inner edge of the right inner feather
 "Wing":(140,95,82),     # cut: inner edge of the left wing
 "MoonO":(142,99,75),    # moon crescent outer
 "MoonI":(160,93,74),    # moon crescent inner (cut)
 "Head":(170,140,74),    # head + neck mass
 "Front":(67,132,160),   # neck front edge
 "Back":(70,289,250),  # head back line as a big circle
 "Crown":(167,76,19),
 "BeakFill":(226,104,16), # beak tip
 "Beak":(248,124,22),    # cut under the beak
 "Swirl":(121,127,43),   # cut: hole inside the curl
 "Eye":(168,73,6),
 "TailO":(151,163,141),  # bottom slit: TailI - TailO
 "TailI":(140,182,131),
}
NAMES = list(INIT)

def program(S, U, I, D):
    """S(name) -> shape; U union, I intersect, D difference."""
    body = D(U(D(S("D"), S("Ring")), D(S("Inner"), S("Neck"))), S("Wing"))
    head = D(D(D(U(U(I(I(S("Head"), S("Front")), S("Back")), S("Crown")), I(S("BeakFill"), S("Back"))), S("Beak")), S("Swirl")), S("Eye"))
    moon = D(S("MoonO"), S("MoonI"))
    return U(D(U(body, head), D(S("TailI"), S("TailO"))), moon)

# soft SDF render
def render(params, X, Y, tau):
    def S(n):
        cx, cy, r = params[n]; return np.hypot(X-cx, Y-cy) - r
    U = np.minimum; I = np.maximum; D = lambda a, b: np.maximum(a, -b)
    return program(S, U, I, D)

def main(maskpath, out, fixed_r=None):
    m = (cv2.imread(maskpath, 0) > 0).astype(float)
    H, W = m.shape; s = 2
    ms = cv2.resize(m, (W//s, H//s), interpolation=cv2.INTER_AREA)
    Y, X = np.mgrid[:H//s, :W//s] * s + s/2 - 0.5
    FROZEN = {"D"}
    keys = [k for k in NAMES if k not in FROZEN]
    Dfix = INIT["D"]
    # weight: white inside the disc (slits, gaps) counts more, so thin cuts are not given up
    yy, xx = np.mgrid[:H//s, :W//s] * s
    inD = np.hypot(xx - Dfix[0], yy - Dfix[1]) < Dfix[2]
    wgt = 1 + 3 * (inD & (ms < 0.5))
    def unpack(v):
        d = {k: tuple(v[3*i:3*i+3]) for i, k in enumerate(keys)}; d.update({k: INIT[k] for k in FROZEN}); return d
    v0 = np.array([x for k in keys for x in INIT[k]], float)
    def loss(v, tau):
        sd = render(unpack(v), X, Y, tau)
        occ = 1/(1+np.exp(np.clip(sd/tau, -50, 50)))
        return float((wgt*(occ-ms)**2).mean())
    TIGHT = {"Ring", "Inner"}
    bnds = [b for k in keys for b in (((INIT[k][0]-5, INIT[k][0]+5), (INIT[k][1]-5, INIT[k][1]+5), (INIT[k][2]*0.96, INIT[k][2]*1.04)) if k in TIGHT else ((INIT[k][0]-12, INIT[k][0]+12), (INIT[k][1]-12, INIT[k][1]+12), (INIT[k][2]*0.85, INIT[k][2]*1.15)))]
    v = v0.copy()
    for tau in (4, 2, 1):
        res = minimize(loss, v, args=(tau,), method="L-BFGS-B", bounds=bnds, options={"maxiter": 300})
        v = res.x
        print("tau", tau, res.fun, file=sys.stderr)
    P = unpack(v)
    json.dump({k: [round(x, 2) for x in P[k]] for k in NAMES}, open(out, "w"), indent=1)
    sd = render(P, *np.meshgrid(np.arange(W), np.arange(H)), 1)
    r = sd < 0; mm = m > 0
    print("IoU", (r & mm).sum() / (r | mm).sum())

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
