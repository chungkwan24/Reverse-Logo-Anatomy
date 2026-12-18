"""Shapely geometry built from circle buffers + boxes -> SVG path with true arcs (A) and straight lines (L)."""
import math
import numpy as np
from shapely.geometry import MultiPolygon

def ring_to_path(coords, circles, tol=0.05):
    pts = np.array(coords)[:-1]; n = len(pts); names = list(circles)
    on = [{k for k in names if abs(math.hypot(x - circles[k][0], y - circles[k][1]) - circles[k][2]) < tol} for x, y in pts]
    # a run of >= 3 vertices on one circle is an arc; everything else is a line
    s = next((i for i in range(n) if len(on[i]) != 1), 0)
    idx = [(s + i) % n for i in range(n)] + [s]
    out = [f"M{pts[s][0]:.3f},{pts[s][1]:.3f}"]; i = 0
    while i < n:
        best = None
        for c in on[idx[i]] & on[idx[i + 1]]:
            j = i + 1
            while j < n and c in on[idx[j + 1]]:
                j += 1
            if j - i >= 2 and (best is None or j > best[1]):
                best = (c, j)
        if best is None:
            b = pts[idx[i + 1]]; out.append(f"L{b[0]:.3f},{b[1]:.3f}"); i += 1; continue
        c, j = best; cx, cy, r = circles[c]
        ang = np.unwrap([math.atan2(pts[idx[k]][1] - cy, pts[idx[k]][0] - cx) for k in range(i, j + 1)])
        span = ang[-1] - ang[0]; sw = 1 if span > 0 else 0
        if abs(span) > 1.9 * math.pi:
            mpt = pts[idx[(i + j) // 2]]; out.append(f"A{r:.3f},{r:.3f} 0 0 {sw} {mpt[0]:.3f},{mpt[1]:.3f}")
        b = pts[idx[j]]
        out.append(f"A{r:.3f},{r:.3f} 0 {1 if abs(span) > math.pi else 0} {sw} {b[0]:.3f},{b[1]:.3f}")
        i = j
    return "".join(out) + "Z"

def geom_to_d(g, circles):
    polys = list(g.geoms) if isinstance(g, MultiPolygon) else [g]
    return " ".join(ring_to_path(list(r.coords), circles) for p in polys for r in [p.exterior] + list(p.interiors))
