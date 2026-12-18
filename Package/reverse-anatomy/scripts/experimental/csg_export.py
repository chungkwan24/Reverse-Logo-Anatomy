import sys, json, math, os
import numpy as np, cv2
from shapely.geometry import Point, Polygon, MultiPolygon
from shapely.ops import unary_union
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import csg_phoenix as csg, anatomy as A

def circle_poly(c, n=2048):
    cx, cy, r = c; t = np.linspace(0, 2*np.pi, n, endpoint=False)
    return Polygon(np.c_[cx + r*np.cos(t), cy + r*np.sin(t)])

def build(P, min_part=0.005):
    polys = {k: circle_poly(v) for k, v in P.items()}
    S = lambda n: polys[n]
    U = lambda a, b: a.union(b); I = lambda a, b: a.intersection(b); D = lambda a, b: a.difference(b)
    g = csg.program(S, U, I, D)
    parts = list(g.geoms) if isinstance(g, MultiPolygon) else [g]
    tot = sum(p.area for p in parts)
    keep = [p for p in parts if p.area > min_part * tot]
    return MultiPolygon(keep) if len(keep) > 1 else keep[0], len(parts) - len(keep)

def ring_to_path(coords, P):
    pts = np.array(coords)[:-1]; names = list(P); n = len(pts)
    on = [{k for k in names if abs(math.hypot(x - P[k][0], y - P[k][1]) - P[k][2]) < 0.02} for x, y in pts]
    starts = [i for i in range(n) if len(on[i]) >= 2]
    s = starts[0] if starts else 0
    idx = [(s + i) % n for i in range(n)] + [s]
    out = [f"M{pts[s][0]:.3f},{pts[s][1]:.3f}"]; used = set(); i = 0
    while i < n:
        common = on[idx[i]] & on[idx[i + 1]]
        if not common:
            b = pts[idx[i + 1]]; out.append(f"L{b[0]:.3f},{b[1]:.3f}"); i += 1; continue
        # pick the circle that carries the longest run
        best = None
        for c in common:
            j = i + 1
            while j < n and c in on[idx[j + 1]]:
                j += 1
            if best is None or j > best[1]:
                best = (c, j)
        c, j = best; cx, cy, r = P[c]; used.add(c)
        ang = np.unwrap([math.atan2(pts[idx[k]][1] - cy, pts[idx[k]][0] - cx) for k in range(i, j + 1)])
        span = ang[-1] - ang[0]
        la = 1 if abs(span) > math.pi else 0; sw = 1 if span > 0 else 0
        b = pts[idx[j]]
        if abs(span) > 1.9 * math.pi:  # full circle: split in two
            m = pts[idx[(i + j) // 2]]
            out.append(f"A{r:.3f},{r:.3f} 0 0 {sw} {m[0]:.3f},{m[1]:.3f}")
        out.append(f"A{r:.3f},{r:.3f} 0 {la} {sw} {b[0]:.3f},{b[1]:.3f}")
        i = j
    return "".join(out) + "Z", used

def to_svg_d(geom, P):
    ds, used = [], set()
    for poly in geom.geoms if isinstance(geom, MultiPolygon) else [geom]:
        for ring in [poly.exterior] + list(poly.interiors):
            d, u = ring_to_path(list(ring.coords), P); ds.append(d); used |= u
    return " ".join(ds), used

if __name__ == "__main__":
    P = {k: tuple(v) for k, v in json.load(open(sys.argv[1])).items()}
    g, dropped = build(P)
    d, used = to_svg_d(g, P)
    print("dropped slivers", dropped, "circles on outline", len(used), sorted(used))
    open(sys.argv[2], "w").write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 342 348" width="342" height="348"><g id="Logo"><path d="{d}" fill="#1a1a1a" fill-rule="evenodd"/></g></svg>\n')
