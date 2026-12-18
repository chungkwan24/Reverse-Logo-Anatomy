"""Orange M rebuilt on a 32px module u (measured), every size a whole number of u."""
import json, math, sys
import numpy as np, cv2
from shapely.geometry import Polygon, box, Point
from shapely.ops import unary_union
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); import svgarc

u = 32.0
X0, Y0 = 292.0, 326.0          # top-left of the logo (measured: 292, 322-326)
W, G = 4*u, 3*u                # stem/bar width, gap
P = W + G                      # stem pitch = 7u
RI, RO = 5*u, 9*u              # bend inner/outer radius (concentric)
RF = 2*u                       # stem-top fillet radius
RFL = 5*u                      # stem-top flare radius (= bend inner radius)
H = 25*u                       # overall height = overall width = 25u (square)
yb = Y0 + H                    # bottom
ys = Y0 + W + G                # stem top = 7u below top
yc = ys + RF                   # one horizontal line holds every circle centre
stems_x = [X0 + k*P for k in range(4)]
cx_bend = stems_x[2] + W - RF  # bend centre = 3rd stem's fillet centre
assert abs(yc - (Y0 + RO)) < 1e-6  # bar top = yc - RO  (9u = 7u + 2u): consistent

circles = {}
def C(name, x, y, r, role):
    circles[name] = (x, y, r, role); return Point(x, y).buffer(r, resolution=512)

shapes = []
# bar + bend + right stem: (bar box ∪ bend quarter-ring) ∪ right stem
bar = box(X0, Y0, cx_bend, Y0 + W)
ring = C("bend_out", cx_bend, yc, RO, "+").difference(C("bend_in", cx_bend, yc, RI, "-"))
quad = box(cx_bend, Y0, cx_bend + RO, yc)            # keep the top-right quarter only
right = box(stems_x[3], yc, stems_x[3] + W, yb)
shapes.append(unary_union([bar, ring.intersection(quad), right]))
# three stems: box with a rounded top-right corner; stems 2 and 3 get a flare on the top-left
for k in range(3):
    x = stems_x[k]
    body = box(x, yc, x + W, yb).union(box(x, ys, x + W - RF, yc)).union(C(f"fillet{k+1}", x + W - RF, yc, RF, "+"))
    if k > 0:
        fc = (x - RFL, yc)   # flare circle tangent to the stem's left edge at the centre line
        flare = box(x - RFL + RFL - (RFL - math.sqrt(RFL**2 - RF**2)), ys, x, yc).difference(C(f"flare{k+1}", *fc, RFL, "-"))
        body = body.union(flare)
    shapes.append(body)
logo = unary_union(shapes)

spec = {"module_u_px": u, "stem_width": "4u", "gap": "3u", "pitch": "7u", "bend_radii": "5u / 9u (concentric)",
        "fillet": "2u", "flare": "5u", "overall": "25u x 25u", "centre_line_y": yc,
        "circles": {k: [round(v[0], 1), round(v[1], 1), round(v[2], 1), v[3]] for k, v in circles.items()}}
d = svgarc.geom_to_d(logo, {k: v[:3] for k, v in circles.items()})
logo_svg_path = sys.argv[1] + "/orange-logo.svg"
with open(logo_svg_path, "w", encoding="utf-8") as f:
    f.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1456 1456" width="1456" height="1456"><g id="Logo"><path d="{d}" fill="#FF6422" fill-rule="evenodd"/></g></svg>\n')
m = cv2.imread(sys.argv[2], 0) > 0  # argv[2]: mask of the original, logo white on black


def _svg_to_png_bytes(svg_path, width, height=None):
    try:
        import resvg_py
        return resvg_py.svg_to_bytes(svg_path=svg_path, width=width, height=height, background="#ffffff")
    except ImportError:
        import cairosvg
        kw = {"output_width": width, "background_color": "white"}
        if height is not None:
            kw["output_height"] = height
        return cairosvg.svg2png(url=svg_path, **kw)


r = cv2.imdecode(np.frombuffer(_svg_to_png_bytes(logo_svg_path, 1456, 1456), np.uint8), 1)
r = (r[:, :, 0] < 200)
print("IoU vs original", round((r & m).sum() / (r | m).sum(), 4))

# ---------------- construction: extension lines, width / spacing labels, circles
meas = {"stem widths (px)": [128, 127, 128, 129], "gaps (px)": [95, 95, 95], "bar": 130, "bar-to-stem gap": 97,
        "bend r (px)": [159.4, 284.8], "fillet r (px)": [62.9, 63.7, 61.8], "flare r (px)": [307.9, 278.5]}
with open(sys.argv[1] + "/orange-spec.json", "w", encoding="utf-8") as f:
    json.dump({"measured": meas, "regularised": spec}, f, indent=1, ensure_ascii=False)
L = []
ext = lambda x1, y1, x2, y2: L.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#2e86ab" stroke-width="1.5" stroke-dasharray="8 6"/>')
for x in stems_x:                      # vertical edges extended over the whole height
    for xe in (x, x + W):
        ext(xe, Y0 - 120, xe, yb + 120)
for ye in (Y0, Y0 + W, ys, yb):        # horizontal edges extended over the whole width
    ext(X0 - 120, ye, X0 + H + 120, ye)
L.append(f'<line x1="{X0-120}" y1="{yc}" x2="{X0+H+120}" y2="{yc}" stroke="#d1495b" stroke-width="2" stroke-dasharray="3 5"/>')
def dim(x1, x2, y, txt, col="#222"):
    L.append(f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" stroke="{col}" stroke-width="2"/><line x1="{x1}" y1="{y-10}" x2="{x1}" y2="{y+10}" stroke="{col}" stroke-width="2"/><line x1="{x2}" y1="{y-10}" x2="{x2}" y2="{y+10}" stroke="{col}" stroke-width="2"/>'
             f'<text x="{(x1+x2)/2}" y="{y-14}" text-anchor="middle" font-family="Arial" font-size="30" fill="{col}">{txt}</text>')
def vdim(y1, y2, x, txt, col="#222"):
    L.append(f'<line x1="{x}" y1="{y1}" x2="{x}" y2="{y2}" stroke="{col}" stroke-width="2"/><line x1="{x-10}" y1="{y1}" x2="{x+10}" y2="{y1}" stroke="{col}" stroke-width="2"/><line x1="{x-10}" y1="{y2}" x2="{x+10}" y2="{y2}" stroke="{col}" stroke-width="2"/>'
             f'<text x="{x-14}" y="{(y1+y2)/2+10}" text-anchor="end" font-family="Arial" font-size="30" fill="{col}">{txt}</text>')
yd = yb + 70
for k, x in enumerate(stems_x):
    dim(x, x + W, yd, "4u")
    if k < 3: dim(x + W, x + P, yd, "3u", "#d1495b")
dim(X0, X0 + H, yb + 140, "25u")
vdim(Y0, Y0 + W, X0 - 40, "4u"); vdim(Y0 + W, ys, X0 - 40, "3u", "#d1495b"); vdim(ys, yb, X0 - 40, "18u"); vdim(Y0, yb, X0 - 150, "25u")
for k, (x, y, r, role) in circles.items():
    col = "#2e86ab" if role == "+" else "#d1495b"
    L.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="none" stroke="{col}" stroke-width="2"/><circle cx="{x}" cy="{y}" r="5" fill="{col}"/>')
L.append(f'<text x="{cx_bend+12}" y="{yc+40}" font-family="Arial" font-size="26" fill="#d1495b">r 5u / 9u</text>')
L.append(f'<text x="{X0+H+130}" y="{yc+10}" font-family="Arial" font-size="24" fill="#d1495b">centre line</text>')
L.append(f'<text x="{X0-120}" y="{Y0-150}" font-family="Arial" font-size="30" fill="#222">u = {u:.0f}px · width 4u · gap 3u · pitch 7u · fillet 2u · flare 5u · bend 5u/9u · 25u square</text>')
cons = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1456 1456" width="1456" height="1456"><rect width="1456" height="1456" fill="white"/>'
        f'<g id="01_Logo" opacity="0.35"><path d="{d}" fill="#FF6422" fill-rule="evenodd"/></g><g id="02_Construction">' + "".join(L) + '</g></svg>\n')
cons_svg_path = sys.argv[1] + "/orange-construction.svg"
with open(cons_svg_path, "w", encoding="utf-8") as f:
    f.write(cons)
with open(sys.argv[1] + "/orange-construction.png", "wb") as f:
    f.write(_svg_to_png_bytes(cons_svg_path, 1000))
