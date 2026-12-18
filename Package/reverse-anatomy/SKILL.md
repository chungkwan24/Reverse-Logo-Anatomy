---
name: reverse-anatomy
description: Rebuild a logo (hand-drawn sketch, photo of a drawing, or an existing mark) as a clean construction of circles, straight lines and boolean operations (unite, intersect, minus front), with a construction diagram and regular widths, spacings and ratios such as the golden ratio, while keeping the drawer's intent. Use this whenever someone wants logo anatomy, a logo construction or grid, to "geometrize", "clean up" or "redraw with circles" a logo or sketch, golden-ratio logo rebuilding, or asks how a mark could be built in Illustrator from circles, including in Chinese (logo 解剖, 构造图, 黄金比例重构, 用圆和布尔运算重画, 手绘 logo 矢量化).
---

# Reverse logo anatomy

Turn a logo into a construction a designer can follow: every curve comes from a circle, every straight edge from a line, and the shapes come from boolean operations. Deliver a clean vector logo plus a construction diagram.

What matters, in this order:
1. **Intent.** Same elements, same feel, recognisable at a glance. Position can move a little if it makes the construction clearer; the user accepts that trade.
2. **Clean joints.** No jagged notches, slivers or broken joints. A rebuilt logo with a jagged joint is a failed result even at high IoU, because it can't be used as a logo.
3. **A readable construction.** Few circles, reused sizes, a pattern a person can see. A diagram with 30 circles is not anatomy.

Derive everything from the image. Do not look up a known logo's existing anatomy or construction online: the point is to reconstruct it from what is drawn, and borrowed answers hide whether the method works.

Talk to the user in their language (the original user writes Chinese).

## Setup

`pip install -r requirements.txt` (opencv-python-headless, numpy, scipy, shapely, scikit-image, resvg-py for cross-platform PNG previews without Cairo; cairosvg supported as fallback). Run scripts with `python -I`.

## Method: Claude writes the boolean formula, the program tunes the numbers

Automatic circle fitting gives many unrelated circles and loses the idea of the shape. Reading the shape as a person would ("a disc hollowed by a ring, a crescent on top") and letting the computer only adjust sizes keeps the intent and gives a short construction. That is why the formula is written by you, per logo.

1. **Read the image and name the elements**, for example "big disc, crescent top left, head, three slits". Find the outer frame (circle, square, box) and check for mirror symmetry first: a symmetric logo halves the work and the construction should show the axis.
2. **Measure.** For starting values: `python -I scripts/anatomy.py IMG OUTDIR [--light] --tol 0.006` fits circles and lines to every edge and prints centre, radius and edge (add `--light` for a light logo on a dark/coloured background; `--invert` is kept as an alias). For widths and gaps, print pixel runs along a few rows and columns.
3. **Write the spec file** (copy one from `scripts/boolfit/examples/`):
   - `PRIMS`: named circles `("c", cx, cy, r)` and half-planes `("h", px, py, angle_deg)` (keeps the left side of the direction, screen coordinates, y down). Comment which edge each one makes.
   - `program(S, U, I, D)`: the formula, e.g. `D(U(D(S("D"), S("Ring")), head), S("Eye"))`. Common pieces: crescent or slit = `A − B` (tips where the circles cross); lens = `A ∩ B`; teardrop = `(A_L ∩ A_R) ∩ bottom circle`.
   - `AXIS`: x of a vertical mirror axis or `None`. Write the left half with names ending `_L`; `_R` twins are made automatically.
   - `ROT_SYMMETRY`: optional `(cx, cy, N)` for N-fold rotational symmetry (`N >= 2`). Write one sector with names ending `_0`; copies `_1`..`_{N-1}` rotated by `k·360°/N` around `(cx, cy)` are generated automatically (singletons like a concentric `Frame` stay shared).
   - `FIX`: names not to tune. Optional `derive(P)` for relations (centre on the axis, tangent from inside).
   - `FILLETS`: optional set/list of fillet circle names (e.g. `{"TopDip", "BotDip"}`) or dict mapping fillet name to tangency parent pairs (e.g. `{"TopDip": ("Shoulder_L", "Shoulder_R")}`). Automatically triggers two-stage fitting so fillets never distort main body circles or lock in hard-SDF zero-gradient dead zones.
4. **Tune and export**: `python -I scripts/boolfit/run.py SPEC.py IMAGE OUTDIR [--light] [--align [similarity|rigid|auto]] [--fillets Name1,Name2] [--two-stage | --no-two-stage]` (`--light` for a light logo on a dark or coloured background; `--align` warps tilted/scaled smartphone photos into the spec's canonical upright frame without touching clean images). It extracts a colour- and illumination-robust foreground mask (failing loudly if empty), tunes every number by soft-SDF + L-BFGS within ±12 px and ±15 % radius (with Stage-1 main-body protection and Stage-2 analytic/residual re-seeding + smooth SDF `smin/smax` local-ROI recovery when fillets are active), does exact booleans, and writes `logo.svg` (true SVG arcs and lines), layered `construction.svg` + `construction.png` (showing mirror axes or N-fold radial symmetry rays), structured `spec.json` (measured vs regularised values, radii groups, straight-edge widths/gaps, module `u`, `alignment`, and per-fillet local `fillet_qa`), `params.json`, and 4-panel `compare.png` (Original RGB | Extracted Mask | Rebuilt Logo | Overlay: red = missing, blue = extra).
5. **Fix the formula, not the numbers.** If a region is wrong in the overlay, the formula is wrong there: add, remove or swap a circle and run again. Tuning cannot rescue a wrong formula.
6. **Check by eye** against the source before calling it good. IoU ≥ 0.9 is typical but only a guide: an earlier Apple rebuild scored 0.975 and the user rejected it because the soft blends had turned into sharp corners.

## Straight lines: widths, spacings and patterns

Regular widths and spacings are what make a construction feel designed, so treat straight parts explicitly:

- Extend every straight edge across the whole logo (dashed) and label every width and every spacing.
- Look for a pattern: equal, increasing, decreasing, multiples of one module, powers (xⁿ), golden ratio, simple ratios (1:2:1, 4:3). Also check where extended lines meet (on the axis, on a circle centre).
- If the user stated a pattern, follow it.
- If they did not and you found one, snap to it and say what it is.
- If you found none, ask the user once, with these choices: **has / wants a pattern**, **no, it is deliberately random**, **don't know**, or **something else (type it)**. If they don't know, deliver two versions: one as drawn and one regularised.
- Express the result in one module where possible (example: u = 32 px, width 4u, gap 3u, radii 2u / 5u / 9u).

## Deliverables

- `logo.svg`: true arcs and lines, one path.
- `construction.svg` and `construction.png`: semantic layers (`Background`, `Logo`, `Axes`, `ExtensionLines`, `CirclesKeep`, `CirclesCut`, `Dimensions`, `Formula`) with blue = kept/united circles, red = cut circles, dashed extension lines, parallel dimension callouts, radius legend, and the boolean formula footer.
- `compare.png` (4-panel: Original RGB | Extracted Mask | Rebuilt Logo | Overlay) and `spec.json` with measured (`initial`/`tuned`) vs `regularised` values, radii groups, straight-edge widths/gaps, and inferred module `u` (plus backwards-compatible `params.json`).
- A short explanation in words: which circle makes which edge, what is united, intersected or cut, and the pattern found.
- Steps to rebuild it by hand in Illustrator: draw the blue circles of one element and Pathfinder → Unite or Intersect; place the red circles on top and Pathfinder → Minus Front; for straight cuts draw the line, extend it, and divide.

`scripts/boolfit/run.py` automatically generates `construction.svg`, `construction.png`, `spec.json`, and 4-panel `compare.png` via `scripts/boolfit/construction.py`; `scripts/boolfit/examples/metro_orange_grid.py` shows a hand-quantised module-grid build.

## Bundled files

- `scripts/preprocess.py` — unified colour-aware, illumination-robust mask extraction and empty-mask validation shared across `boolfit/run.py`, `anatomy.py`, and `centerline.py` (all support `--light`).
- `scripts/boolfit/` — the main method: `boolfit.py` (fit, exact booleans), `svgarc.py` (true-arc SVG paths), `construction.py` (layered construction diagram, PNG export, `spec.json`, 4-panel `compare.png`), `run.py` (one command), `examples/` (threefold.py, blue M symmetric spec, phoenix spec, orange M module grid).
- `scripts/anatomy.py` — automatic outline circle fit with φ-ladder snapping (faithful / balanced / strict). Good for measuring; weak as final anatomy on complex logos.
- `scripts/centerline.py` — brush-stroke drawings: one circle per stroke centre line.
- `scripts/sizesystem.py` — fewest reused radii for a set of arcs.
- `scripts/experimental/` — `freecurve.py` (smooth Bézier rebuild for spiral or free curves; faithful, no anatomy), the original standalone phoenix fit and its exporter.
- `samples/` — synthetic input (`threefold.png`).
- `references/lessons.md` — what failed in earlier tests and why. Read it before working on a logo with soft blends, brush strokes, or many small parts.

## Known limits

- Fillets still need to be declared in `PRIMS` and listed in `FILLETS` (or `--fillets`) so the two-stage smooth tangent solver protects the main body and recovers concave/convex blends with local `fillet_qa`; undeclared sharp corners stay crisp.
- One fill colour; lettering is not rebuilt; no ellipses.
