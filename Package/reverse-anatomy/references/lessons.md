# Lessons from earlier tests

Read before a logo with soft blends, brush strokes, or many small parts.

## What failed and why

- **Hard-coded Illustrator scripts per logo (an earlier attempt by another tool).** It rebuilt only easy primitives, deleted or moved parts it could not build, forced the golden ratio onto one invisible pair of sizes, and traced guides from the finished paths instead of using real generator circles. No fidelity check. Lesson: guides must be the real generators, nothing may be dropped silently, and always compare with the source.
- **Automatic outline fitting (`anatomy.py`).** Fine on simple marks, but on the phoenix it produced 18–24 circles, an unreadable diagram, and "strict" φ snapping collapsed the shape (IoU 0.33). Lesson: the number of circles is a quality measure; φ is not always the right series.
- **Apple, IoU 0.975, rejected by the user.** Small blend circles (top dip, two feet) were lost, so soft transitions became sharp corners. A designer's own construction had ~12 circles in 3 sizes (about 1:2:4), mirrored pairs and one reused middle size. Lesson: find the symmetry axis and frame first; prefer the fewest reused sizes over strict φ; accept small misfit; tangent joins where the drawing is smooth, boolean corners only where the drawing has a real corner.
- **Forcing shared radii on the phoenix** broke the right slit. Lesson: share sizes only where it does not change the shape's meaning.
- **Tuning fillets jointly** (tangency through `derive`) distorted the blue M. Tune fillets one at a time with the rest fixed.
- **Brush strokes (FP monogram)** fit badly as outlines (38 circles). `centerline.py` (one circle per stroke centre line, width from the distance transform) is steadier (IoU ≈ 0.88 across modes), but loses small notches.

## What worked

- **Orange M:** everything on a 32 px module: width 4u, gap 3u, bend radii 5u / 9u concentric, fillets 2u, flare 5u, 25u square, all circle centres on one horizontal line. IoU 0.96. The pattern is what makes it read as designed.
- **Blue M:** a mirrored formula of 12 circles plus straight foot cuts; feet regularised to 1:2:1 at 15°, meeting on the axis. IoU 0.95. Lobe and loop corners stay crisp (no fillets).
- **Phoenix, scheme 2:** 16 circles inside one big disc, formula written by hand, tuned automatically, exported as true arcs: IoU ≈ 0.93, no jagged joints, and the construction can be explained in a few sentences. The user approved this method on 2026-12-10.
- **Phoenix, free curves (`freecurve.py`):** 40 Béziers, IoU 0.97, smooth, but it is a tracing, not an anatomy. Use only when the user wants faithful curves over construction.
