# Reverse-Logo-Anatomy

A skill for rebuilding a logo from a sketch, a photograph or a finished mark. Your agent reads the drawing and writes a short construction in circles, straight lines and boolean operations. The fitter adjusts the dimensions against the image. You get an editable SVG and a diagram that shows how to draw it again.

[Download reverse-anatomy.skill](https://github.com/chungkwan24/Reverse-Logo-Anatomy/releases/download/v1.0.0/reverse-anatomy.skill) · [Skill folder](Package/reverse-anatomy/) · [Method](Package/reverse-anatomy/SKILL.md)

从手绘草图、照片或现有标志出发，用圆、直线和布尔运算重画，保留原稿的造型意图，交付矢量标志和分层构造图。可以直接说「帮我做 logo 解剖」「手绘 logo 矢量化」或「用圆和布尔运算重画，画出构造图」。

![Threefold construction showing the repeated sector and its axes](docs/images/gt_05_rotational_construction.png)

## What to keep

1. **Intent.** Work from the supplied image. Never look up an existing construction online. Keep the opening, weight and rhythm that make the drawing recognizable.
2. **Clean joints.** Follow the curve through each join. A tiny notch can spoil a smooth turn even when the silhouettes overlap almost perfectly.
3. **Readable construction.** Reuse a radius or a module where the drawing supports it. Leave a ratio alone if regularizing it changes the character of the mark.

![Modular bars with a common grid for widths, gaps and bends](docs/images/gt_03_modular_bars_grid_construction.png)

## Try it

Import [reverse-anatomy.skill](Package/reverse-anatomy.skill) in an agent that supports skill uploads. For a folder install, unpack the archive into your agent’s skills directory, keeping `reverse-anatomy/SKILL.md` together with its scripts. Attach a drawing and ask for a reconstruction and a joint-by-joint comparison.

For the command line, run these commands from the repository root in a Python environment. The example pairs a simulated phone photo with its [construction spec](Package/reverse-anatomy/scripts/boolfit/examples/threefold.py).

```sh
pip install -r Package/reverse-anatomy/requirements.txt
cd Package/reverse-anatomy
python scripts/boolfit/run.py scripts/boolfit/examples/threefold.py samples/threefold.png out --align
```

For a new drawing, write or ask your agent to write a matching Python spec. It defines the primitives and how to combine them. Review it before running it, since the fitter executes Python code.

- Add `--light` for a light mark on a dark background.
- Use `--align rigid` for translation and rotation. Plain `--align` also adjusts scale.
- With a spec that names two rounding circles, pass their names as in `--fillets TopDip,BotDip`. The fitter solves the main shapes first, then refines the small tangent arcs.
- Set `ROT_SYMMETRY = (320, 320, 3)` in the spec to repeat one sector around (320, 320). Define `BladeO_0` once and use `BladeO_0`, `BladeO_1` and `BladeO_2` in the boolean program.

Open the four-panel `out/compare.png` first to inspect the source, mask, reconstruction and differences. Use `logo.svg` for the mark, layered `construction.svg` for editing and `construction.png` for review. The construction details and fitted values are in `spec.json` and `params.json`.

## v1.0 benchmark

The 40-sample evaluation recorded 0% mask wipeouts and zero residual noise specks on the sketch tests. Mean intersection over union (IoU) was **0.9945** on eight clean synthetic marks and **0.9766** against clean ground truth for eight aligned photo simulations.

![Photo fitting comparison before and after alignment](docs/images/align_degraded_compare.png)

The fillet tests recovered centers and radii with sub-pixel mean errors. In the threefold example above, five primitives expand to eleven, keeping the two central circles shared.

![Close view of the rounded joints during fillet recovery](docs/images/fillet_zoom_compare.png)

[MIT License](LICENSE)
