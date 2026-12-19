# Reverse-Logo-Anatomy

A skill for rebuilding a logo from a sketch, a photograph or a finished mark. Your agent reads the drawing and writes a short construction in circles, straight lines and boolean operations. The fitter adjusts the dimensions against the image. You get an editable SVG and a diagram that shows how to draw it again.

[Download reverse-anatomy.skill](https://github.com/chungkwan24/Reverse-Logo-Anatomy/releases/download/v1.0.0/reverse-anatomy.skill) · [Skill folder](Package/reverse-anatomy/) · [Method](Package/reverse-anatomy/SKILL.md)

从手绘草图、照片或现有标志出发，用圆、直线和布尔运算重画，保留原稿的造型意图，交付矢量标志和分层构造图。可以直接说「帮我做 logo 解剖」「手绘 logo 矢量化」或「用圆和布尔运算重画，画出构造图」。

![A ring with three offset sockets and a scalloped bore, showing the 120-degree construction](docs/images/sockets_construction.png)

Start with a ring. Two overlapping circles cut a socket through its outer edge, and a third widens the central opening. Repeat these three cuts at 120 and 240 degrees. The two shared circles and nine cuts give eleven construction circles.

## What to keep

1. **Intent.** Work from the supplied image. Never look up an existing construction online. Keep the opening, weight and rhythm that make the drawing recognizable.
2. **Clean joints.** Follow the curve through each join. A tiny notch can spoil a smooth turn even when the silhouettes overlap almost perfectly.
3. **Readable construction.** Reuse a radius or a module where the drawing supports it. Leave a ratio alone if regularizing it changes the character of the mark.

![Modular bars with a common grid for widths, gaps and bends](docs/images/gt_03_modular_bars_grid_construction.png)

## Try it

Import [reverse-anatomy.skill](Package/reverse-anatomy.skill) in an agent that supports skill uploads. For a folder install, unpack the archive into your agent’s skills directory, keeping `reverse-anatomy/SKILL.md` together with its scripts. Attach a drawing and ask for a reconstruction and a joint-by-joint comparison.

For the command line, run these commands from the repository root in a Python environment. The [socket example](docs/sockets.py) starts both ring radii four pixels away from the [synthetic target](docs/images/sockets.png). The fitter adjusts them to match the image.

```sh
pip install -r Package/reverse-anatomy/requirements.txt
python docs/sockets.py
python Package/reverse-anatomy/scripts/boolfit/run.py docs/sockets.py docs/images/sockets.png out
```

For a new drawing, write or ask your agent to write a matching Python spec. It defines the primitives and how to combine them. Review it before running it, since the fitter executes Python code.

- Add `--light` for a light mark on a dark background.
- For tilted photos, add `--align` to fit translation, rotation and scale. Use `--align rigid` for translation and rotation alone.
- With a spec that names two rounding circles, pass their names as in `--fillets TopDip,BotDip`. The fitter solves the main shapes first, then refines the small tangent arcs.
- Set `ROT_SYMMETRY = (320, 320, 3)` in the spec to repeat one sector around (320, 320). Define `Seat_0` once and use `Seat_0`, `Seat_1` and `Seat_2` in the boolean program.

Open the four-panel `out/compare.png` first to inspect the source, mask, reconstruction and differences. Use `logo.svg` for the mark, layered `construction.svg` for editing and `construction.png` for review. The construction details and fitted values are in `spec.json` and `params.json`.

## v1.0 benchmark

The 40-sample evaluation recorded 0% mask wipeouts and zero residual noise specks on the sketch tests. Mean intersection over union (IoU) was **0.9945** on eight clean synthetic marks and **0.9766** against clean ground truth for eight aligned photo simulations.

The socket example above is separate from this evaluation. The [comparison panel](docs/benchmark_panel.py) shows scores only for the original GT05 sample. All eight samples contribute to the photo mean.

![Seven photo comparisons and the original GT05 scores before and after alignment](docs/images/align_degraded_compare.png)

The fillet tests recovered centers and radii with sub-pixel mean errors.

![Close view of the rounded joints during fillet recovery](docs/images/fillet_zoom_compare.png)

[MIT License](LICENSE)
