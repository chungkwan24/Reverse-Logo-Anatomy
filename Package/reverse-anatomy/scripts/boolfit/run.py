"""One-command scheme-2 run: spec + image -> tuned circles, true-arc logo.svg,
layered construction.svg + construction.png, spec.json, params.json, and 4-panel compare.png.

usage: python -I run.py SPEC.py IMAGE OUTDIR [--light] [--threshold T] [--bound 12] [--min-area 0.005]
                        [--fillets Name1,Name2] [--two-stage | --no-two-stage]
                        [--align [rigid|similarity|auto]]

  --light       the logo is light on a dark/coloured background (e.g. white M on blue).
                Default: dark/coloured logo on a light background.
  --threshold   optional manual threshold 0-255 (default: automatic Lab + luminance).
  --bound       how far (px) a circle centre may move while tuning (radius may change +-15 %).
  --min-area    drop slivers smaller than this share of the logo area (default 0.5 %).
  --fillets     comma-separated fillet primitive names (overrides/extends spec.FILLETS).
                Supports optional parent tangency hints: Name:ParentA+ParentB.
  --two-stage   force two-stage tangent-aware smooth fillet fitting (auto-enabled when FILLETS is non-empty).
  --no-two-stage disable two-stage fillet fitting even if spec.FILLETS is set.
  --align       pre-align a tilted/shifted photo mask into the spec's canonical upright frame.
                Bare --align defaults to 'similarity' (dx, dy, angle, scale); also supports 'rigid' and 'auto'.

Uses unified robust preprocessing (Lab colour + illumination surface + safe border-artifact
filtering + speck denoising) and fails loudly if the extracted mask is empty.
Prints IoU before and after tuning. IoU is a guide only: always compare by eye.
"""
import argparse
import json
import os
import sys
import numpy as np
from shapely.geometry import MultiPolygon

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_DIR = os.path.dirname(_THIS_DIR)
for _p in (_THIS_DIR, _SCRIPTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import boolfit, svgarc, construction  # noqa: E402
import preprocess  # noqa: E402


def make_mask(path, light=False, threshold=None):
    return preprocess.make_mask(path, light=light, threshold=threshold)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("image")
    ap.add_argument("outdir")
    ap.add_argument("--light", action="store_true")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--bound", type=float, default=12)
    ap.add_argument("--min-area", type=float, default=0.005)
    ap.add_argument("--fillets", type=str, default=None)
    ts_group = ap.add_mutually_exclusive_group()
    ts_group.add_argument("--two-stage", dest="two_stage", action="store_true", default=None)
    ts_group.add_argument("--no-two-stage", dest="two_stage", action="store_false")
    ap.add_argument(
        "--align",
        nargs="?",
        const="similarity",
        default=None,
        choices=["rigid", "similarity", "auto"],
    )
    a = ap.parse_args()

    os.makedirs(a.outdir, exist_ok=True)
    spec = boolfit.load_spec(a.spec)
    if not hasattr(spec, "FIX"):
        spec.FIX = set()
    if not hasattr(spec, "AXIS"):
        spec.AXIS = None
    if not hasattr(spec, "ROT_SYMMETRY"):
        spec.ROT_SYMMETRY = None

    orig_bgr, _ = preprocess.read_image_bgr(a.image)
    mask, mask_info = preprocess.extract_mask(a.image, light=a.light, threshold=a.threshold, return_info=True)
    ok, stats = preprocess.validate_mask(mask, min_fg_ratio=0.003, min_max_cc_ratio=0.001)
    if not ok:
        print(f"ERROR: empty or invalid foreground mask for {a.image}: {stats['reason']}", file=sys.stderr)
        sys.exit(2)

    H, W = mask.shape
    P_init = dict(spec.PRIMS)
    Q_init = boolfit.expand(spec, P_init)

    # Optional 2D rigid / similarity pre-alignment into spec's canonical upright frame
    if a.align is not None:
        mask, orig_bgr, align_info = boolfit.align_mask(spec, mask, mode=a.align, orig_bgr=orig_bgr)
        if align_info["applied"]:
            print(
                f"Align ({align_info['mode']}): dx={align_info['dx']:+.2f} dy={align_info['dy']:+.2f} "
                f"ang={align_info['angle_deg']:+.2f}deg scale={align_info['scale']:.4f} "
                f"(IoU {align_info['iou_before_align']:.3f} -> {align_info['iou_after_align']:.3f})"
            )
        else:
            print(
                f"Align ({align_info['mode']}): identity kept "
                f"(IoU {align_info['iou_before_align']:.3f}, gain below threshold)"
            )
    else:
        i0_raw = boolfit.iou(spec, P_init, mask)
        align_info = {
            "mode": "off",
            "applied": False,
            "dx": 0.0,
            "dy": 0.0,
            "angle_deg": 0.0,
            "scale": 1.0,
            "iou_before_align": round(i0_raw, 4),
            "iou_after_align": round(i0_raw, 4),
        }

    i0 = boolfit.iou(spec, P_init, mask)
    fillets = boolfit.parse_fillets(spec, cli_fillets=a.fillets)
    use_two_stage = bool(fillets) if a.two_stage is None else bool(a.two_stage and fillets)

    fillet_qa = {}
    if use_two_stage:
        P, fit_info = boolfit.fit_two_stage(spec, mask, fillets=fillets, bound=a.bound, return_info=True)
        fillet_qa = fit_info.get("fillet_qa", {})
    else:
        P = boolfit.fit(spec, mask, bound=a.bound)
        if fillets:
            fillet_qa = boolfit.compute_fillet_qa(spec, P_init, P, mask, fillets, bound=a.bound)

    i1 = boolfit.iou(spec, P, mask)
    print(f"IoU start {i0:.3f} -> tuned {i1:.3f}" + (" [two-stage]" if use_two_stage else ""))
    for fk, qa in fillet_qa.items():
        print(
            f"  Fillet QA [{fk}]: ROI IoU {qa['roi_iou_init']:.3f} -> {qa['roi_iou']:.3f}, "
            f"edge err mean {qa['local_mean_edge_err_px']:.2f}px / p95 {qa['local_p95_edge_err_px']:.2f}px "
            f"({qa['seed_method']})"
        )

    g, circles, Q = boolfit.to_shapely(spec, P)
    polys = list(g.geoms) if hasattr(g, "geoms") else [g]
    total = sum(p.area for p in polys)
    kept = [p for p in polys if p.area >= a.min_area * total and p.geom_type == "Polygon"]
    g = MultiPolygon(kept)
    d = svgarc.geom_to_d(g, circles) if kept else ""

    svg = os.path.join(a.outdir, "logo.svg")
    with open(svg, "w", encoding="utf-8") as f:
        f.write(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">'
            f'<g id="Logo"><path d="{d}" fill="#1a1a1a" fill-rule="evenodd"/></g></svg>\n'
        )

    params_path = os.path.join(a.outdir, "params.json")
    with open(params_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "iou_start": round(i0, 4),
                "iou_tuned": round(i1, 4),
                "prims": {k: [v[0]] + [round(x, 2) for x in v[1:]] for k, v in Q.items()},
            },
            f,
            indent=1,
        )

    Y, X = np.mgrid[:H, :W]
    rebuilt = boolfit.render(spec, P, X, Y) < 0

    exported = construction.export_deliverables(
        outdir=a.outdir,
        spec=spec,
        Q_init=Q_init,
        Q_tuned=Q,
        logo_d=d,
        orig_bgr=orig_bgr,
        mask=mask,
        rebuilt=rebuilt,
        iou_start=i0,
        iou_tuned=i1,
        light=a.light,
        fillet_qa=fillet_qa,
        alignment=align_info,
    )
    if not exported["png_ok"]:
        print(f"WARNING: construction.png not generated: {exported['png_backend']}", file=sys.stderr)

    print(
        f"wrote {svg}, construction.svg"
        + (", construction.png" if exported["png_ok"] else "")
        + ", spec.json, params.json, compare.png"
    )


if __name__ == "__main__":
    main()
