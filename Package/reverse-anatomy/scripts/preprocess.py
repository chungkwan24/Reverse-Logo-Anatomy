"""Unified, color-aware, illumination-robust foreground mask extraction for Reverse-Logo-Anatomy.

Pure OpenCV + NumPy. Replaces ad-hoc fixed-threshold RGB channel heuristics and
destructive Gaussian-blur division across boolfit/run.py, anatomy.py, and centerline.py.

Key capabilities:
  1. Alpha-aware loading for transparent PNGs.
  2. Background surface estimation in (sRGB-luminance + CIE Lab chroma) space:
     - Clean/uniform digital backgrounds use exact median background color (zero
       hollowing of thick solids, zero halo saturation on light-on-dark marks).
     - Uneven lighting / paper / whiteboard photos fit a robust 2D polynomial
       surface to background-only pixels (IRLS), flattening gradients and lamp
       shadows without dipping into solid fills.
  3. Polarity-aware contrast + CIE Lab chromatic distance (detects saturated
     colored marks like bright orange on white while rejecting opposite-polarity
     glare).
  4. Safe border-artifact filtering: removes outer desks, frames, rounded-tile
     corners, and thin edge-hugging bezels/spines while protecting genuine
     border-touching logos.
  5. Smart speck & dot-grid denoising that preserves small legitimate logo parts.
  6. Explicit empty-mask validation helper.
"""
from __future__ import annotations

import cv2
import numpy as np


def read_image_bgr(path: str) -> tuple[np.ndarray, np.ndarray | None]:
    """Read an image from disk and return (bgr_u8, alpha_u8_or_None)."""
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    if raw.ndim == 2:
        return cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR), None
    if raw.shape[2] == 4:
        alpha = raw[:, :, 3]
        # Composite onto white for BGR visualization/fallback
        a = alpha[:, :, None].astype(np.float32) / 255.0
        bgr = np.clip(raw[:, :, :3].astype(np.float32) * a + 255.0 * (1.0 - a), 0, 255).astype(np.uint8)
        return bgr, alpha
    return raw[:, :, :3], None


def _fit_poly_surface(vals_hwc: np.ndarray, bg_mask: np.ndarray, deg: int = 3, grid: int = 160) -> np.ndarray:
    """Fit a smooth 2D polynomial surface to `vals_hwc` over `bg_mask` using 2-pass Huber IRLS."""
    H, W = vals_hwc.shape[:2]
    scale = min(1.0, grid / max(H, W))
    gh = max(16, int(round(H * scale)))
    gw = max(16, int(round(W * scale)))

    v_s = cv2.resize(vals_hwc, (gw, gh), interpolation=cv2.INTER_AREA)
    m_s = cv2.resize(bg_mask.astype(np.uint8), (gw, gh), interpolation=cv2.INTER_NEAREST) > 0

    ys, xs = np.mgrid[:gh, :gw]
    xn = (xs / max(gw - 1, 1)) * 2.0 - 1.0
    yn = (ys / max(gh - 1, 1)) * 2.0 - 1.0

    cols = [np.ones_like(xn), xn, yn, xn * xn, xn * yn, yn * yn]
    if deg >= 3:
        cols += [xn * xn * xn, xn * xn * yn, xn * yn * yn, yn * yn * yn]
    B = np.stack(cols, axis=-1).astype(np.float32)

    idx = m_s if int(m_s.sum()) >= 25 else np.ones((gh, gw), dtype=bool)
    A = B[idx]
    C = 1 if v_s.ndim == 2 else v_s.shape[2]
    Y = v_s[idx].reshape(-1, C).astype(np.float32)

    w = np.ones(len(A), dtype=np.float32)
    coef = None
    for _ in range(2):
        Aw = A * w[:, None]
        Yw = Y * w[:, None]
        coef, *_ = np.linalg.lstsq(Aw, Yw, rcond=None)
        res = np.linalg.norm(Y - A @ coef, axis=1)
        mad = float(np.median(res)) * 1.4826 + 1.5
        w = np.where(res <= 2.0 * mad, 1.0, (2.0 * mad) / np.maximum(res, 1e-6))

    surf_s = (B.reshape(-1, B.shape[-1]) @ coef).reshape(gh, gw, C).astype(np.float32)
    surf = cv2.resize(surf_s, (W, H), interpolation=cv2.INTER_CUBIC)
    if vals_hwc.ndim == 2 and surf.ndim == 3:
        return surf[:, :, 0]
    return surf


def _filter_border_artifacts(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Drop outer background/desk/frame/bezel/corner-wedge border components while keeping border-touching logos."""
    H, W = mask.shape
    perim = 2 * (H + W)
    total_px = H * W

    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    keep = np.zeros((H, W), dtype=bool)
    removed = np.zeros((H, W), dtype=bool)
    dropped_cnt = 0

    for i in range(1, n):
        area = int(st[i, cv2.CC_STAT_AREA])
        x = int(st[i, cv2.CC_STAT_LEFT])
        y = int(st[i, cv2.CC_STAT_TOP])
        w = int(st[i, cv2.CC_STAT_WIDTH])
        h = int(st[i, cv2.CC_STAT_HEIGHT])
        touches_border = (x == 0 or y == 0 or x + w >= W or y + h >= H)

        if not touches_border:
            keep[lab == i] = True
            continue

        comp = lab == i
        top = int(comp[0, :].sum())
        bot = int(comp[-1, :].sum())
        lef = int(comp[:, 0].sum())
        rig = int(comp[:, -1].sum())
        bpx = top + bot + lef + rig

        perim_frac = bpx / max(perim, 1)
        max_edge_frac = max(top / max(W, 1), bot / max(W, 1), lef / max(H, 1), rig / max(H, 1))
        area_frac = area / max(total_px, 1)

        # 1. Outer desk, background surround, or full-perimeter rim
        is_bg_frame = (perim_frac > 0.45) or (area_frac > 0.60) or (max_edge_frac > 0.70)

        # 2. Thin edge-hugging strip (whiteboard bezel, sketchbook spine/edge)
        is_thin_strip = (
            (x == 0 and w <= 0.08 * W and h >= 0.15 * H)
            or (x + w >= W and w <= 0.08 * W and h >= 0.15 * H)
            or (y == 0 and h <= 0.08 * H and w >= 0.15 * W)
            or (y + h >= H and h <= 0.08 * H and w >= 0.15 * W)
        )

        # 3. Small corner-hugging wedge (e.g. white rounded corners on an icon tile)
        touches_corner = (
            (top > 0 and lef > 0)
            or (top > 0 and rig > 0)
            or (bot > 0 and lef > 0)
            or (bot > 0 and rig > 0)
        )
        is_corner_wedge = touches_corner and (w <= 0.15 * W and h <= 0.15 * H) and (area_frac < 0.02)

        # 4. Tiny border noise speck
        is_tiny_border = area < max(80, int(0.0005 * total_px))

        if is_bg_frame or is_thin_strip or is_corner_wedge or is_tiny_border:
            removed |= comp
            dropped_cnt += 1
        else:
            keep |= comp

    return keep, removed, dropped_cnt


def _denoise_specks(
    mask: np.ndarray,
    removed_border: np.ndarray,
    is_clean: bool,
) -> tuple[np.ndarray, int]:
    """Remove dot-grid points, paper specks, detached bezel slivers, and desk-seam fragments."""
    H, W = mask.shape
    total_px = H * W
    min_dim = min(H, W)

    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if n <= 1:
        return mask, 0

    # Adaptive minimum area: small enough to keep real dots/pupils/beaks/leaves (>=0.1% area),
    # large enough to eliminate dot-grid points and paper/shadow specks.
    if is_clean:
        min_area = 16
    else:
        min_area = min(max(64, int(0.00025 * total_px)), int(0.0006 * total_px))

    near_removed = None
    if removed_border.any() and not is_clean:
        rad = max(12, int(round(0.045 * min_dim)))
        k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))
        near_removed = cv2.dilate(removed_border.astype(np.uint8), k_dil) > 0

    out = np.zeros((H, W), dtype=bool)
    dropped = 0
    for i in range(1, n):
        area = int(st[i, cv2.CC_STAT_AREA])
        x = int(st[i, cv2.CC_STAT_LEFT])
        y = int(st[i, cv2.CC_STAT_TOP])
        w = int(st[i, cv2.CC_STAT_WIDTH])
        h = int(st[i, cv2.CC_STAT_HEIGHT])

        if area < min_area:
            dropped += 1
            continue

        # Detached thin bezel / margin line sitting entirely inside the outer 5% edge strip
        if not is_clean and area < int(0.002 * total_px):
            in_outer_margin = (
                (x + w <= 0.05 * W)
                or (x >= 0.95 * W)
                or (y + h <= 0.05 * H)
                or (y >= 0.95 * H)
            )
            thin_aspect = (min(w, h) <= max(8, int(0.02 * min_dim))) and (max(w, h) / max(min(w, h), 1) >= 8.0)
            if in_outer_margin and thin_aspect:
                dropped += 1
                continue

        # Small fragment immediately adjacent to a removed desk / frame region
        if near_removed is not None and area < int(0.0015 * total_px):
            comp = lab == i
            if (comp & near_removed).any():
                dropped += 1
                continue

        out[lab == i] = True

    return out, dropped


def validate_mask(
    mask: np.ndarray,
    min_fg_ratio: float = 0.003,
    min_max_cc_ratio: float = 0.001,
) -> tuple[bool, dict]:
    """Check whether an extracted mask contains a viable logo silhouette."""
    H, W = mask.shape[:2]
    total_px = max(H * W, 1)
    fg_pixels = int(mask.sum())
    fg_ratio = fg_pixels / total_px

    n, _, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    num_cc = max(n - 1, 0)
    max_cc_px = int(st[1:, cv2.CC_STAT_AREA].max()) if num_cc > 0 else 0
    max_cc_ratio = max_cc_px / total_px

    ok = (fg_ratio >= min_fg_ratio) and (max_cc_ratio >= min_max_cc_ratio)
    reason = ""
    if not ok:
        if fg_ratio < min_fg_ratio:
            reason = (
                f"extracted mask is nearly empty (fg_ratio={fg_ratio:.5f} < {min_fg_ratio}, "
                f"fg_pixels={fg_pixels}); check --light polarity or image contrast"
            )
        else:
            reason = (
                f"extracted mask has only tiny fragments (max_cc_ratio={max_cc_ratio:.5f} < {min_max_cc_ratio}, "
                f"components={num_cc}); check --light polarity or image contrast"
            )
    return ok, {
        "fg_pixels": fg_pixels,
        "fg_ratio": float(fg_ratio),
        "max_cc_pixels": max_cc_px,
        "max_cc_ratio": float(max_cc_ratio),
        "num_components": int(num_cc),
        "ok": bool(ok),
        "reason": reason,
    }


def extract_mask(
    path: str,
    light: bool = False,
    threshold: float | None = None,
    return_info: bool = False,
):
    """Extract a clean boolean foreground mask from a logo image or sketch photo.

    Parameters
    ----------
    path : str
        Path to input image.
    light : bool
        True if the logo is lighter than its background (e.g. white mark on dark/blue).
        False (default) if the logo is darker or more saturated than a light background.
    threshold : float | None
        Optional manual threshold (0-255, backwards-compatible with legacy CLI).
        When None (recommended default), automatically adapts using Lab + sRGB
        background subtraction and Otsu + background noise floor.
    return_info : bool
        If True, returns `(mask, info_dict)`. Otherwise returns `mask` (2D bool array).
    """
    bgr, alpha = read_image_bgr(path)
    H, W = bgr.shape[:2]

    # 1. Transparent PNG fast path
    if alpha is not None and int(alpha.min()) < 245:
        am = alpha > 127
        ratio = float(am.mean())
        if 0.001 < ratio < 0.99:
            _, stats = validate_mask(am)
            if return_info:
                return am, {
                    "width": W,
                    "height": H,
                    "light": bool(light),
                    "used_alpha": True,
                    "is_clean_bg": True,
                    "threshold_used": 127.0,
                    "border_dropped_components": 0,
                    "specks_dropped": 0,
                    **stats,
                }
            return am

    # 2. Compute sRGB luminance Y and CIE Lab (a, b) chroma channels
    # Using sRGB gray Y for luminance contrast keeps 50% anti-aliased/blurred edges
    # centered at 50% contrast (avoiding CIE L* cube-root edge erosion on photos),
    # while CIE Lab (a, b) provides perceptually accurate chromatic separation.
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    feat = np.dstack([gray, lab[:, :, 1], lab[:, :, 2]])  # (Y_srgb, a*, b*)

    # 3. Initial background candidate mask via coarse Otsu on Y
    y_u8 = np.clip(gray, 0, 255).astype(np.uint8)
    otsu_y, _ = cv2.threshold(y_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if light:
        bg_cand = gray <= max(float(otsu_y), float(np.percentile(gray, 45)))
    else:
        bg_cand = gray >= min(float(otsu_y), float(np.percentile(gray, 55)))

    bg_vals = gray[bg_cand]
    if bg_vals.size > 10:
        bg_med_y = float(np.median(bg_vals))
        bg_mad_y = float(np.median(np.abs(bg_vals - bg_med_y))) * 1.4826
        bg_iqr = float(np.percentile(bg_vals, 90) - np.percentile(bg_vals, 10))
    else:
        bg_mad_y, bg_iqr = 0.0, 0.0
    is_clean = (bg_mad_y < 2.0) and (bg_iqr < 6.0)

    # 4. Estimate background-only surface
    if is_clean:
        bg_med_vec = np.median(feat[bg_cand], axis=0).astype(np.float32)
        bg_surf = np.broadcast_to(bg_med_vec, feat.shape)
    else:
        # Exclude dark outer desk / deep ink before fitting the smooth paper/canvas surface
        if not light:
            p50 = float(np.percentile(gray, 50))
            p90 = float(np.percentile(gray, 90))
            bg_cand = gray >= max(float(otsu_y), p50 - 0.35 * max(p90 - p50, 20.0))
        else:
            p10 = float(np.percentile(gray, 10))
            p50 = float(np.percentile(gray, 50))
            bg_cand = gray <= min(float(otsu_y), p50 + 0.35 * max(p50 - p10, 20.0))
        bg_surf = _fit_poly_surface(feat, bg_cand, deg=3, grid=160)

    # 5. Polarity-aware luminance + Lab chromatic distance score
    dY = (gray - bg_surf[:, :, 0]) if light else (bg_surf[:, :, 0] - gray)
    da = feat[:, :, 1] - bg_surf[:, :, 1]
    db = feat[:, :, 2] - bg_surf[:, :, 2]
    dC = np.hypot(da, db)
    dY_pos = np.maximum(dY, 0.0)

    if is_clean:
        # Digital marks: preserve saturated colors (even bright orange/yellow/cyan)
        score = np.where(dY > -15.0, np.hypot(dY_pos, 1.15 * dC), 0.0)
    else:
        # Photos/sketches: luminance contrast + damped chroma; reject opposite-polarity glare
        score = np.where(dY > -8.0, np.hypot(dY_pos, 0.55 * dC), 0.0)

    # 6. Background noise floor & thresholding
    bg_scores = score[bg_cand]
    bg_med = float(np.median(bg_scores)) if bg_scores.size else 0.0
    bg_mad = float(np.median(np.abs(bg_scores - bg_med))) * 1.4826 if bg_scores.size else 0.0
    noise_floor = max(16.0 if is_clean else 22.0, bg_med + 5.5 * bg_mad)

    s_max = float(np.percentile(score, 99.8))
    if threshold is not None:
        # Manual override: map legacy 0-255 grey level to background-relative contrast
        t_val = float(threshold)
        if not light:
            thresh = max(noise_floor * 0.5, 255.0 - t_val)
        else:
            bg_y_med = float(np.median(bg_surf[:, :, 0]))
            thresh = max(noise_floor * 0.5, t_val - bg_y_med) if t_val > bg_y_med + 10.0 else max(noise_floor * 0.5, 255.0 - t_val)
    else:
        if s_max <= noise_floor:
            thresh = noise_floor + 1.0
        else:
            s_norm = np.clip(score / max(s_max, 1.0) * 255.0, 0, 255).astype(np.uint8)
            t_otsu_u8, _ = cv2.threshold(s_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            t_otsu = (float(t_otsu_u8) / 255.0) * s_max
            thresh = max(t_otsu, noise_floor)

    raw_mask = score > thresh

    # 7. Safe border-artifact filtering & speck/dot-grid denoising
    mask_nb, removed_border, border_dropped = _filter_border_artifacts(raw_mask)
    mask, specks_dropped = _denoise_specks(mask_nb, removed_border, is_clean=is_clean)

    _, stats = validate_mask(mask)
    if return_info:
        return mask, {
            "width": W,
            "height": H,
            "light": bool(light),
            "used_alpha": False,
            "is_clean_bg": bool(is_clean),
            "threshold_used": round(float(thresh), 2),
            "noise_floor": round(float(noise_floor), 2),
            "border_dropped_components": int(border_dropped),
            "specks_dropped": int(specks_dropped),
            **stats,
        }
    return mask


def make_mask(path: str, light: bool = False, threshold: float | None = None) -> np.ndarray:
    """Return a 2D boolean foreground mask (drop-in replacement for boolfit/run.py)."""
    return extract_mask(path, light=light, threshold=threshold, return_info=False)


def load_mask(
    path: str,
    light: bool = False,
    threshold: float | None = None,
    smooth_edges: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(gray_u8, mask_u8)` for anatomy.py and centerline.py."""
    bgr, _ = read_image_bgr(path)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mask_bool, info = extract_mask(path, light=light, threshold=threshold, return_info=True)
    mask_u8 = (mask_bool.astype(np.uint8)) * 255
    if smooth_edges and not info["is_clean_bg"]:
        # Gentle closing only (never destructive open on thin lines like sketch_05)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, k)
    return gray, mask_u8
