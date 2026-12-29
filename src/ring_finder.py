"""Automatic centre-region skill-check ring locator for the DBD QTE tool."""
from __future__ import annotations

import math

import cv2
import numpy as np

import fast_geo


def bright_label_box(gray, cx, cy, side):
    """Cheap pre-check for the bright key-prompt label near the ring centre."""
    h, w = gray.shape[:2]
    half = max(24, int(side * 0.5))
    left = max(0, min(int(round(cx - half)), w - 1))
    top = max(0, min(int(round(cy - half)), h - 1))
    right = min(w, left + half * 2)
    bottom = min(h, top + half * 2)
    if right - left < 40 or bottom - top < 40:
        return None
    crop = gray[top:bottom, left:right]
    mask = (crop >= 170).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    best = None
    for i in range(1, count):
        x, y, bw, bh, area = (int(stats[i, 0]), int(stats[i, 1]),
                              int(stats[i, 2]), int(stats[i, 3]),
                              int(stats[i, 4]))
        if area < 120 or bw < 18 or bh < 10:
            continue
        aspect = bw / float(max(1, bh))
        fill = area / float(max(1, bw * bh))
        if not 1.2 <= aspect <= 7.0 or fill < 0.30:
            continue
        if bw > (right - left) * 0.8:
            continue
        score = area * fill
        if best is None or score > best[0]:
            best = (score, left + x, top + y, bw, bh)
    return None if best is None else best


def find_center_ring(gray, hsv, cx, cy, hint_radius, search_scale=0.5, window_side=None):
    """Locate the skill-check ring by radial white-band profiling.

    Returns (cx, cy, radius, score) in full-resolution coordinates, or None.
    The search is anchored near the screen centre and around the expected
    radius, which is far more stable than a full Hough transform.
    """
    h, w = gray.shape[:2]
    side = int(round(float(window_side) if window_side else min(h, w) * 0.60))
    side = int(max(120, min(side, w, h)))
    left = int(round(cx - side / 2.0))
    top = int(round(cy - side / 2.0))
    left = max(0, min(left, w - side))
    top = max(0, min(top, h - side))
    crop_gray = gray[top:top + side, left:left + side]
    crop_hsv = hsv[top:top + side, left:left + side]

    scale = float(search_scale) if 0.0 < float(search_scale) < 1.0 else 1.0
    small = crop_gray
    small_hsv = crop_hsv
    if scale != 1.0:
        small = cv2.resize(crop_gray, None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_AREA)
        small_hsv = cv2.resize(crop_hsv, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_AREA)
    ch, cw = small.shape[:2]
    white = small >= 130

    hint = max(6.0, float(hint_radius) * scale)
    lo = max(6.0, hint * 0.62)
    hi = max(lo + 6.0, hint * 1.42)
    radii = np.arange(lo, hi, 1.0)
    if radii.size < 4:
        return None
    n = radii.size
    band = np.concatenate([radii - 2.0, radii, radii + 2.0])

    angles = np.linspace(0.0, 2.0 * np.pi, 480, endpoint=False)
    cos_a = np.cos(angles)[:, None]
    sin_a = np.sin(angles)[:, None]
    ccx, ccy = cw / 2.0, ch / 2.0
    step = max(2, int(round(hint * 0.16)))
    reach = int(round(hint * 0.45))

    best = None
    for dy in range(-reach, reach + 1, step):
        for dx in range(-reach, reach + 1, step):
            px, py = ccx + dx, ccy + dy
            xs = px + cos_a * band[None, :]
            ys = py - sin_a * band[None, :]
            if (xs.min() < 0 or ys.min() < 0
                    or xs.max() >= cw or ys.max() >= ch):
                continue
            hits = white[ys.astype(np.int32), xs.astype(np.int32)]
            inner = hits[:, :n].mean(axis=0)
            ring = hits[:, n:2 * n].mean(axis=0)
            outer = hits[:, 2 * n:].mean(axis=0)
            contrast = ring - 0.5 * (inner + outer)
            prior = 1.0 - np.abs(radii - hint) / max(1.0, hint * 0.62)
            score = (ring + contrast) * np.clip(prior, 0.0, 1.0)
            i = int(np.argmax(score))
            if best is None or score[i] > best[0]:
                best = (float(score[i]), float(ring[i]),
                        (px / scale) + left, (py / scale) + top,
                        float(radii[i] / scale))

    if best is None or best[1] < 0.18:
        return None

    score, _, gx, gy, radius = best
    sampler = fast_geo.PolarSampler(gx - left, gy - top, radius,
                                    shape=crop_gray.shape)
    if sampler.radii.size == 0 or not sampler.valid(crop_gray.shape):
        return None
    thickness = sampler.thickness(crop_gray)
    zone = fast_geo.find_zone(thickness)
    wide = fast_geo.find_wide_zone(thickness)
    needle = fast_geo.pointer_angle(sampler.red_mask(crop_hsv))
    if (zone is None and wide is None) or needle is None:
        return None
    return (gx, gy, radius, score)
