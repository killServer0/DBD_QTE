from __future__ import annotations
import math
import cv2
import numpy as np

ANGLE_BINS = 720
ANGLES = np.arange(ANGLE_BINS, dtype=np.float32) * (360.0 / ANGLE_BINS)
SIN = np.sin(np.radians(ANGLES)).astype(np.float32)
COS = np.cos(np.radians(ANGLES)).astype(np.float32)

class PolarSampler:
    def __init__(self, cx, cy, radius, inner_scale=0.55, outer_scale=1.35, shape=None):
        self.cx = float(cx)
        self.cy = float(cy)
        self.radius = float(radius)
        margin = max(2.0, min(cx, cy))
        if shape is not None:
            h, w = shape[:2]
            margin = min(margin, max(2.0, min(w - 1 - cx, h - 1 - cy)))
        outer = min(radius * outer_scale, margin)
        self.radii = np.arange(max(2.0, radius * inner_scale), outer + 0.5, 1.0, dtype=np.float32)
        self.xs = np.rint(self.cx + COS[:, None] * self.radii[None, :]).astype(np.int32)
        self.ys = np.rint(self.cy - SIN[:, None] * self.radii[None, :]).astype(np.int32)

    def valid(self, shape):
        h, w = shape[:2]
        if self.xs.size == 0 or self.ys.size == 0:
            return False
        return bool(self.xs.min() >= 0 and self.ys.min() >= 0
                    and self.xs.max() < w and self.ys.max() < h)

    def thickness(self, gray, level=140):
        return (gray[self.ys, self.xs] >= level).sum(axis=1).astype(np.float32)

    def red_mask(self, hsv):
        v = hsv[self.ys, self.xs]
        hue, sat, val = v[:, :, 0], v[:, :, 1], v[:, :, 2]
        return ((hue <= 10) | (hue >= 172)) & (sat >= 120) & (val >= 100)

def estimate_radius(gray, cx, cy, lo=60.0, hi=320.0):
    best = None
    ang = np.arange(180, dtype=np.float32) * 2.0
    dxs = SIN[::4][:180].astype(np.float32)
    dys = -COS[::4][:180].astype(np.float32)
    h, w = gray.shape[:2]
    for radius in np.arange(lo, hi, 4.0):
        xs = np.rint(cx + dxs * radius).astype(np.int32)
        ys = np.rint(cy + dys * radius).astype(np.int32)
        ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        if ok.sum() < 144:
            continue
        score = float((gray[ys[ok], xs[ok]] >= 140).mean())
        if best is None or score > best[1]:
            best = (float(radius), score)
    if best is None or best[1] < 0.45:
        return None
    return best[0]

def find_zone(thickness):
    """Locate the Great-skill-check arc in a polar thickness profile.

    Two things matter here:
      * the threshold must be low enough to include the whole bright arc, not
        only its brightest core (a 20 deg zone otherwise measures as 5 deg);
      * several nearby bright runs can belong to one arc, so merge them.
    """
    th = np.asarray(thickness, dtype=np.float32)
    base = float(np.median(th))
    peak = float(th.max())
    if peak < base + 2.0:
        return None

    level = base + (peak - base) * 0.40
    sup = th >= level
    idx = np.where(sup)[0]
    if idx.size < 3:
        return None

    runs = []
    start_i = prev_i = int(idx[0])
    for value in idx[1:]:
        value = int(value)
        if value == prev_i + 1:
            prev_i = value
            continue
        runs.append([start_i, prev_i])
        start_i = prev_i = value
    runs.append([start_i, prev_i])

    # Merge runs separated by a small gap (broken edges inside one arc).
    merged = [runs[0]]
    for run in runs[1:]:
        gap = (run[0] - merged[-1][1] - 1) * (360.0 / len(th))
        if gap <= 3.0:
            merged[-1][1] = run[1]
        else:
            merged.append(run)

    scale = 360.0 / len(th)

    # The Great arc is a fixed 3% of the circle (10.8 deg) regardless of perks:
    # Unnerving Presence, This Is Not Happening, Teamwork: Full Circuit and
    # Worn-Out Tools all modify the *Good* arc only. Only genuinely wider
    # special checks (Overcharge/Overcharge III, Oppression, Brand New Part,
    # Deputy's Badge) reach 5-7% (18-25 deg).
    #
    # A low brightness threshold can merge the dim Good arc or background
    # structure into the Great run, which is exactly how a 10.8 deg Great arc
    # ended up measuring 19.5-21 deg in testing. When that happens, re-threshold
    # inside the run and keep only the brightest contiguous core.
    GREAT_MAX_DEG = 15.0

    def refine_core(a0, b0):
        positions = np.arange(a0, b0 + 1) % len(th)
        seg = th[positions]
        seg_peak = float(seg.max())
        seg_base = float(np.median(seg))
        if seg_peak <= seg_base + 1.0:
            return a0, b0
        # 70% of the local contrast: keeps the bright plate, drops the dim tail
        core_level = seg_base + (seg_peak - seg_base) * 0.70
        core = np.where(seg >= core_level)[0]
        if core.size < 2:
            return a0, b0
        ca, cb = int(positions[core[0]]), int(positions[core[-1]])
        # Never let refinement collapse the arc below a plausible Great width;
        # a genuinely dim edge frame would otherwise shrink it to ~4 deg and
        # the caller would reject the whole check.
        if ((cb - ca + 1) * scale) < 6.0:
            return a0, b0
        return ca, cb

    best = None
    for run in merged:
        a, b = run[0], run[1]
        width = (b - a + 1) * scale
        if width > GREAT_MAX_DEG:
            a, b = refine_core(a, b)
            width = (b - a + 1) * scale
        if not (4.0 <= width <= 45.0):
            continue
        positions = np.arange(a, b + 1) % len(th)
        strength = float(th[positions].mean())
        if best is None or strength > best[0]:
            best = (strength, a, b)
    if best is None:
        return None
    _, a, b = best
    return ((a * scale) % 360.0, ((b + 1) * scale) % 360.0)


def pointer_angle(mask):
    if int(mask.sum()) < 24:
        return None
    w = mask.sum(axis=1).astype(np.float32)
    if w.max() <= 0:
        return None
    win = 9
    pad = np.r_[w[-win:], w, w[:win]]
    sm = np.convolve(pad, np.ones(win) / win, mode="same")[win:-win]
    peak = int(np.argmax(sm))
    idx = np.arange(ANGLE_BINS)
    delta = (idx - peak + ANGLE_BINS // 2) % ANGLE_BINS - ANGLE_BINS // 2
    sel = mask & (np.abs(delta)[:, None] <= 30)
    if int(sel.sum()) < 12:
        return None
    chosen = np.where(sel.any(axis=1))[0]
    sx = float(np.sin(np.radians(ANGLES[chosen])).sum())
    cy = float(np.cos(np.radians(ANGLES[chosen])).sum())
    if abs(sx) + abs(cy) < 1e-6:
        return None
    return math.degrees(math.atan2(sx, cy)) % 360.0


def normalize_frame(gray):
    """Stretch brightness to the full range using 1-99 percentiles.

    GDI capture can return HDR-tonemapped, heavily dimmed frames. The ring
    verdict depends on the *relative* contrast between the bright ring band
    and the dark background, which collapses when everything is dimmed.
    Percentile normalisation restores it regardless of capture brightness.

    Implemented with a 256-entry LUT instead of float32 arithmetic: the
    result is bit-identical (verified) but 3.8x faster (0.50 ms vs 1.90 ms on
    a 412x412 crop), which matters because this runs once per captured frame
    on the hot path.
    """
    if gray is None or gray.size == 0:
        return gray
    lo, hi = np.percentile(gray, (1.0, 99.0))
    if hi <= lo + 8:
        return gray
    k = 255.0 / (hi - lo)
    lut = np.clip((np.arange(256, dtype=np.float32) - lo) * k, 0, 255).astype(np.uint8)
    return cv2.LUT(gray, lut)


def hsv_bright(raw, lo_pct=1.0, hi_pct=99.0, cache=None, refresh=4):
    """Convert BGR to HSV with a brightness pre-stretch.

    Why this exists: the red needle is found with a fixed HSV gate
    (hue<=10 | hue>=172) & sat>=120 & val>=100. On a dim capture the V channel
    drops under 100 and the needle silently disappears -- the ring band can
    still be found (it only needs grey contrast) but pointer_angle() returns
    None forever, so the tool tracks a check it can never press. Measured on
    the reference recording: at 45% brightness the needle mask collapses from
    801 pixels to 14, and at 35% to zero.

    Stretching the *whole BGR frame* by its grey percentiles before the HSV
    conversion restores the needle at any brightness down to 25% while leaving
    the angle unchanged (linear scaling cannot rotate a hue cluster; measured
    drift < 1.3 deg). It also does not widen the false-positive surface: the
    two non-QTE frames that already produced an angle with the plain gate
    (red UI elements in the scene) produce the same angle after stretching.

    ``cache`` may be a list; when given, the percentile pair is recomputed at
    most every ``refresh`` calls (scene brightness changes slowly; the
    percentiles cost ~0.5 ms while convertScaleAbs costs ~0.05 ms). The cache
    starts empty and MUST be refreshed on the first call -- seeding it with
    zeros made lo=hi=0, which tripped the ``hi <= lo + 8`` guard and silently
    returned an un-stretched frame, i.e. the fix did nothing at all.
    """
    if raw is None or raw.size == 0:
        return None if raw is None else cv2.cvtColor(raw, cv2.COLOR_BGR2HSV)

    lo = hi = None
    if cache is not None:
        if len(cache) >= 3 and cache[2] < refresh:
            lo, hi = cache[0], cache[1]
            cache[2] += 1
    if lo is None:
        gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        lo, hi = np.percentile(gray, (lo_pct, hi_pct))
        lo, hi = float(lo), float(hi)
        if cache is not None:
            cache[:] = [lo, hi, 1]
    if hi <= lo + 8:
        return cv2.cvtColor(raw, cv2.COLOR_BGR2HSV)
    k = 255.0 / (hi - lo)
    boosted = cv2.convertScaleAbs(raw, alpha=k, beta=-lo * k)
    return cv2.cvtColor(boosted, cv2.COLOR_BGR2HSV)


def verify_ring(gray, cx, cy, radius):
    """Hard gate: is there really a bright arc at this radius?

    Returns (peak, inner, outer, contrast) or None. A real skill check shows a
    bright band near 
adius with dark surroundings; random scenery does not.
    This is what stops the tool from firing space at palettes, vaults or menus.
    """
    h, w = gray.shape[:2]
    angles = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    def coverage(rad):
        if rad <= 1.0:
            return 0.0
        xs = np.rint(cx + cos_a * rad)
        ys = np.rint(cy - sin_a * rad)
        if xs.min() < 0 or ys.min() < 0 or xs.max() >= w or ys.max() >= h:
            return None
        vals = gray[ys.astype(np.int32), xs.astype(np.int32)]
        return float((vals >= 140).mean())

    band = []
    for delta in range(-4, 5):
        val = coverage(radius + delta)
        if val is None:
            return None
        band.append(val)
    inner = coverage(radius * 0.62)
    outer = coverage(radius * 1.35)
    if inner is None or outer is None:
        return None
    peak = max(band)
    contrast = peak - max(inner, outer)
    return (peak, inner, outer, contrast)

def hud_region(monitor):
    h = int(monitor["height"]); w = int(monitor["width"])
    return {"left": int(monitor["left"]) + int(w * 0.30),
            "top": int(monitor["top"]) + int(h * 0.770),
            "width": max(8, int(w * 0.40)),
            "height": max(4, int(h * 0.070))}


def repair_hud_score(gray):
    if gray is None or gray.size == 0:
        return 0
    return int((gray >= 205).sum())


_TPL_REPAIR = None
_TPL_WIGGLE = None
_TPL_HEAL = None
_TPL_DIR = None


def set_label_templates(directory):
    """Load the repair/wiggle/heal HUD label templates from a directory."""
    global _TPL_REPAIR, _TPL_WIGGLE, _TPL_HEAL, _TPL_DIR
    _TPL_DIR = str(directory)
    _TPL_REPAIR = None
    _TPL_WIGGLE = None
    _TPL_HEAL = None


def _load_label_templates():
    global _TPL_REPAIR, _TPL_WIGGLE, _TPL_HEAL
    if _TPL_REPAIR is not None and _TPL_WIGGLE is not None and _TPL_HEAL is not None:
        return True
    if not _TPL_DIR:
        return False
    import os
    paths = {
        "repair": os.path.join(_TPL_DIR, "tpl_repair.png"),
        "wiggle": os.path.join(_TPL_DIR, "tpl_wiggle.png"),
        "heal": os.path.join(_TPL_DIR, "tpl_heal.png"),
    }
    if not all(os.path.exists(p) for p in paths.values()):
        return False
    _TPL_REPAIR = cv2.imread(paths["repair"], cv2.IMREAD_GRAYSCALE)
    _TPL_WIGGLE = cv2.imread(paths["wiggle"], cv2.IMREAD_GRAYSCALE)
    _TPL_HEAL = cv2.imread(paths["heal"], cv2.IMREAD_GRAYSCALE)
    return (_TPL_REPAIR is not None and _TPL_WIGGLE is not None
            and _TPL_HEAL is not None)


def find_ring_local(gray, cx, cy, radius, center_px=40, radius_px=6,
                    radius_lo=0.55, radius_hi=1.75, coarse=6):
    """Search a wide neighbourhood of the expected ring geometry.

    The fixed 4K geometry (0.4999W, 0.4907H, 0.0597H) verifies at contrast
    ~0.75 on the reference recordings, but a live session can render the ring
    a few pixels away or at a different size (DPI scaling, game UI scale,
    resolution mode). Verification then collapses and no skill check is ever
    sampled. v26: search centre +/-40px in 6px steps and radius 0.55x-1.75x
    (coarse pass first, then a fine pass around the best coarse hit), so a
    scaled or shifted HUD ring is found in one calibration and remembered.
    """
    if gray is None or gray.size == 0:
        return None
    h, w = gray.shape[:2]

    def _score(x, y, r):
        if x - r < 1 or y - r < 1 or x + r > w - 2 or y + r > h - 2:
            return None
        v = verify_ring(gray, x, y, r)
        if v is None:
            return None
        score = v[3] if v[3] > 0 else 0.0
        if v[0] >= 0.50:
            score += v[0] * 0.5
        return (score, x, y, r, v)

    # Coarse pass: wide centre and radius coverage.
    best = None
    r_lo = max(30.0, radius * radius_lo)
    r_hi = min(400.0, radius * radius_hi)
    for dx in range(-center_px, center_px + 1, coarse):
        for dy in range(-center_px, center_px + 1, coarse):
            x = cx + dx
            y = cy + dy
            for r in np.arange(r_lo, r_hi + 0.5, coarse):
                res = _score(x, y, float(r))
                if res is not None and (best is None or res[0] > best[0]):
                    best = res
    if best is None or best[0] < 0.45:
        return None
    # Fine pass: refine around the coarse hit at 1-2 px granularity.
    sx, sy, sr = best[1], best[2], best[3]
    for dx in range(-coarse, coarse + 1, 2):
        for dy in range(-coarse, coarse + 1, 2):
            for dr in range(-coarse, coarse + 1, 2):
                res = _score(sx + dx, sy + dy, sr + dr)
                if res is not None and res[0] > best[0]:
                    best = res
    if best is None or best[0] < 0.45:
        return None
    return (best[1], best[2], best[3], best[4])
    for dx in offsets:
        for dy in offsets:
            x = cx + dx
            y = cy + dy
            if x - radius < 1 or y - radius < 1 or x + radius > w - 2 or y + radius > h - 2:
                continue
            for sc in scales:
                r = radius * sc
                v = verify_ring(gray, x, y, r)
                if v is None:
                    continue
                score = v[3] if v[3] > 0 else 0.0
                if v[0] >= 0.50:
                    score += v[0] * 0.5
                if best is None or score > best[0]:
                    best = (score, x, y, r, v)
    if best is None or best[0] < 0.45:
        return None
    return (best[1], best[2], best[3], best[4])


def hud_action_label(gray, min_score=0.60, min_margin=0.12):
    """Classify the HUD action label as "wiggle" or "repair".

    The label band contains "修理" / "治疗" / "治疗自己(...)" / "挣扎".
    All three repair-side variants (repair, heal, heal-self) map to the repair
    path; this function only returns "wiggle" when the wiggle template is a
    clear winner over BOTH the repair and heal templates and is itself strong.
    Any uncertainty returns "repair", so the safety-critical repair/healing
    path always wins.
    """
    if gray is None or gray.size == 0:
        return "repair"
    if not _load_label_templates():
        return "repair"
    h, w = gray.shape[:2]
    # Wide label band relative to the caller's bottom search crop.
    # Measured on 4K: abs x 1550-2000, y 1648-1718 inside search box
    # (0.18W..0.82W, 0.72H..0.92H).
    x0, x1 = int(w * 0.3495), int(w * 0.5328)
    y0, y1 = int(h * 0.2153), int(h * 0.3773)
    band = gray[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
    if band.size == 0:
        return "repair"

    def best(tpl):
        if tpl is None or band.shape[0] < tpl.shape[0] or band.shape[1] < tpl.shape[1]:
            return 0.0
        return float(cv2.matchTemplate(band, tpl, cv2.TM_CCOEFF_NORMED).max())

    r = best(_TPL_REPAIR)
    wscore = best(_TPL_WIGGLE)
    hscore = best(_TPL_HEAL)
    if (wscore >= min_score and wscore - r >= min_margin
            and wscore - hscore >= min_margin):
        return "wiggle"
    return "repair"


def repair_hud_score_horiz(gray, min_run_ratio=0.06):
    """Score the longest horizontal bright run, not the raw pixel count.

    A progress bar is a long horizontal strip of near-white pixels; bright
    scenery is scattered. This rejects bright backgrounds that inflate the
    plain pixel count while still detecting a shifted or scaled HUD.
    """
    if gray is None or gray.size == 0:
        return 0
    bright = gray >= 205
    h, w = bright.shape[:2]
    if h == 0 or w == 0:
        return 0
    min_run = max(8, int(w * min_run_ratio))
    best = 0
    for y in range(h):
        row = bright[y]
        if not row.any():
            continue
        # Count the longest consecutive True run.
        idx = np.flatnonzero(row)
        if idx.size == 0:
            continue
        splits = np.flatnonzero(np.diff(idx) > 1)
        starts = np.concatenate(([0], splits + 1))
        ends = np.concatenate((splits, [idx.size - 1]))
        lengths = idx[ends] - idx[starts] + 1
        run = int(lengths.max())
        if run > best:
            best = run
    return best if best >= min_run else 0


def repair_hud_score_robust(gray, level=150, bands=16):
    """Score the best horizontal band of bright pixels.

    The in-game progress bar is a semi-transparent grey strip whose interior
    contains small white pips; at brightness 205 only those pips pass, so a
    4K session can log 0 for most frames even while the bar is visible. At 150
    the whole strip is bright enough, while scenery generally is not (the
    measured hook/non-QTE frames score near 0). Split the search area into
    horizontal bands and return the best band, which also tolerates a small
    vertical shift of the HUD.
    """
    if gray is None or gray.size == 0:
        return 0
    h = gray.shape[0]
    if h < bands:
        return int((gray >= level).sum())
    step = max(1, h // bands)
    best = 0
    for y in range(0, h - step + 1, step):
        score = int((gray[y:y + step] >= level).sum())
        if score > best:
            best = score
    return best


def find_wide_zone(thickness):
    """Locate the wide white success arc used by hook-struggle checks.

    A hook struggle has no Great/Good split: the white arc itself is the whole
    success window (~59 deg in the 4K recording). Repair/medical Great arcs are
    only 11-12.5 deg, so this detector deliberately rejects anything narrower
    than 30 deg. It is never used as a fallback for the narrow check detector.
    """
    th = np.asarray(thickness, dtype=np.float32)
    if th.ndim != 1 or th.size < 32:
        return None
    n = len(th)
    base = float(np.median(th))
    peak = float(th.max())
    if peak < base + 2.0:
        return None
    sup = th >= (base + (peak - base) * 0.40)
    idx = np.where(sup)[0]
    if idx.size < 8:
        return None

    runs = []
    start_i = prev_i = int(idx[0])
    for value in idx[1:]:
        value = int(value)
        if value == prev_i + 1:
            prev_i = value
            continue
        runs.append([start_i, prev_i])
        start_i = prev_i = value
    runs.append([start_i, prev_i])

    scale = 360.0 / n
    gap_bins = max(1, int(round(3.0 / scale)))
    merged = []
    for run in runs:
        if merged and run[0] - merged[-1][1] - 1 <= gap_bins:
            merged[-1][1] = run[1]
        else:
            merged.append(run)
    if len(merged) > 1 and merged[0][0] == 0 and merged[-1][1] == n - 1:
        merged[0][0] = merged[-1][0]
        merged.pop()

    best = None
    for a, b in merged:
        if a <= b:
            width_bins = b - a + 1
        else:
            width_bins = b + n - a + 1
        width = width_bins * scale
        if not (30.0 <= width <= 75.0):
            continue
        positions = np.arange(a, a + width_bins) % n
        strength = float(th[positions].mean())
        if best is None or strength > best[0]:
            best = (strength, a, b, width)
    if best is None:
        return None
    _, a, b, width = best
    return ((a * scale) % 360.0, ((b + 1) * scale) % 360.0, width)


def find_wide_zone_stable(history):
    if not history or len(history) < 6:
        return None
    stacked = np.stack(history[-8:], axis=0)
    return find_wide_zone(np.median(stacked, axis=0))


def _circular_runs(mask, gap_deg=3.0):
    """Return contiguous True runs as inclusive bin intervals, seam-aware."""
    mask = np.asarray(mask, dtype=bool)
    n = len(mask)
    idx = np.where(mask)[0]
    if idx.size == 0:
        return []
    runs = []
    a = prev = int(idx[0])
    for v in idx[1:]:
        v = int(v)
        if v == prev + 1:
            prev = v
        else:
            runs.append([a, prev])
            a = prev = v
    runs.append([a, prev])
    gap_bins = max(1, int(round(gap_deg / (360.0 / n))))
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] - 1 <= gap_bins:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    if len(merged) > 1 and merged[0][0] == 0 and merged[-1][1] == n - 1:
        merged[0][0] = merged[-1][0]
        merged.pop()
    return merged


def _run_width(run, n):
    a, b = int(run[0]), int(run[1])
    # _circular_runs may return a seam-spanning run whose start was moved to
    # the tail (e.g. [698, 22]). Width must wrap through 360, not be read as
    # a reversed interval.
    bins = (b - a + 1) if a <= b else (b + n - a + 1)
    return bins, bins * (360.0 / n)


def _circular_distance(a, b):
    return abs((float(a) - float(b) + 180.0) % 360.0 - 180.0)


def _fill_short_gaps(runs, max_gap=1):
    """Merge circular runs separated by at most max_gap bins."""
    if not runs:
        return runs
    merged = [list(runs[0])]
    for a, b in runs[1:]:
        if a - merged[-1][1] - 1 <= max_gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return merged


def find_dual_zone(good_thickness, great_thickness=None):
    """Locate the two opposing Wiggle (carried survivor) success zones.

    Wiggle checks are visually distinct from repair and hook-struggle checks:
    there are two opposing white Good bands around 0 and 180 degrees, each with
    a brighter, thicker Great core. The stable recording measurements are:

      * Good outer band: roughly 40-50 deg on each side.
      * Great core: roughly 24-36 deg on each side.
      * quiet quadrants at 90 and 270 degrees.

    Returns a dict with both Good/Great intervals and their centres, or None.
    This detector is independent of find_zone()/find_wide_zone().
    """
    good = np.asarray(good_thickness, dtype=np.float32)
    if good.ndim != 1 or good.size < 64:
        return None
    n = good.size
    base = float(np.median(good))
    peak = float(good.max())
    if peak < base + 3.0:
        return None

    # Keep the complete hollow-white Good band. 0.30 of peak contrast includes
    # the anti-aliased sides without leaking into the quiet quadrants.
    good_mask = good >= (base + (peak - base) * 0.30)
    good_runs = _circular_runs(good_mask, gap_deg=4.0)

    pairs = []
    for a_run in good_runs:
        wa_bins, wa = _run_width(a_run, n)
        if not (28.0 <= wa <= 70.0):
            continue
        ca = ((a_run[0] + wa_bins / 2.0) * (360.0 / n)) % 360.0
        for b_run in good_runs:
            if b_run is a_run:
                continue
            wb_bins, wb = _run_width(b_run, n)
            if not (28.0 <= wb <= 70.0):
                continue
            cb = ((b_run[0] + wb_bins / 2.0) * (360.0 / n)) % 360.0
            if _circular_distance((ca + 180.0) % 360.0, cb) > 18.0:
                continue
            # Avoid counting the same pair twice.
            key = tuple(sorted((round(ca, 1), round(cb, 1))))
            if any(p[0] == key for p in pairs):
                continue
            strength = float(np.mean([good[np.arange(a_run[0], a_run[0] + wa_bins) % n].mean(),
                                      good[np.arange(b_run[0], b_run[0] + wb_bins) % n].mean()]))
            pairs.append((key, strength, ca, cb, a_run, b_run, wa, wb))
    if not pairs:
        return None
    _, _, ca, cb, run_a, run_b, wa, wb = max(pairs, key=lambda p: p[1])

    def interval(run, width):
        # Seam-spanning runs are represented as [start, end] with start > end
        # after _circular_runs merges 0/360. Always rebuild from the start bin
        # and the measured width so both seam and normal runs are consistent.
        start = (run[0] * (360.0 / n)) % 360.0
        return [start, (start + width) % 360.0]

    def great_core(run, good_width):
        if great_thickness is None:
            return None
        high = np.asarray(great_thickness, dtype=np.float32)
        if high.shape != good.shape:
            return None
        bins = max(1, int(round(good_width / (360.0 / n))))
        pos = np.arange(run[0], run[0] + bins) % n
        seg_good = good[pos]
        seg_high = high[pos]
        # A solid white Great plate keeps almost all of its 140-bright radial
        # thickness at 205 brightness. A hollow white Good outline keeps only
        # the two anti-aliased edge pixels, so the ratio collapses. The old
        # 0.60 threshold combined with a run-width cap rejected nearly every
        # real Wiggle frame; measured clean frames sit at 0.88-0.93.
        ratio = seg_high / np.maximum(1.0, seg_good)
        mask = (seg_good >= 8.0) & (ratio >= 0.72)
        rr = _circular_runs(mask, gap_deg=2.0)
        if not rr:
            return None
        # Allow one weak bin inside the solid core: anti-aliasing can dip a
        # single sample below the ratio cut while the plate is still solid.
        rr = _fill_short_gaps(rr, max_gap=1)
        best = max(rr, key=lambda r: _run_width(r, n)[0])
        wbins, wdeg = _run_width(best, n)
        # The core is the bright inner plate. Accept the measured 24-43 deg
        # range; cap at the Good width so a fully bright band cannot exceed it.
        if not (8.0 <= wdeg <= max(24.0, good_width - 2.0)):
            return None
        # best[0] is a LOCAL bin inside this Good run's segment, not a global
        # one. Adding run[0] is what turns it into an absolute angle. Without
        # it the right-hand core happened to wrap back inside its own Good
        # band (~0 deg), which hid the bug, while the left-hand core landed on
        # the OPPOSITE side of the dial (~21 deg instead of ~180 deg) and every
        # left press aimed at the wrong band.
        st = ((run[0] + best[0]) * (360.0 / n)) % 360.0
        return [st, (st + wdeg) % 360.0]

    great_a = great_core(run_a, wa)
    great_b = great_core(run_b, wb)
    good_a = interval(run_a, wa)
    good_b = interval(run_b, wb)

    # Pair each Great core with the Good band it actually lies in. The two
    # runs can arrive in either order, so positional zip is unsafe.
    def mid(iv):
        a, b = iv
        w = (b - a) % 360.0
        if w > 180.0:
            w = 360.0 - w
        return (a + w / 2.0) % 360.0

    def dist(c, iv):
        return _circular_distance(c, mid(iv))

    if great_a is not None and dist(mid(great_a), good_b) < dist(mid(great_a), good_a):
        great_a, great_b = great_b, great_a

    return {
        'good': [good_a, good_b],
        'great': [great_a, great_b],
        'centres': [ca, cb],
        'widths': [wa, wb],
    }


def find_dual_zone_stable(good_history, great_history=None):
    if not good_history or len(good_history) < 5:
        return None
    good_med = np.median(np.stack(good_history[-7:], axis=0), axis=0)
    great_med = None
    if great_history:
        great_med = np.median(np.stack(great_history[-7:], axis=0), axis=0)
    return find_dual_zone(good_med, great_med)


def find_zone_stable(history):
    if not history or len(history) < 6:
        return None
    return find_zone(np.median(np.stack(history, axis=0), axis=0))

def feedback_state(hsv, sampler):
    """Classify the visible success/failure feedback around the ring.

    Returns "success" (yellow/red feedback ring), "failure" (mostly red),
    or None for a normal white check. Only ring-band pixels are sampled so
    world scenery cannot trip the classifier.
    """
    if hsv is None or sampler is None:
        return None
    v = hsv[sampler.ys, sampler.xs]
    if v.size == 0:
        return None
    hue, sat, val = v[:, :, 0], v[:, :, 1], v[:, :, 2]
    red = (((hue <= 10) | (hue >= 172)) & (sat >= 120) & (val >= 100))
    yellow = ((hue >= 15) & (hue <= 40) & (sat >= 80) & (val > 150))
    red_cover = float(red.mean()) if red.size else 0.0
    yellow_cover = float(yellow.mean()) if yellow.size else 0.0
    if red_cover >= 0.30 and red_cover > yellow_cover:
        return "failure"
    if yellow_cover >= 0.012:
        return "success"
    return None


# Measured skill-check ring geometry, identical in two independent 4K/60
# recordings (3840x2160): centre (0.4999W, 0.4907H), radius 0.0597H.
# The ring sits ~20 px ABOVE the geometric screen centre, which is why
# searching from H/2 could lock onto the wrong circle.
RING_CX_FRAC = 0.4999
RING_CY_FRAC = 0.4907
RING_R_FRAC = 0.0597


def ring_origin(monitor):
    """Expected skill-check ring (cx, cy, radius) for a monitor, in monitor-local px."""
    w = float(monitor["width"])
    h = float(monitor["height"])
    return (w * RING_CX_FRAC, h * RING_CY_FRAC, h * RING_R_FRAC)
