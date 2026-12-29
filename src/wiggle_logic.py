"""Carried-survivor Wiggle decision logic, kept separate from repair/hook paths."""
from __future__ import annotations


def choose_target(dual, angle, direction, last_shot_at, now, sample_history, last_side=None):
    """Return the next Wiggle target or None.

    Rules derived from the 4K recordings and the known Wiggle mechanic:
      * two opposing Good/Great bands, around 0 and 180 degrees;
      * the pointer may be moving in either direction;
      * Great is preferred when visible, Good is the safe fallback;
      * one physical skill check gets at most one press.
    """
    if not dual:
        return None
    direction_now = 0
    if len(sample_history) >= 4:
        span = sample_history[-1][1] - sample_history[0][1]
        if abs(span) >= 12.0:
            direction_now = -1 if span < 0 else 1
    if direction_now == 0:
        return None

    def arc_width(band):
        a, b = band
        width = (b - a) % 360.0
        return width if width <= 180.0 else 360.0 - width

    def in_arc(a, lo, width):
        if width <= 0.0:
            return False
        return (a - lo) % 360.0 <= width

    # find_dual_zone returns two bands in angular order. Assign the band whose
    # Good centre is closer to 0 deg to "right", and the other to "left".
    def centre(band):
        a, b = band
        width = (b - a) % 360.0
        # Choose the short arc; then advance from the start.
        if width > 180.0:
            width = 360.0 - width
        return (a + width / 2.0) % 360.0

    def axis_dist(c):
        return min(c, 360.0 - c)

    pairs = list(zip(dual["good"], dual["great"]))
    pairs.sort(key=lambda gr: axis_dist(centre(gr[0])))
    right_pair, left_pair = pairs[0], pairs[1]
    allowed = [("right", right_pair[0], right_pair[1]),
               ("left", left_pair[0], left_pair[1])]
    if last_side is not None:
        allowed = [x for x in allowed if x[0] != last_side]
    bands = []
    for side, good, great in allowed:
        if last_side is not None and side == last_side:
            # The current band is consumed until the pointer reaches the
            # opposite band; otherwise reversing at its centre would score
            # the same zone again.
            continue
        gs, ge = good
        gw = arc_width(good)
        gc = (gs + gw / 2.0) % 360.0
        if great is not None:
            rw = arc_width(great)
            rs = great[0]
            rc = (rs + rw / 2.0) % 360.0
            aim = rc
        else:
            rw = 0.0
            rc = None
            aim = gc
        # Distance from the pointer to the Good band along the direction of
        # travel. If already inside, distance is zero. This is the correct
        # notion of "next band" for both clockwise and counter-clockwise.
        if direction_now < 0:
            entry_dist = 0.0 if in_arc(angle, gs, gw) else (angle - ge) % 360.0
        else:
            entry_dist = 0.0 if in_arc(angle, gs, gw) else (gs - angle) % 360.0
        ahead = (angle - aim) % 360.0 if direction_now < 0 else (aim - angle) % 360.0
        inside_good = in_arc(angle, gs, gw)
        bands.append((0 if inside_good else 1, entry_dist, ahead,
                      side, aim, gc, gw, rc, rw))
    inside_rank, entry_dist, ahead, side, aim, gc, gw, rc, rw = min(bands)
    if entry_dist > 150.0 and not inside_rank:
        return None
    # For the wide Wiggle arc, pressing as soon as the pointer is inside Good
    # is valid and safest. Only approach within a short lead if not yet inside.
    if inside_rank and ahead > max(12.0, gw / 2.0):
        # Do not press at the wrong (far) edge; wait until the pointer has
        # moved closer to the selected band's centre.
        return None
    if not inside_rank and entry_dist > 18.0:
        return None
    if last_shot_at is not None and now - last_shot_at < 0.35:
        return None
    return {
        "side": side, "aim": aim, "ahead": ahead, "direction": direction_now,
        "good_centre": gc, "good_width": gw, "great_centre": rc, "great_width": rw,
    }

def decide(dual, angle, sample_history, state, last_shot_at, now):
    """Return a side-effect-free Wiggle action."""
    target = choose_target(dual, angle, 0, last_shot_at, now, sample_history)
    if target is None:
        return None
    return target
