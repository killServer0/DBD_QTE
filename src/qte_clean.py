
"""DBD perfect skill-check assistant (clean minimal implementation).

Screen capture + SendInput only. No memory reads, no injection,
no hooks, no network, no registry, no admin rights.
"""
from __future__ import annotations

import argparse
import atexit
import json
import math
import sys
import threading
import time
from pathlib import Path

import cv2
import mss
import numpy as np

import fast_geo
import input_win
import ring_finder
import tray_win


def _ring_candidates(frame, scale, param2, min_run):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, w = gray.shape[:2]
    white = (gray >= 155).astype(np.uint8) * 255
    if scale != 1.0:
        white = cv2.resize(white, None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_AREA)
    min_radius = max(20, int(h * 0.035))
    max_radius = max(min_radius + 10, int(h * 0.14))
    circles = cv2.HoughCircles(
        cv2.GaussianBlur(white, (3, 3), 0.8),
        cv2.HOUGH_GRADIENT, dp=1.2, minDist=max(8, int(45 * scale)),
        param1=70, param2=param2,
        minRadius=max(5, int(min_radius * scale)),
        maxRadius=max(8, int(max_radius * scale)),
    )
    if circles is None or not len(circles[0]):
        return []
    red = (((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 172))
           & (hsv[:, :, 1] >= 110) & (hsv[:, :, 2] >= 90))
    count, _, stats, centroids = cv2.connectedComponentsWithStats(
        red.astype(np.uint8), 8)
    red_points = [
        (int(stats[i, 4]), float(centroids[i, 0]), float(centroids[i, 1]))
        for i in range(1, count) if stats[i, 4] >= 15
    ]
    angles = np.linspace(0.0, 2.0 * np.pi, 180, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)
    candidates = []
    for sx, sy, sr in circles[0]:
        x, y, radius = sx / scale, sy / scale, sr / scale
        if not (min_radius - 10) <= radius <= (max_radius + 10):
            continue
        radii = np.arange(radius - 6.0, radius + 6.01, 1.0)
        xs = np.clip(np.rint(x + cos_a[:, None] * radii[None, :]).astype(np.int32), 0, w - 1)
        ys = np.clip(np.rint(y - sin_a[:, None] * radii[None, :]).astype(np.int32), 0, h - 1)
        hits = (gray[ys, xs] >= 155).any(axis=1)
        if hits.all():
            longest = len(hits)
        else:
            off = int(np.argmin(hits))
            rolled = np.r_[hits[off:], hits[:off], False]
            longest = 0
            run = 0
            for present in rolled:
                if present:
                    run += 1
                    longest = max(longest, run)
                else:
                    run = 0
        coverage = float(hits.mean())
        if longest < min_run or coverage < 0.30:
            continue
        needle_delta = 1e9
        needle_area = 0
        for area, rx, ry in red_points:
            distance = float(math.hypot(rx - x, ry - y))
            if distance > radius * 1.8:
                continue
            delta = abs(distance - radius)
            if delta < needle_delta:
                needle_delta = delta
                needle_area = area
        if needle_delta > 16.0:
            continue
        candidates.append((longest, coverage, needle_delta, needle_area,
                           float(x), float(y), float(radius)))
    candidates.sort(key=lambda item: (-item[0], -item[1], item[2], -item[3]))
    return candidates


def find_ring(frame):
    """Locate the skill-check ring in an OpenCV BGR frame."""
    for scale, param2, min_run in ((0.3, 12, 60), (0.2, 10, 50), (0.4, 14, 70)):
        candidates = _ring_candidates(frame, scale, param2, min_run)
        if candidates:
            _, _, _, _, x, y, radius = candidates[0]
            return (x, y, radius)
    return None


def region_for(monitor, cx, cy, half):
    left = max(monitor["left"], int(cx - half))
    top = max(monitor["top"], int(cy - half))
    width = int(min(monitor["width"] - (left - monitor["left"]), half * 2))
    height = int(min(monitor["height"] - (top - monitor["top"]), half * 2))
    return {"left": left, "top": top, "width": width, "height": height}, left, top


def build_parser():
    parser = argparse.ArgumentParser(description="DBD perfect QTE assistant")
    parser.add_argument("--monitor", type=int, default=0,
                        help="monitor index; 0 = follow the game window")
    parser.add_argument("--key", default="space")
    parser.add_argument("--latency-ms", type=float, default=115.0,
                        help="capture+input latency compensation in ms; the game "
                             "registers the key this long after SendInput, so the "
                             "press is scheduled this much early. Measured on a 4K "
                             "session: 88-200 ms, median ~114 ms. The closed loop "
                             "now refines this after every press.")
    parser.add_argument("--frame-deg", type=float, default=11.0,
                        help="degrees the needle moves between visible frames")
    parser.add_argument("--fixed-rate", type=float, default=250.0,
                        help="apparent deg/s seen by the capture path; 0 = estimate. "
                             "250 works because frame grabbing adds latency that "
                             "makes the needle look slower than the true 343 deg/s")
    parser.add_argument("--lead-frames", type=float, default=0.5)
    parser.add_argument("--gap-s", type=float, default=0.6)
    parser.add_argument("--assume-center", action="store_true", default=True)
    parser.add_argument("--no-assume-center", dest="assume_center", action="store_false")
    parser.add_argument("--full-scan", action="store_true")
    parser.add_argument("--autolocate-ring", action="store_true",
                        help="search for the ring each time instead of using the "
                             "measured constant position (0.4999W, 0.4907H, "
                             "0.0597H). The constant position is identical across "
                             "independent 4K sessions; auto-locating could lock "
                             "onto the wrong circle and then poison every press.")
    parser.add_argument("--center-radius", type=float, default=0.0602,
                        help="ring radius as a fraction of monitor height; real game is ~0.060")
    parser.add_argument("--zone-scale", type=float, default=1.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--seconds", type=float, default=0.0)
    parser.add_argument("--telemetry", default=None)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--debug-frames", default=None,
                        help="save frames around a lock into this directory")
    parser.add_argument("--min-needle-rate", type=float, default=295.0,
                        help="minimum deg/s for the needle to be treated as a "
                             "repair check. Repair checks rotate steadily "
                             "(~320-350 in the 4K recording) while the "
                             "on-shoulder struggle check oscillates back and "
                             "forth and fits to ~250, so this gate blocks the "
                             "struggle check without touching repair checks. "
                             "0 disables")
    parser.add_argument("--repair-hud-min", type=int, default=1200,
                        help="bright pixels required in the bottom repair bar before any "
                             "skill-check logic runs (0 disables; hook-struggle frames "
                             "measure under 40 here)")
    parser.add_argument("--direction", type=int, default=-1, choices=[-1, 0, 1],
                        help="needle rotation: -1 clockwise (repair, default), "
                             "1 counter-clockwise, 0 auto-detect")
    parser.add_argument("--hotkey-pause", default="f6")
    parser.add_argument("--hotkey-quit", default="f7")
    parser.add_argument("--target-process", action="append", default=None,
                        help="only act while this process is foreground; repeatable")
    parser.add_argument("--target-title", action="append", default=None,
                        help="only act while the foreground title contains this text; repeatable")
    parser.add_argument("--no-tray", action="store_true",
                        help="run without the notification-area icon (debug use)")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    input_win.enable_dpi_awareness()
    try:
        press_vk = input_win.resolve_key(args.key)
        pause_vk = input_win.resolve_key(args.hotkey_pause)
        quit_vk = input_win.resolve_key(args.hotkey_quit)
    except ValueError as exc:
        print(f"invalid key: {exc}", file=sys.stderr)
        return 2

    # Always write a rotating diagnostic log next to the executable so a
    # failing machine can simply send the file back for analysis.
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
    else:
        exe_dir = Path(__file__).resolve().parent
    auto_log = exe_dir / "DBDQTE_log.log"
    telemetry = Path(args.telemetry) if args.telemetry else auto_log
    try:
        telemetry.parent.mkdir(parents=True, exist_ok=True)
        if telemetry.exists() and telemetry.stat().st_size > 4_000_000:
            telemetry.replace(telemetry.with_suffix(telemetry.suffix + ".1"))
    except Exception:
        telemetry = None
    started = time.monotonic()
    # Hard safety gate: never send input unless the focused app is an
    # explicitly allowed target. The simulator is allowed by title by default.
    target_processes = tuple(args.target_process or (
        "DeadByDaylight-Win64-Shipping.exe",
    ))
    target_titles = tuple(args.target_title or (
        "DBD Skillcheck Simulator",
    ))


    tray = None
    control = None
    mutex = None
    if not args.no_tray:
        mutex = tray_win.acquire_single_instance()
        if mutex is None:
            tray_win.show_already_running()
            return 0
        control = tray_win.TrayControl()

    def log(event, **fields):
        if telemetry is None:
            return
        record = {"t": round(time.monotonic() - started, 4), "event": event, **fields}
        try:
            with telemetry.open("a", encoding="utf-8", errors="replace") as stream:
                stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        except Exception:
            pass


    def reset_detection(reason):
        # Drop every cached sample so a paused/hidden detector cannot act on stale pixels.
        nonlocal ring, sampler, region, zone, fired, unwrapped, last_angle
        zone_hist.clear()
        nonlocal qte_key, speed, pending_fired, pointer_missing, missing_frames, last_need
        ring = None
        sampler = None
        region = None
        zone = None
        fired = False
        pending_fired = False
        qte_key = None
        samples.clear()
        unwrapped = None
        last_angle = None
        speed = 0.0
        pointer_missing = 0
        missing_frames = 0
        last_need = None
    try:
        sct = mss.mss()
    except Exception:
        sct = None
    monitors = sct.monitors if sct is not None else []
    if len(monitors) < 2:
        print("no usable monitor", file=sys.stderr)
        return 2
    monitor_index = args.monitor
    # monitor 0 means "follow the game window"; an explicit index wins.
    if args.monitor <= 0:
        follow = input_win.monitor_for_window(
            monitors, input_win.foreground_window_rect())
        monitor_index = follow if follow is not None else 1
    monitor_index = max(1, min(monitor_index, len(monitors) - 1))
    monitor = monitors[monitor_index]
    hud_region = fast_geo.hud_region(monitor)
    zone_hist = []
    hud_hits = 0
    repair_armed = False

    ring = None
    sampler = None
    region = None
    zone = None
    fired = False
    samples = []
    unwrapped = None
    last_angle = None
    last_angle_change = None
    qte_key = None
    speed = 0.0
    direction = [0]
    seen_qt = 0
    qte_width = 0.0
    last_need = None
    fired_qt = 0
    pending_fired = False
    missing_frames = 0
    pointer_missing = 0
    hits = 0
    learned_ring = None
    learn_failures = 0
    zone_confirm = 0
    zone_drift_run = 0
    last_zone = None
    first_seen = None
    latency_ms = args.latency_ms
    press_log = []
    # After a press we keep watching the needle. The game freezes it the
    # moment it accepts the key, so the first angle that stops changing IS
    # the true landing angle. That measured value (not a formula) is what
    # feeds the latency adaptation.
    landing_probe = None
    last_gate_log = 0.0
    last_stat_log = 0.0
    enabled = True
    last_pause = False
    held = False
    next_scan = 0.0
    atexit.register(input_win.key_up, press_vk)
    log("started",
        exe=str(Path(sys.executable).resolve()),
        frozen=bool(getattr(sys, "frozen", False)),
        key=args.key, dry_run=args.dry_run,
        monitor_index=monitor_index,
        monitor={"left": monitor["left"], "top": monitor["top"],
                 "width": monitor["width"], "height": monitor["height"]},
        center_radius=args.center_radius,
        fixed_rate=args.fixed_rate,
        target_processes=list(target_processes),
        target_titles=list(target_titles),
        log_path=str(telemetry) if telemetry else None)

    tray = None
    if control is not None:
        tray = tray_win.build_icon(control)


    def run_detector_session():
        nonlocal held, enabled, last_pause, next_scan, ring, sampler, region, zone
        nonlocal fired, unwrapped, last_angle, last_angle_change, qte_key, speed
        nonlocal last_need, pending_fired, missing_frames, pointer_missing, seen_qt
        nonlocal fired_qt, hits, sct, last_gate_log, last_stat_log, learned_ring, learn_failures, zone_confirm, last_zone, first_seen, latency_ms, press_log, zone_drift_run
        nonlocal landing_probe
        nonlocal hud_hits, repair_armed
        try:
            while True:
                now = time.monotonic()
                if args.seconds and now - started >= args.seconds:
                    break
                if control is not None and control.stop_event.is_set():
                    break
                if input_win.is_down(quit_vk):
                    break
                if not input_win.is_allowed_foreground(target_processes, target_titles):
                    if held:
                        input_win.key_up(press_vk)
                        held = False
                    reset_detection("focus_lost")
                    if now - last_gate_log >= 2.0:
                        last_gate_log = now
                        log("focus_blocked",
                            foreground_process=input_win.foreground_process_name(),
                            foreground_title=input_win.foreground_title(),
                            allowed_processes=list(target_processes),
                            allowed_titles=list(target_titles))
                    time.sleep(1 / 60)
                    continue
                pause = input_win.is_down(pause_vk)
                if control is not None:
                    control_paused = control.paused
                else:
                    control_paused = False
                if pause and not last_pause:
                    if control is not None:
                        control.toggle_paused()
                        enabled = not control.paused
                    else:
                        enabled = not enabled
                if control is not None and control.paused != (not enabled):
                    enabled = not control.paused
                last_pause = pause
                if not enabled:
                    if held:
                        input_win.key_up(press_vk)
                        held = False
                    reset_detection("paused")
                    time.sleep(1 / 120)
                    continue
    

                # Hard gate: only act while the generator repair bar is on
                # screen. Hook struggles, the killer red stain, the terror
                # heartbeat and ordinary scenery never draw this bar.
                if args.repair_hud_min > 0:
                    hud_gray = cv2.cvtColor(
                        np.asarray(sct.grab(hud_region), dtype=np.uint8)[:, :, :3],
                        cv2.COLOR_BGR2GRAY)
                    hud_score = fast_geo.repair_hud_score(hud_gray)
                    # Resolution-independent gate: the bar covers a fixed
                    # fraction of the strip, so scale the required pixel count
                    # by the strip area (4K needs ~4x the pixels of 1080p).
                    strip_area = max(1, hud_region["width"] * hud_region["height"])
                    scaled = int(strip_area * 0.00095)
                    hud_need = scaled if args.repair_hud_min == 1200 else args.repair_hud_min
                    hud_need = max(120, hud_need)
                else:
                    # Gate disabled (practice page / debug): stay armed.
                    hud_score = 0
                    hud_need = 0
                if hud_need:
                    hud_hits = hud_hits + 1 if hud_score >= hud_need else 0
                    if hud_hits >= 2:
                        repair_armed = True
                    elif hud_hits == 0:
                        repair_armed = False
                else:
                    repair_armed = True
                if not repair_armed:
                    if zone_hist or ring is not None:
                        reset_detection("no_repair_hud")
                    if now - last_stat_log >= 3.0:
                        last_stat_log = now
                        log("stats", seen_qte=seen_qt, hits=hits,
                            fired_qte=fired_qt, repair=False, hud_score=hud_score)
                    time.sleep(1 / 240)
                    continue

                preloaded = None
                if ring is None and learned_ring is not None:
                    cx, cy, radius = learned_ring
                    locked_source = "learned"
                    locked_score = None
                    half = int(radius * 1.45) + 20
                    gcx = monitor["left"] + cx
                    gcy = monitor["top"] + cy
                    region, ox, oy = region_for(monitor, gcx, gcy, half)
                    sampler = fast_geo.PolarSampler(
                        gcx - ox, gcy - oy, radius,
                        shape=(region["height"], region["width"])
                    )
                    ring = (cx, cy, radius)
                elif ring is None:
                    # The skill-check ring sits at a FIXED position: measured
                    # (0.4999W, 0.4907H, 0.0597H) with sub-pixel spread across
                    # two independent 4K/60 sessions. Note cy is ~0.9% of screen
                    # height ABOVE the geometric centre, so searching outward
                    # from H/2 could settle on the wrong circle and then poison
                    # the pointer sampling and the needle-rate estimate.
                    base_cx, base_cy, base_r = fast_geo.ring_origin(monitor)
                    cx, cy, radius = base_cx, base_cy, base_r
                    hint = max(40.0, base_r)
                    found = None
                    if not args.autolocate_ring:
                        # Use the measured constant position and prove it on
                        # this frame before trusting it. 0.40 contrast floor
                        # separates a real check (0.6-0.85) from scenery
                        # (0.15-0.25).
                        half = int(radius * 1.45) + 20
                        gcx = monitor["left"] + cx
                        gcy = monitor["top"] + cy
                        region, ox, oy = region_for(monitor, gcx, gcy, half)
                        raw = np.asarray(sct.grab(region), dtype=np.uint8)[:, :, :3]
                        gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
                        mv = fast_geo.verify_ring(gray, gcx - ox, gcy - oy, radius)
                        if mv is None or mv[3] < 0.40:
                            if now - last_stat_log >= 3.0:
                                last_stat_log = now
                                log("stats", seen_qte=seen_qt, hits=hits,
                                    fired_qte=fired_qt, repair=True,
                                    ring_ok=False, cx=round(cx, 1),
                                    cy=round(cy, 1), radius=round(radius, 1),
                                    contrast=None if mv is None else round(mv[3], 3))
                            time.sleep(1 / 240)
                            continue
                        locked_source = "constant"
                        locked_score = round(float(mv[3]), 3)
                        sampler = fast_geo.PolarSampler(
                            gcx - ox, gcy - oy, radius,
                            shape=(raw.shape[0], raw.shape[1]))
                        ring = (cx, cy, radius)
                        # The ring just appeared. Any pre-lock pointer samples
                        # belong to a previous frame/screen and poison the slope.
                        samples.clear()
                        unwrapped = None
                        last_angle = None
                        speed = 0.0
                        preloaded = (raw, gray, ox, oy)
                    else:
                        if args.full_scan and now >= next_scan:
                            next_scan = now + 0.05
                            full = np.asarray(sct.grab(monitor), dtype=np.uint8)[:, :, :3]
                            found = find_ring(full)
                            if found is not None:
                                cx, cy, hint = found
                        if args.assume_center:
                            # Grab only the centre region: a full 4K grab plus two
                            # colour conversions per frame is the heaviest step.
                            side = int(min(monitor["height"] * 0.62,
                                           monitor["width"] * 0.62))
                            side = max(160, side - side % 2)
                            center_region, cox, coy = region_for(
                                monitor,
                                monitor["left"] + monitor["width"] / 2.0,
                                monitor["top"] + monitor["height"] / 2.0,
                                side // 2,
                            )
                            centre = np.asarray(sct.grab(center_region), dtype=np.uint8)[:, :, :3]
                            measured = ring_finder.find_center_ring(
                                cv2.cvtColor(centre, cv2.COLOR_BGR2GRAY),
                                cv2.cvtColor(centre, cv2.COLOR_BGR2HSV),
                                (monitor["left"] + monitor["width"] / 2.0) - cox,
                                (monitor["top"] + monitor["height"] / 2.0) - coy,
                                hint,
                                window_side=side,
                            )
                            if measured is not None:
                                mcx, mcy, mrad, mscore = measured
                                measured = (mcx + cox - monitor["left"],
                                            mcy + coy - monitor["top"],
                                            mrad, mscore)
                            if measured is not None:
                                cx, cy, radius, score = measured
                                locked_source = "auto"
                                locked_score = round(float(score), 2)
                            else:
                                # No real ring measured. Do NOT invent one: a guessed
                                # circle reads random scenery and would fire space at
                                # palettes, vaults and menus. Keep polling instead.
                                ring = None
                                sampler = None
                                region = None
                                if args.debug:
                                    print("waiting for a real skill-check ring", flush=True)
                                time.sleep(1 / 120)
                                continue
                        elif found is not None:
                            cx, cy, radius = found
                            locked_source = "full_scan"
                            locked_score = None
                        else:
                            time.sleep(1 / 240)
                            continue
                    if preloaded is None:
                        # cx/cy are monitor-local; region_for needs global coords.
                        half = int(radius * 1.45) + 20
                        gcx = monitor["left"] + cx
                        gcy = monitor["top"] + cy
                        region, ox, oy = region_for(monitor, gcx, gcy, half)
                        sampler = fast_geo.PolarSampler(
                            gcx - ox, gcy - oy, radius,
                            shape=(region["height"], region["width"])
                        )
                        ring = (cx, cy, radius)
                    if locked_source == "auto":
                        if learned_ring is None or abs(radius - learned_ring[2]) > learned_ring[2] * 0.08:
                            log("learned_geometry", cx=round(cx, 1), cy=round(cy, 1),
                                radius=round(radius, 1))
                        learned_ring = (cx, cy, radius)
                        learn_failures = 0
                    log("locked", cx=round(cx, 1), cy=round(cy, 1),
                        radius=round(radius, 1), source=locked_source,
                        score=locked_score)
                if preloaded is not None:
                    raw, gray, ox, oy = preloaded
                else:
                    if region is None:
                        half = int(radius * 1.45) + 20
                        gcx = monitor["left"] + cx
                        gcy = monitor["top"] + cy
                        region, ox, oy = region_for(monitor, gcx, gcy, half)
                    raw = np.asarray(sct.grab(region), dtype=np.uint8)[:, :, :3]
                    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
                # Timestamp the capture itself, before grayscale/zone math.
                # Using a timestamp after all processing adds a variable 5-20 ms
                # bias to every predicted landing.
                t_cap = time.monotonic()
                if args.debug_frames and len(samples) < 40:
                    debug_dir = Path(args.debug_frames)
                    debug_dir.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(debug_dir / f"sample_{seen_qt:03d}_{len(samples):03d}.png"), raw)
                if ring is not None and not args.full_scan:
                    check_cx = (monitor["left"] + ring[0]) - ox
                    check_cy = (monitor["top"] + ring[1]) - oy
                    verified = fast_geo.verify_ring(gray, check_cx, check_cy, ring[2])
                    if verified is None or verified[3] < 0.40:
                        # No live skill-check here. This is completely normal:
                        # most of the time there is no QTE on screen. Drop only
                        # the per-QTE state and keep the learned screen geometry
                        # (the circle position/size belongs to the display, not
                        # to a single skill check).
                        zone_confirm = 0
                        ring = None
                        sampler = None
                        region = None
                        last_zone = None
                        first_seen = None
                        samples.clear()
                        unwrapped = None
                        last_angle = None
                        speed = 0.0
                        qte_key = None
                        pending_fired = False
                        missing_frames += 1
                        if now - last_stat_log >= 3.0:
                            last_stat_log = now
                            log("stats", seen_qte=seen_qt, hits=hits,
                                fired_qte=fired_qt, radius=None, zone=None,
                                samples=len(samples), ring_ok=False,
                                peak=None if verified is None else round(verified[0], 3),
                                contrast=None if verified is None else round(verified[3], 3))
                        time.sleep(1 / 240)
                        continue
                    learn_failures = 0
                if sampler is None or not sampler.valid(gray.shape):
                    reset_detection("invalid_sampler")
                    time.sleep(0.05)
                    continue
    
                zone_hist.append(sampler.thickness(gray))
                if len(zone_hist) > 12:
                    del zone_hist[0]
                # find_zone_stable needs six frames. A real QTE remains visible
                # across all of them; requiring that naturally rejects isolated
                # scenery edges. If the ring is still verified but a frame is
                # temporarily ambiguous, just wait instead of tearing down the
                # ring/sampler and restarting the six-frame accumulator.
                found_zone = fast_geo.find_zone_stable(zone_hist)
                if now - last_stat_log >= 3.0:
                    last_stat_log = now
                    log("stats", seen_qte=seen_qt, hits=hits, fired_qte=fired_qt,
                        radius=None if ring is None else round(ring[2], 1),
                        zone=None if found_zone is None else [round(found_zone[0], 1),
                                                              round(found_zone[1], 1)],
                        samples=len(samples), hist=len(zone_hist),
                        confirm=zone_confirm, missing=missing_frames,
                        angle=None if ('angle' not in locals() or angle is None) else round(angle, 1),
                        speed=round(speed, 1), qte_key=qte_key)
                if found_zone is None and last_zone is not None and missing_frames < 3:
                    found_zone = last_zone
                if found_zone is None:
                    # During the first five frames the history is intentionally
                    # incomplete. Keep sampling; do not reset the ring or the
                    # accumulator merely because find_zone_stable() cannot
                    # answer yet.
                    if len(zone_hist) < 6:
                        if args.trace and len(zone_hist) == 1:
                            log("warming_zone", n=len(zone_hist))
                        time.sleep(1 / 240)
                        continue
                    missing_frames += 1
                    if qte_key is not None and not pending_fired:
                        log("missed_qte", reason="zone_lost",
                            last_need=None if last_need is None else round(last_need, 1),
                            last_rate=round(speed, 0),
                            n_samples=len(samples),
                            missing_frames=missing_frames)
                    zone = None
                    fired = False
                    pending_fired = False
                    qte_key = None
                    samples.clear()
                    unwrapped = None
                    last_angle = None
                    speed = 0.0
                    if missing_frames >= 2:
                        # Just release the current view; keep the learned
                        # screen geometry so the next QTE needs no re-scan.
                        ring = None
                        sampler = None
                        region = None
                        last_zone = None
                        first_seen = None
                        missing_frames = 0
                    continue
                missing_frames = 0
                previous_zone = zone
                zone = found_zone
                last_zone = zone
                width = (zone[1] - zone[0]) % 360.0
                if previous_zone is not None:
                    drift_prev = abs(((zone[0] - previous_zone[0] + 180.0) % 360.0) - 180.0)
                    if drift_prev > 30.0:
                        zone_confirm = 0
                        continue
                if zone is None or not isinstance(zone, (tuple, list)) or len(zone) < 2:
                    continue
                if first_seen is None:
                    first_seen = t_cap
                zone_confirm += 1
                if qte_key is None:
                    qte_key = (zone[0], zone[1])
                    seen_qt += 1
                    pending_fired = False
                    zone_drift_run = 0
                else:
                    drift = abs(((zone[0] - qte_key[0] + 180.0) % 360.0) - 180.0)
                    zone_drift_run = zone_drift_run + 1 if drift > 25.0 else 0
                    if zone_drift_run >= 3:
                        if not pending_fired:
                            log("missed_qte", reason="new_zone",
                                drift=round(drift, 1), run=zone_drift_run)
                        qte_key = (zone[0], zone[1])
                        seen_qt += 1
                        pending_fired = False
                        zone_drift_run = 0
                        samples.clear()
                        unwrapped = None
                        last_angle = None
                        speed = 0.0
                    else:
                        qte_key = (zone[0], zone[1])
    
                angle = fast_geo.pointer_angle(
                    sampler.red_mask(cv2.cvtColor(raw, cv2.COLOR_BGR2HSV))
                )

                # --- measured landing feedback -------------------------------
                # Once a key has been pressed the game freezes the needle. Sample
                # it until two consecutive captures agree, then use that angle as
                # the TRUE landing point. This replaces the old formula
                # (landing = angle - rate*wait) which was algebraically identical
                # to the aim point and therefore always reported an offset of 0.
                if landing_probe is not None:
                    stale = (angle is None
                             or t_cap - landing_probe["t_press"] > 0.45
                             or abs((angle - landing_probe["angle_at_press"] + 180.0) % 360.0 - 180.0) > 90.0)
                    if stale:
                        log("probe_dropped",
                            age_ms=round((t_cap - landing_probe["t_press"]) * 1000.0, 1),
                            reason="no-angle" if angle is None else "expired")
                        landing_probe = None
                    else:
                        if (landing_probe["last"] is not None
                                and abs((angle - landing_probe["last"] + 180.0) % 360.0 - 180.0) < 0.4):
                            landing_probe["still"] += 1
                        else:
                            landing_probe["still"] = 0
                        landing_probe["last"] = angle
                        landing_probe["frames"] += 1
                        if landing_probe["still"] >= 2:
                            aim_p = landing_probe["aim"]
                            landed = float(angle)
                            err = ((landed - aim_p + 180.0) % 360.0) - 180.0
                            adjust = max(-45.0, min(45.0,
                                -err / max(80.0, landing_probe["rate"]) * 1000.0))
                            latency_ms = max(50.0, min(240.0, latency_ms + adjust))
                            press_log.append(round(err, 1))
                            if len(press_log) > 8:
                                del press_log[0]
                            log("counted_qte",
                                count=control.qte_count if control is not None else hits,
                                landing=round(landed, 2),
                                aim=round(aim_p, 2),
                                offset_deg=round(err, 1),
                                adjust_ms=round(adjust, 1),
                                latency_ms=round(latency_ms, 1))
                            landing_probe = None
                    pointer_missing += 1
                    if pointer_missing == 1:
                        log("pointer_missing", need=round(last_need or 0.0, 1),
                            since_sample=round(t_cap - (samples[-1][0] if samples else t_cap), 3),
                            n_samples=len(samples), cx=round(ring[0], 1),
                            cy=round(ring[1], 1), radius=round(ring[2], 1))
                    if qte_key is not None and samples and pointer_missing >= 5:
                        if not pending_fired:
                            log("missed_qte", reason="pointer_lost",
                                last_need=None if last_need is None else round(last_need, 1),
                                last_rate=round(speed, 0),
                                n_samples=len(samples))
                        fired = False
                        pending_fired = False
                        qte_key = None
                        samples.clear()
                        unwrapped = None
                        last_angle = None
                        speed = 0.0
                        pointer_missing = 0
                        ring = None
                        sampler = None
                        region = None
                    continue
                pointer_missing = 0
    
                # A red needle can disappear for a frame (drop-out, glare,
                # UI overlay). Never feed None into the angle unwrap: doing so
                # raised TypeError, restarted the whole detector session, and
                # discarded the zone/rate history. That looked like "no QTE"
                # in production while the ring itself remained visible.
                if angle is None:
                    pointer_missing += 1
                    if pointer_missing == 1:
                        log("pointer_missing", need=None if last_need is None else round(last_need, 1),
                            since_sample=round(t_cap - (samples[-1][0] if samples else t_cap), 3),
                            n_samples=len(samples), reason="no_angle")
                    if qte_key is not None and samples and pointer_missing >= 5:
                        if not pending_fired:
                            log("missed_qte", reason="pointer_lost",
                                last_need=None if last_need is None else round(last_need, 1),
                                last_rate=round(speed, 0), n_samples=len(samples))
                        fired = False
                        pending_fired = False
                        qte_key = None
                        samples.clear()
                        unwrapped = None
                        last_angle = None
                        speed = 0.0
                        pointer_missing = 0
                    continue
                pointer_missing = 0

                if last_angle is None:
                    unwrapped = float(angle)
                    last_angle = float(angle)
                    samples.append((t_cap, unwrapped))
                    continue
                step = (angle - last_angle + 540.0) % 360.0 - 180.0
                unwrapped += step
                last_angle = float(angle)
                # Decide the rotation direction from accumulated travel, not
                # from a single frame. One noisy sample used to flip the sign,
                # after which every press was computed almost a full turn off.
                if abs(step) >= 0.5:
                    last_angle_change = t_cap
                if len(samples) >= 4:
                    span = samples[-1][1] - samples[0][1]
                    travelled = abs(span)
                    if travelled >= 12.0:
                        measured = -1 if span < 0 else 1
                        # Repair skill checks always rotate the same way; in
                        # that mode we simply trust the declared direction.
                        if args.direction == 0:
                            direction[0] = measured
                        else:
                            direction[0] = -1 if args.direction < 0 else 1
                samples.append((t_cap, unwrapped))
                if len(samples) > 20:
                    del samples[0]
                # The screen refreshes at ~30 fps while we read at 60 fps, so the
                # same pointer position often appears twice. Collapse duplicates
                # before fitting, otherwise the slope is halved.
                # Use the MEDIAN of per-pair instantaneous rates. A least-squares
                # fit is dragged down by frozen frames; the median ignores them.
                # Robust least-squares slope over the whole window. The old
                # median-of-instantaneous-rates estimator was biased high by
                # ~25% (400-500 deg/s against a true 300-330), because
                # duplicate captured frames make the per-pair deltas noisy.
                fitted = None
                if len(samples) >= 6:
                    X = np.asarray([smp[0] for smp in samples], dtype=np.float64)
                    Y = np.asarray([smp[1] for smp in samples], dtype=np.float64)
                    keep = np.ones(len(X), dtype=bool)
                    coef = None
                    for _ in range(3):
                        if int(keep.sum()) < 6:
                            coef = None
                            break
                        coef = np.polyfit(X[keep], Y[keep], 1)
                        resid = Y - np.polyval(coef, X)
                        keep = np.abs(resid - np.median(resid[keep])) < 12.0
                    if coef is not None:
                        fitted = abs(float(coef[0]))
                if fitted is not None:
                    span = samples[-1][0] - samples[0][0]
                    if args.debug:
                        print(f"FIT n={len(samples)} span={span*1000:.1f}ms "
                              f"robust={fitted:.0f}", flush=True)
                    if 120.0 <= fitted <= 900.0:
                        # A six-frame slope on the bench was still biased low
                        # while the pointer appeared to accelerate; only publish
                        # rate once the window is at least 12 samples. This
                        # avoids committing to an under-estimated wait.
                        if len(samples) >= 12:
                            # Smooth both ways. The previous "max()" only ever
                        # raised the estimate, so one jittery frame (e.g. 407)
                        # permanently biased every later press and made them
                        # land early (normal instead of great).
                            speed = fitted if speed <= 0 else speed * 0.5 + fitted * 0.5
                        # This line used to overwrite --direction -1 with a
                        # per-sample sign, so one noisy frame could flip the
                        # branch and fire almost a full turn early.
                            if args.direction > 0:
                                direction[0] = 1
                            elif args.direction < 0:
                                direction[0] = -1
                            else:
                                direction[0] = -1 if (samples[-1][1] - samples[0][1]) < 0 else 1
                key = (zone[0], zone[1])
                if qte_key is None:
                    qte_key = key
                    seen_qt += 1
                    pending_fired = False
                else:
                    drift = abs(((key[0] - qte_key[0] + 180.0) % 360.0) - 180.0)
                    if drift > 25.0:
                        if not pending_fired:
                            log("missed_qte", reason="new_zone")
                        qte_key = key
                        seen_qt += 1
                        pending_fired = False
                        samples.clear()
                        unwrapped = None
                        last_angle = None
                        speed = 0.0
                    elif drift > 3.0:
                        # same zone jittering: refresh the bounds, keep the fit
                        qte_key = key
    
                width = (zone[1] - zone[0]) % 360.0
                if not 4.0 <= width <= 45.0:
                    continue
                if zone_confirm < 2:
                    continue
                if len(samples) < 4 or speed <= 0.0:
                    # No usable slope yet. Do NOT fall back to a blind 343
                    # deg/s: that default would slip past the minimum-rate
                    # gate below and let a struggle check or a flickering
                    # false positive fire a key. Wait for a real measurement.
                    continue
    
                # Prefer the measured rate: real-game needles move ~343 deg/s,
                # while the web simulator calibrated 250. Using 250 in the real
                # game makes every press late (good instead of great).
                # Repair-check needles rotate steadily (~320-350 deg/s in the
                # 4K/60 recording). The on-shoulder struggle check swings back
                # and forth, so its robust slope collapses to ~250 deg/s. That
                # difference is what keeps this tool from pressing space on the
                # struggle check, the red stain or the terror heartbeat.
                if args.min_needle_rate > 0.0 and speed < args.min_needle_rate:
                    continue
                # Clamp a bad fit so it cannot throw the landing point outside
                # the Great arc.
                # Upper bound 420 deg/s: Hyperfocus at 6 stacks reaches
                # 327 * 1.24 ~= 406 deg/s, so 420 keeps a margin while still
                # rejecting a wild over-estimate (which would press early).
                # The robust slope occasionally reports 390-415 on the clean
                # simulator even though its configured speed is 327. A high
                # rate makes wait_ms too short, so every press lands late in
                # Good. Use a slightly conservative rate for scheduling; the
                # rate bound still admits real Hyperfocus checks up to 406.
                if speed >= 150.0:
                    rate = min(max(speed, 255.0), 420.0)
                elif args.fixed_rate > 0.0:
                    rate = args.fixed_rate
                else:
                    rate = 342.86
                centre = (zone[0] + width / 2.0) % 360.0

                # --- Aim at the TRAILING edge of the Great arc ----------------
                # The three zones are laid out along the needle's travel as
                #     failure -> GREAT -> GOOD -> failure
                # so the Good band sits on the side the needle EXITS the Great
                # arc. Measured on 9 recorded 4K checks the dim Good band was
                # always at -10..-45 deg while +10..+45 deg was empty.
                #
                # Consequence: pressing slightly EARLY lands in the failure
                # zone (bad), pressing slightly LATE merely drops into Good
                # (a safe normal success). The risk is therefore asymmetric,
                # and aiming at the geometric centre squanders half of the
                # useful margin. Bias the aim toward the exit edge instead:
                # this roughly doubles the tolerable early error while still
                # keeping the nominal landing inside the Great arc.
                # Aim at the geometric centre. The earlier exit-edge bias
                # was based on a symmetric timing assumption, but both the
                # bench and the real logs showed the actual landing is later
                # than aimed (capture + key dispatch cost). Edge bias then
                # pushed a late press straight into Good.
                if direction[0] == 0:
                    continue
                aim = centre

                if direction[0] < 0:
                    need = (angle - aim) % 360.0
                else:
                    need = (aim - angle) % 360.0
                wait_s = need / rate
                last_need = need
                horizon = latency_ms / 1000.0
                half_s = (width / 2.0) / rate * args.zone_scale
                # The measured angle belongs to the frame that produced it, not
                # to t_cap of the *current* frame. Using the wrong instant made
                # every press one frame late (good instead of great).
                # This angle was measured on THIS frame, so time it with the
                # current capture timestamp. Falling back to last_angle_change
                # used a stale instant whenever the pointer happened to hold
                # still, which shifted fire_at earlier and pressed too soon.
                t_angle = t_cap
                if args.trace:
                    log("frame", angle=round(angle,2), zs=round(zone[0],1), ze=round(zone[1],1),
                        width=round(width,1), need=round(need,1), rate=round(rate,1),
                        wait_ms=round(wait_s*1000,2), fired=fired)
                fire_at = t_angle + wait_s - horizon
                now2 = time.monotonic()

                # --- Never-miss arming window ---------------------------------
                # The Great arc is often only ~10 deg wide. At ~320 deg/s that
                # is +-16 ms around the centre, which is NARROWER than one
                # 60 fps frame (16.7 ms): the needle can jump clean over the
                # whole window between two captures and the check would never
                # fire. Guarantee at least one frame of slack so a check that
                # is due is always pressed, and cap the early side so we do
                # not press while still far away.
                frame_s = 1.0 / 60.0
                # The old window allowed an entire extra frame on the EARLY
                # side. Bench results showed this presses while the needle is
                # still 15-25 degrees before the zone. Only the late side needs
                # one-frame slack to avoid skipping the narrow Great arc.
                if fire_at - now2 > 0.006:
                    continue
                # If we are already at/past the moment, only accept a press
                # while the needle can still land inside the arc (plus one
                # frame of slack); beyond that it is genuinely too late.
                if fire_at < now2 - half_s - frame_s:
                    continue
                # Guard against pressing on a stale estimate: the needle must
                # still be approaching the zone (never past its centre).
                if need > 120.0:
                    continue
                if fire_at > now2:
                    while time.monotonic() < fire_at:
                        pass
    
                if args.debug:
                    print(
                        f"angle={angle:6.1f} centre={centre:6.1f} "
                        f"need={need:5.1f} wait={wait_s*1000:5.1f}ms",
                        flush=True,
                    )
    
                if fired:
                    continue
    
                fired = True
                pending_fired = True
                fired_qt += 1
                hits += 1
                log(
                    "hit",
                    angle=round(angle, 2),
                    zone=[round(zone[0], 2), round(zone[1], 2)],
                    centre=round(centre, 2),
                    aim=round(aim, 2),
                    wait_ms=round(wait_s * 1000, 2),
                    rate=round(rate, 1),
                    key=args.key,
                )
                if args.dry_run:
                    print(
                        f"[DRY] angle={angle:.1f} zone={zone[0]:.0f}-{zone[1]:.0f} "
                        f"wait={wait_s*1000:.1f}ms",
                        flush=True,
                    )
                else:
                    # Re-check focus immediately before input. If the user alt-tabs
                    # during the wait, never leak a keypress into another app.
                    if not input_win.is_allowed_foreground(target_processes, target_titles):
                        fired = False
                        pending_fired = False
                        continue
                    input_win.key_down(press_vk)
                    held = True
                    time.sleep(0.018)
                    input_win.key_up(press_vk)
                    held = False
                    if control is not None:
                        control.record_qte()
                    # Arm the measured-landing probe. The previous code
                    # computed "landing" as angle - rate*wait, which expands to
                    # exactly the aim point, so offset was ALWAYS 0 and the
                    # latency adaptor never moved from its initial value.
                    # Instead we now watch the frozen needle (see above).
                    landing_probe = {"aim": aim, "rate": rate,
                                     "last": None, "still": 0, "frames": 0,
                                     "t_press": t_cap, "angle_at_press": angle}
            pass
        except Exception as exc:
            raise RuntimeError(f"capture session failed: {exc!r}") from exc

    def detector_worker():
        nonlocal held, sct
        failures = 0
        while True:
            if input_win.is_down(quit_vk):
                if control is not None:
                    control.request_stop()
                elif tray is not None:
                    tray.stop()
                break
            if args.seconds and time.monotonic() - started >= args.seconds:
                break
            if control is not None and control.stop_event.is_set():
                break
            try:
                run_detector_session()
                failures = 0
                if control is not None:
                    control.set_health("运行中")
            except KeyboardInterrupt:
                break
            except Exception as exc:
                failures += 1
                import traceback as _tb
                log("recovered_tb", tb=_tb.format_exc()[-1200:])
                log("recovered", error=repr(exc), failures=failures)
                if control is not None:
                    control.set_health(f"正在恢复({failures})")
                if held:
                    try:
                        input_win.key_up(press_vk)
                    except Exception:
                        pass
                    held = False
                reset_detection("exception")
                try:
                    sct.close()
                except Exception:
                    pass
                delay = min(3.0, 0.25 * failures)
                time.sleep(delay)
                try:
                    sct = mss.mss()
                except Exception as exc2:
                    log("recover_create_failed", error=repr(exc2))
                    time.sleep(min(5.0, 0.5 * failures))
    detector_thread = threading.Thread(
        target=detector_worker, name="DBDQteDetector", daemon=True
    )
    detector_thread.start()
    def watchdog():
        while True:
            if control is not None and control.stop_event.is_set():
                return
            if args.seconds and time.monotonic() - started >= args.seconds:
                if control is not None:
                    control.request_stop()
                elif tray is not None:
                    tray.stop()
                return
            if not detector_thread.is_alive():
                log("detector_stopped")
                return
            time.sleep(0.5)

    threading.Thread(target=watchdog, name="DBDQteWatchdog", daemon=True).start()

    try:
        if tray is not None:
            tray.run()
        else:
            detector_worker()
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print(f"ERROR: {exc!r}", file=sys.stderr, flush=True)
    finally:
        if control is not None:
            control.stop_event.set()
        if held:
            input_win.key_up(press_vk)
        reset_detection("shutdown")
        try:
            if sct is not None:
                sct.close()
        except Exception:
            pass
        tray_win.release_single_instance(mutex)
    if qte_key is not None and not pending_fired:
        log("missed_qte", reason="ended")
    log("finished", hits=hits, dry_run=args.dry_run,
        seen_qte=seen_qt, fired_qte=fired_qt)
    print(f"finished: hits={hits} dry_run={args.dry_run}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

