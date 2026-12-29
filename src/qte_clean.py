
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
import wiggle_logic

# Remember the real mss factory. Replay/regression harnesses replace
# mss.mss with a fake screen; --capture auto must respect that and stay on
# the injected screen instead of opening a DXGI duplicate.
_REAL_MSS_FACTORY = mss.mss


APP_VERSION = "v33"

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


# The in-game Great arc is a fixed 3% of the circle (10.8 deg) regardless of
# perks. Our pixel detector usually measures a narrower core (10-13 deg total),
# so verdict logging must not use that measured width or a late-but-fine
# landing gets reported as MISS even though the game scored it Great.
GAME_GREAT_HALF_DEG = 5.4
# Official Dead by Daylight percentages (3% Great / 13% or 15% Good).
# 360 * 0.03 = 10.8 deg Great, 360 * 0.13 = 46.8 deg Good (repair),
# 360 * 0.15 = 54.0 deg Good (healing).
GAME_GREAT_WIDTH_DEG = 10.8
GAME_REPAIR_GOOD_WIDTH_DEG = 46.8
GAME_HEAL_GOOD_WIDTH_DEG = 54.0
HOOK_STRUGGLE_MIN_DEG = 30.0
HOOK_STRUGGLE_MAX_DEG = 75.0

class _Clock:
    """Indirection for deterministic replay tests.

    Production uses the real monotonic clock and sleep. Tests may replace the
    module-level CLOCK with a virtual clock so the same detector loop can be
    driven from recorded frames without depending on wall-clock speed.
    """
    def monotonic(self):
        return time.monotonic()
    def sleep(self, seconds):
        time.sleep(seconds)

CLOCK = _Clock()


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
    parser.add_argument("--simulator", action="store_true",
                        help="accept thin practice-simulator rings (not the in-game "
                             "ring). The in-game path keeps its strict gates.")
    parser.add_argument("--no-tray", action="store_true",
                        help="run without the notification-area icon (debug use)")
    parser.add_argument("--rapid-qte", choices=["auto", "on", "off"], default="auto",
                        help="Merciless Storm style back-to-back checks. auto "
                             "enables the short re-arm path when a new zone "
                             "appears at least 15 deg away from the previous one "
                             "and the prior check was already pressed.")
    parser.add_argument("--rapid-gap-s", type=float, default=0.28,
                        help="minimum gap between back-to-back checks")
    parser.add_argument("--diag", nargs="?", const="", default=None,
                        metavar="DIR",
                        help="diagnostic mode: when the repair HUD is armed but "
                             "the ring gate fails, dump the exact crop the "
                             "detector saw plus a JSON sidecar with the ring "
                             "geometry. Writes only to the given directory "
                             "(default: <exe dir>/qte_diag). Never sends "
                             "anything anywhere. Capped and rate-limited.")
    parser.add_argument("--diag-max", type=int, default=40,
                        help="maximum frames the diagnostic mode will save")
    parser.add_argument("--capture", choices=["auto", "dxgi", "mss"], default="auto",
                        help="screen capture backend. auto: use dxcam (DXGI "
                             "Desktop Duplication, SDR frame + real present "
                             "timestamp, ~1 ms/grab) when available, else "
                             "fall back to mss (GDI BitBlt).")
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
    started = CLOCK.monotonic()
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
        control = tray_win.TrayControl(version=APP_VERSION)

    def log(event, **fields):
        if telemetry is None:
            return
        record = {"t": round(CLOCK.monotonic() - started, 4), "event": event, **fields}
        try:
            with telemetry.open("a", encoding="utf-8", errors="replace") as stream:
                stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Diagnostic frame dumping (--diag).
    #
    # Purpose: the one thing we have never been able to see is *what the
    # detector actually captured* on the failing machine. v29d/v29e tried to
    # answer this by running a full find_ring_local search on every armed
    # frame (0.8 s each) and only saving frames where that search found a
    # candidate -- i.e. it could only save frames where the suspicious
    # component agreed there was a ring. That is circular.
    #
    # This version saves the crop unconditionally whenever the HUD is armed
    # and the ring gate rejected the frame, so the dump is unbiased, and it
    # writes a JSON sidecar with the exact geometry and verdict numbers so
    # the frame can be re-analysed offline without guessing.
    # ------------------------------------------------------------------
    diag_dir = None
    diag_state = {"saved": 0, "last_at": -1e9, "armed_frames": 0}
    if args.diag is not None:
        diag_dir = Path(args.diag) if args.diag else (exe_dir / "qte_diag")
        try:
            diag_dir.mkdir(parents=True, exist_ok=True)
            log("diag_enabled", dir=str(diag_dir), max=args.diag_max)
        except Exception as exc:
            log("diag_dir_failed", dir=str(diag_dir), error=repr(exc))
            diag_dir = None

    def save_diag(raw_img, gray_img, tag, meta):
        """Persist one crop plus a sidecar so the frame can be replayed later."""
        if diag_dir is None or raw_img is None or gray_img is None:
            return
        if diag_state["saved"] >= args.diag_max:
            return
        try:
            code = diag_state["saved"]
            stem = "diag_%03d_%s" % (code, tag)
            png = diag_dir / (stem + ".png")
            cv2.imwrite(str(png), raw_img)
            # Also store the exact grayscale the gate saw, so a later replay
            # does not have to re-derive it (BGR->GRAY is lossless but the
            # capture path may change).
            np.save(str(diag_dir / (stem + ".npy")), gray_img)
            side = dict(meta)
            side.update({
                "tag": tag,
                "png": str(png),
                "crop_shape": list(gray_img.shape),
                "gray_mean": round(float(gray_img.mean()), 2),
                "gray_p99": round(float(np.percentile(gray_img, 99.0)), 2),
                "gray_max": int(gray_img.max()),
            })
            with (diag_dir / (stem + ".json")).open("w", encoding="utf-8") as fh:
                json.dump(side, fh, ensure_ascii=False, indent=2, default=str)
            log("diag_frame", code=code, tag=tag, path=str(png),
                gray_mean=side["gray_mean"], gray_p99=side["gray_p99"],
                peak=meta.get("peak"), contrast=meta.get("contrast"),
                ring_ok=meta.get("ring_ok"))
            diag_state["saved"] += 1
        except Exception as exc:
            log("diag_frame_failed", error=repr(exc))


    def reset_detection(reason):
        # Drop every cached sample so a paused/hidden detector cannot act on stale pixels.
        nonlocal ring, sampler, region, zone, fired, unwrapped, last_angle, qte_mode
        nonlocal wiggle_history, wiggle_great_history, wiggle_state, wiggle_state_at, wiggle_side, wiggle_last_shot, wiggle_last_dir
        nonlocal wiggle_fast_angles, wiggle_fast_last_shot, wiggle_fast_side, wiggle_fast_t0, wiggle_fast_last_abs
        qte_mode = "normal"
        wiggle_history.clear()
        wiggle_great_history.clear()
        wiggle_state = "idle"
        wiggle_state_at = 0.0
        wiggle_side = None
        wiggle_last_shot = None
        wiggle_last_dir = 0
        wiggle_angles.clear()
        wiggle_fast_angles.clear()
        wiggle_fast_last_shot = None
        wiggle_fast_side = None
        wiggle_fast_t0 = None
        wiggle_fast_last_abs = None
        zone_hist.clear()
        nonlocal qte_key, speed, last_zone_mem, last_zone_mem_at, pending_fired, pointer_missing, missing_frames, last_need, swept_deg, next_zone_changed, last_press_at, width_hist
        nonlocal struggle_hist
        nonlocal rapid_prev_centre, rapid_prev_at, rapid_run
        ring = None
        sampler = None
        region = None
        zone = None
        fired = False
        pending_fired = False
        qte_key = None
        width_hist.clear()
        samples.clear()
        unwrapped = None
        last_angle = None
        speed = 0.0
        swept_deg = 0.0
        pointer_missing = 0
        missing_frames = 0
        last_need = None
    capture_backend = "mss"
    sct = None
    _want_dxgi = args.capture == "dxgi" or (
        args.capture == "auto" and mss.mss is _REAL_MSS_FACTORY)
    try:
        if _want_dxgi:
            try:
                from dxgi_capture import DxgiCapture
                sct = DxgiCapture(target_fps=60)
                capture_backend = "dxgi"
            except Exception as _dx_exc:
                sct = None
                if args.capture == "dxgi":
                    print("dxgi capture unavailable: %r" % (_dx_exc,), file=sys.stderr)
                    return 2
        if sct is None:
            sct = mss.mss()
            capture_backend = "mss"
    except Exception:
        sct = None
        capture_backend = "mss"
    monitors = sct.monitors if sct is not None else []
    if len(monitors) < 2:
        print("no usable monitor", file=sys.stderr)
        return 2
    monitor_index = args.monitor
    monitor_reason = "explicit"
    # v27 monitor selection. Priority:
    #   1. explicit --monitor index (unchanged behaviour)
    #   2. the monitor that contains the game's own window (by process name;
    #      the assistant is usually launched from Explorer, so the foreground
    #      window is on the desktop monitor, not the game's monitor)
    #   3. the highest-resolution monitor (game machines run the 4K display;
    #      ties fall back to the foreground-follow logic)
    #   4. previous foreground-follow logic
    if args.monitor <= 0:
        game_rect = input_win.game_window_rect()
        if game_rect is not None:
            follow = input_win.monitor_for_window(monitors, game_rect)
            if follow is not None:
                monitor_index = follow
                monitor_reason = "game_window"
        if monitor_index <= 0:
            best = None
            for index in range(1, len(monitors)):
                mon = monitors[index]
                area = mon["width"] * mon["height"]
                if best is None or area > best[0]:
                    best = (area, index)
            if best is not None:
                monitor_index = best[1]
                monitor_reason = "highest_resolution"
        if monitor_index <= 0:
            follow = input_win.monitor_for_window(
                monitors, input_win.foreground_window_rect())
            if follow is not None:
                monitor_index = follow
                monitor_reason = "foreground_follow"
        if monitor_index <= 0:
            monitor_index = 1
            monitor_reason = "fallback_first"
    monitor_index = max(1, min(monitor_index, len(monitors) - 1))
    monitor = monitors[monitor_index]
    # v24: load the HUD label templates shipped next to the program. They
    # distinguish "repair/heal" from "wiggle"; any uncertainty defaults to
    # repair so the safety-critical path always wins.
    try:
        if getattr(sys, "frozen", False):
            _base = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
        else:
            _base = Path(__file__).resolve().parent
        fast_geo.set_label_templates(str(_base / "templates"))
        log("label_templates", path=str(_base / "templates"))
    except Exception as exc:
        log("label_templates_failed", error=repr(exc))
    log("monitor_selected", index=monitor_index,
        width=monitor["width"], height=monitor["height"],
        reason=monitor_reason)
    # v24: search a taller bottom strip and take the best horizontal band.
    # The recorded 4K layout scores ~2750 in the fixed strip, but the failing
    # live 4K session scored 0 most of the time with isolated 957 peaks, which
    # means the bar was outside the fixed region.
    hud_region = fast_geo.hud_region(monitor)
    hud_search_region = {
        "left": monitor["left"] + int(monitor["width"] * 0.18),
        "top": monitor["top"] + int(monitor["height"] * 0.72),
        "width": max(8, int(monitor["width"] * 0.64)),
        "height": max(8, int(monitor["height"] * 0.20)),
    }
    zone_hist = []
    struggle_hist = []
    hud_hits = 0
    hud_last_seen = 0.0
    hud_label = "repair"
    # The bottom HUD strip is a 2458x432 crop on 4K. Grabbing plus grading it
    # every single frame costs ~3 ms, and the armed state already holds for
    # 0.35 s, so refreshing it every 4th frame is plenty. v28 broke this by
    # advancing the counter twice and testing an unreachable modulo; keep the
    # counter strictly single-increment and test `% 4 == 1`.
    hud_tick = 0
    hud_score = 0
    hud_need = 0
    ring_miss = 0
    # Local ring recalibration costs ~0.9 s per attempt with the old search
    # box, which is longer than an entire skill check. Rate-limit it so a
    # stubborn miss can never stall the detector for more than one narrow
    # attempt every few seconds.
    ring_cal_at = 0.0
    ring_ok_since = 0.0
    repair_armed = False
    # "normal" is the existing repair/medical Great checker. "struggle" is
    # the hook-struggle path (wide white arc, no Great/Good distinction).
    qte_mode = "normal"
    wiggle_history = []
    wiggle_great_history = []
    wiggle_state = "idle"
    wiggle_state_at = 0.0
    wiggle_side = None
    wiggle_successes = 0
    wiggle_last_dir = 0
    # Last actual SPACE event for the continuous Wiggle checks. It is kept
    # separate from the single-shot qte_key/fired state.
    wiggle_last_shot = None
    wiggle_angles = []
    wiggle_fast_angles = []
    wiggle_fast_last_shot = None
    wiggle_fast_side = None
    wiggle_fast_t0 = None
    wiggle_fast_last_abs = None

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
    # Remember the most recently handled zone for a short while, so a
    # transient detector reset (pointer dropout / one bad ring frame) does
    # not re-count the SAME physical skill check as a brand-new one.
    last_zone_mem = None
    last_zone_mem_at = 0.0
    speed = 0.0
    swept_deg = 0.0
    next_zone_changed = False
    width_hist = []
    last_press_at = None
    # Rapid/Merciless Storm state: when the game replaces a consumed zone
    # with a new one at least 15 deg away inside a short interval, re-arm
    # immediately instead of waiting for the 5-frame drift debounce.
    rapid_prev_centre = None
    rapid_prev_at = 0.0
    rapid_run = 0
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
    bias_dir = 0          # last direction of systematic landing error
    bias_run = 0          # consecutive presses biased that way
    over_dir = 0          # direction of the last latency move
    far_bias_dir = 0      # direction of persistent >15deg errors
    far_bias_run = 0      # how many in a row
    _far_override = False
    over_run = 0          # how many moves went that same way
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
    log("started", version=APP_VERSION,
        exe=str(Path(sys.executable).resolve()),
        frozen=bool(getattr(sys, "frozen", False)),
        key=args.key, dry_run=args.dry_run,
        capture=capture_backend, capture_requested=args.capture,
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

    # Percentile cache for fast_geo.hsv_bright(). One for the repair/struggle
    # path and one for the Wiggle path: they see different crops, so sharing a
    # cache would make each one recompute on every call.
    hsv_cache = [0.0, 0.0, 0]
    wiggle_hsv_cache = [0.0, 0.0, 0]


    def handle_wiggle(dual, t_cap, now_mono, frame_raw, wiggle_sampler):
        """Run the carried-survivor Wiggle state machine.

        Wiggle is continuous: one physical skill check ends when the game
        freezes/reverses the pointer immediately after a successful press.
        It must not reuse the one-shot qte_key/fired lock used by repairs.
        """
        nonlocal wiggle_state, wiggle_state_at, wiggle_side, wiggle_successes
        nonlocal wiggle_last_dir, wiggle_last_shot, wiggle_angles, last_press_at, hits, fired_qt
        if wiggle_sampler is None or frame_raw is None:
            return
        # Yellow / red success-failure rings are feedback, not a live target.
        # Never press on them: the check has already been consumed.
        # hsv_bright() keeps the needle and the feedback colours detectable on
        # a dim capture; a plain BGR2HSV left both masks empty.
        hsv_now = fast_geo.hsv_bright(frame_raw, cache=wiggle_hsv_cache)
        feedback = fast_geo.feedback_state(hsv_now, wiggle_sampler)
        if feedback is not None:
            if feedback == "failure" and wiggle_state != "blocked":
                log("wiggle_failure_feedback")
            wiggle_state = "blocked"
            wiggle_state_at = t_cap
            return
        if wiggle_state == "blocked":
            # White ring restored: allow the next physical check again.
            wiggle_state = "armed"
            wiggle_state_at = t_cap
        angle = fast_geo.pointer_angle(
            wiggle_sampler.red_mask(cv2.cvtColor(frame_raw, cv2.COLOR_BGR2HSV)))
        if angle is None:
            if wiggle_state == "shot" and wiggle_last_shot is not None:
                if t_cap - wiggle_last_shot["at"] >= 0.35 and wiggle_state == "shot":
                    # A missing pointer after a press is expected when the game
                    # briefly swaps/fades the overlay. Do not shoot again.
                    wiggle_last_shot["settled"] = True
            return

        if wiggle_angles and abs((angle - wiggle_angles[-1][0] + 180.0) % 360.0 - 180.0) < 180.0:
            step = (angle - wiggle_angles[-1][0] + 540.0) % 360.0 - 180.0
            unwrapped = wiggle_angles[-1][1] + step
        else:
            unwrapped = float(angle)
        wiggle_angles.append((float(angle), float(unwrapped)))
        if len(wiggle_angles) > 20:
            del wiggle_angles[0]

        # The real direction comes from the last few samples. Never hard-code
        # clockwise here: the pointer reverses after a successful check.
        direction_now = 0
        if len(wiggle_angles) >= 4:
            span = wiggle_angles[-1][1] - wiggle_angles[0][1]
            if abs(span) >= 12.0:
                direction_now = -1 if span < 0 else 1
                wiggle_last_dir = direction_now
        if direction_now == 0:
            direction_now = wiggle_last_dir

        # Red is failure feedback, never a success zone. If the whole Good
        # band turns red, wait for the normal white/blue frame again.
        red = wiggle_sampler.red_mask(hsv_now)
        red_ratio = float(red.sum()) / max(1.0, float(red.size))
        # The pointer itself is red, so use angular coverage away from pointer.
        red_bins = red.sum(axis=1) > 0
        red_cover = float(red_bins.mean())
        if red_cover > 0.55 and wiggle_state != "shot":
            if wiggle_state != "blocked":
                log("wiggle_failure_feedback")
            wiggle_state = "blocked"
            wiggle_state_at = t_cap
            return

        if wiggle_state == "shot":
            # Wait for the successful press to reverse the pointer or for the
            # check to be replaced. After a reversal, arm the opposite band.
            if wiggle_last_shot is not None:
                base_dir = wiggle_last_shot.get("dir", 0)
                if direction_now != 0 and base_dir != 0 and direction_now != base_dir:
                    wiggle_successes += 1
                    wiggle_state = "armed"
                    wiggle_state_at = t_cap
                    wiggle_last_shot["settled"] = True
                    wiggle_side = None
                    log("wiggle_success", successes=wiggle_successes,
                        direction=direction_now)
                elif t_cap - wiggle_last_shot["at"] > 0.35:
                    # Re-arm after the minimum press interval when the dual
                    # bands are still present. Real reversals still take
                    # precedence above.
                    wiggle_state = "armed"
                    wiggle_state_at = t_cap
                    wiggle_side = None
            return

        if t_cap - wiggle_state_at < 0.06:
            return

        # Select the nearest upcoming band on each side. Good is the outer
        # success window; Great is the solid bright core when available.
        bands = []
        for side, good, great in zip(("right", "left"), dual["good"], dual["great"]):
            if good is None:
                continue
            gs, ge = good
            gw = (ge - gs) % 360.0
            gc = (gs + gw / 2.0) % 360.0
            if great is not None:
                rs, re_ = great
                rw = (re_ - rs) % 360.0
                rc = (rs + rw / 2.0) % 360.0
                aim = rc
            else:
                rc = None
                rw = 0.0
                aim = gc
            if direction_now < 0:
                ahead = (angle - aim) % 360.0
            else:
                ahead = (aim - angle) % 360.0
            bands.append((ahead, side, aim, gc, gw, rc, rw))
        if not bands:
            return
        # Avoid firing in the faint outline if a bright Great core exists.
        # Prefer Great when it is stable, otherwise Good centre.
        bands.sort(key=lambda b: b[0])
        ahead, side, aim, gc, gw, rc, rw = bands[0]
        # The success bands are shorter than the no-success arc. Only act when
        # the next band is reachable on this frame; otherwise keep tracking.
        if ahead > 150.0:
            return
        if wiggle_state == "blocked":
            if t_cap - wiggle_state_at < 0.18:
                return
            wiggle_state = "armed"
            wiggle_state_at = t_cap
            wiggle_side = None
            return
        if wiggle_state != "armed" and wiggle_state != "rearm":
            wiggle_state = "armed"
            wiggle_state_at = t_cap
        # Use the same capture/input latency model as the main loop. The
        # indicator is a continuation of the same skill check, not a new wide
        # hook-struggle arc, so keep the real latency rather than a fake rate.
        rate = 327.0
        wait_s = ahead / rate
        if wait_s > 0.18:
            return
        # Fire only while the pointer is inside the Good band or exactly at
        # its centre. This is the same safety rule as the recording analysis.
        inside = (ahead <= max(8.0, gw / 2.0)) if rc is None else (ahead <= max(8.0, rw / 2.0))
        if not inside:
            return
        if wiggle_last_shot is not None and (t_cap - wiggle_last_shot["at"]) < 0.35:
            return
        if input_win.is_allowed_foreground(target_processes, target_titles) is False:
            return
        # Stamp before the key event, exactly as the single-shot path does.
        last_press_at = CLOCK.monotonic()
        wiggle_state = "shot"
        wiggle_state_at = t_cap
        wiggle_side = side
        wiggle_last_shot = {"at": t_cap, "dir": direction_now,
                            "side": side, "aim": aim, "angle": angle,
                            "settled": False}
        hits += 1
        fired_qt += 1
        log("hit", mode="wiggle", side=side, angle=round(angle, 2),
            aim=round(aim, 2), good=[round(gc, 1), round(gw, 1)],
            great=None if rc is None else [round(rc, 1), round(rw, 1)],
            direction=direction_now, key=args.key)
        if args.dry_run:
            print("DRY wiggle", side, round(angle, 1), round(aim, 1), flush=True)
        else:
            input_win.key_down(press_vk)
            held = True
            CLOCK.sleep(0.018)
            input_win.key_up(press_vk)
            held = False
            last_press_at = CLOCK.monotonic()
            if control is not None:
                control.record_qte()

    def run_detector_session():
        nonlocal held, enabled, last_pause, next_scan, ring, sampler, region, zone
        nonlocal fired, unwrapped, last_angle, last_angle_change, qte_key, speed, last_zone_mem, last_zone_mem_at, swept_deg, next_zone_changed, last_press_at
        nonlocal struggle_hist
        nonlocal rapid_prev_centre, rapid_prev_at, rapid_run
        nonlocal last_need, pending_fired, missing_frames, pointer_missing, seen_qt
        nonlocal fired_qt, hits, sct, last_gate_log, last_stat_log, learned_ring, learn_failures, zone_confirm, last_zone, first_seen, latency_ms, press_log, bias_dir, bias_run, over_dir, over_run, far_bias_dir, far_bias_run, _far_override, zone_drift_run
        nonlocal landing_probe
        nonlocal hud_hits, hud_last_seen, hud_label, ring_miss, repair_armed, qte_mode, width_hist
        nonlocal hud_tick, hud_score, hud_need, ring_cal_at, ring_ok_since
        nonlocal wiggle_history, wiggle_great_history, wiggle_state, wiggle_state_at, wiggle_side, wiggle_successes, wiggle_last_dir, wiggle_last_shot, wiggle_angles
        nonlocal wiggle_fast_angles, wiggle_fast_last_shot, wiggle_fast_side, wiggle_fast_t0, wiggle_fast_last_abs
        try:
            while True:
                now = CLOCK.monotonic()
                # Per-iteration capture state. The lock/search branch below may
                # replace these with a preloaded centre crop.
                preloaded = None
                raw = None
                gray = None
                ox = oy = 0
                t_cap = now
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
                    CLOCK.sleep(1 / 60)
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
                    CLOCK.sleep(1 / 120)
                    continue
    

                # The bottom repair bar arms the normal repair/medical path.
                # Its absence does NOT disarm hook-struggle detection: those
                # checks have no such bar. The wide-arc branch below remains
                # the only path allowed when repair_armed is false.
                #
                # The strip is graded every 4th frame only (see hud_tick note
                # above). Between refreshes the previous score/label is reused,
                # and the 0.35 s hold keeps the armed state stable.
                if args.repair_hud_min > 0:
                    hud_tick += 1
                    if hud_tick % 4 == 1:
                        _hud_grab = getattr(sct, "grab_latest", sct.grab)
                        hud_gray = cv2.cvtColor(
                            np.asarray(_hud_grab(hud_search_region), dtype=np.uint8)[:, :, :3],
                            cv2.COLOR_BGR2GRAY)
                        hud_score = fast_geo.repair_hud_score_robust(hud_gray)
                        # Only an explicit wiggle label may hand priority to the
                        # carried-survivor path. Everything else (repair, healing,
                        # unknown, low-confidence) stays on the repair path.
                        hud_label = fast_geo.hud_action_label(hud_gray)
                    # Resolution-independent gate: the bar covers a fixed
                    # fraction of the strip, so scale the required pixel count
                    # by the strip area (4K needs ~4x the pixels of 1080p).
                    strip_area = max(1, hud_search_region["width"] * hud_search_region["height"])
                    scaled = int(strip_area * 0.00012)
                    hud_need = scaled if args.repair_hud_min == 1200 else args.repair_hud_min
                    hud_need = max(40, hud_need)
                else:
                    # Gate disabled (practice page / debug): stay armed.
                    hud_score = 0
                    hud_need = 0
                if hud_need:
                    # One qualifying frame is enough to arm; the HUD is
                    # semi-transparent and its bright pixels pulse frame to
                    # frame, so requiring consecutive hits silently disabled
                    # the whole detector on some 4K setups.
                    if hud_score >= hud_need:
                        hud_hits += 1
                        hud_last_seen = now
                        if not repair_armed:
                            log("hud_armed", hud_score=hud_score, hud_need=hud_need,
                                hits=hud_hits, label=hud_label)
                        repair_armed = True
                    elif repair_armed and (now - hud_last_seen) > 0.35:
                        # Hold the armed state for 0.35 s so a one-frame dim
                        # patch between captures does not disarm mid-check.
                        repair_armed = False
                        hud_hits = 0
                        log("hud_disarmed", hud_score=hud_score, hud_need=hud_need,
                            idle_s=round(now - hud_last_seen, 3))
                else:
                    # Gate disabled: preserve the old practice/debug behavior.
                    repair_armed = True
                # Do not bail out just because the bottom repair bar is
                # absent: hook-struggle checks have no such bar. The mode
                # decision below is strict: without repair_armed only the
                # dedicated wide-arc path is allowed to produce a zone.
                if not repair_armed and now - last_stat_log >= 3.0:
                    last_stat_log = now
                    log("stats", seen_qte=seen_qt, hits=hits,
                        fired_qte=fired_qt, repair=False, hud_score=hud_score,
                        mode=qte_mode)

                if preloaded is not None:
                    raw, gray, ox, oy = preloaded
                    t_cap = CLOCK.monotonic()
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
                    locked_source = "constant"
                    locked_score = None
                    if not args.autolocate_ring:
                        # Use the measured constant position and prove it on
                        # this frame before trusting it. 0.40 contrast floor
                        # separates a real check (0.6-0.85) from scenery
                        # (0.15-0.25).
                        # Grab a wider centre crop than the in-game ring needs.
                        # Third-party simulators draw the ring larger, and the
                        # auto-locate fallback has to be able to see that whole
                        # ring; with the old 1.45x crop the search window cut
                        # the ring off and nothing was ever locked.
                        half = int(max(radius * 1.45, radius * 2.2)) + 20
                        gcx = monitor["left"] + cx
                        gcy = monitor["top"] + cy
                        region, ox, oy = region_for(monitor, gcx, gcy, half)
                        raw = np.asarray(sct.grab(region), dtype=np.uint8)[:, :, :3]
                        gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
                        mv = fast_geo.verify_ring(gray, gcx - ox, gcy - oy, radius)
                        if args.simulator and (mv is None or mv[3] < 0.40):
                            # The constant in-game geometry did not verify on
                            # this frame. Third-party practice simulators draw
                            # the ring at a larger radius (~1.16x the in-game
                            # 0.0597H), so the fixed-radius sample lands off
                            # the band and contrast collapses. Fall back to
                            # locating the ring inside this centre crop, then
                            # re-prove it with the same contrast gate. A real
                            # skill check is required: random scenery still
                            # fails the re-check and nothing is pressed.
                            found_auto = ring_finder.find_center_ring(
                                gray,
                                cv2.cvtColor(raw, cv2.COLOR_BGR2HSV),
                                gcx - ox, gcy - oy, radius,
                                search_scale=0.5,
                                window_side=int(min(gray.shape[0], gray.shape[1])),
                            )
                            if found_auto is not None:
                                acx, acy, arad, ascore = found_auto
                                amv = fast_geo.verify_ring(gray, acx, acy, arad)
                                # Require a real band at the located radius.
                                # 0.30 of the circumference is enough for the
                                # thin simulator ring; the in-game path never
                                # reaches this branch because its constant
                                # geometry already verifies at 0.40+.
                                if amv is not None and amv[3] >= 0.12 and amv[0] >= 0.25:
                                    locked_source = "auto"
                                    locked_score = round(float(amv[3]), 3)
                                    cx = acx + ox - monitor["left"]
                                    cy = acy + oy - monitor["top"]
                                    radius = arad
                                    mv = amv
                            if locked_source != "auto" and (mv is None or mv[3] < 0.40):
                                if now - last_stat_log >= 3.0:
                                    last_stat_log = now
                                    log("stats", seen_qte=seen_qt, hits=hits,
                                        fired_qte=fired_qt, repair=True,
                                        ring_ok=False, cx=round(cx, 1),
                                        cy=round(cy, 1), radius=round(radius, 1),
                                        contrast=None if mv is None else round(mv[3], 3))
                                CLOCK.sleep(1 / 240)
                                continue
                            locked_source = locked_source if locked_source == "auto" else "constant"
                            locked_score = round(float(mv[3]), 3)
                        # Re-derive the sampling origin from the FINAL cx/cy.
                        # The auto-locate fallback above moves the ring centre,
                        # but the old code still built the sampler from the
                        # pre-locate gcx/gcy, so the polar samples missed the
                        # band and every frame failed verification.
                        gcx = monitor["left"] + cx
                        gcy = monitor["top"] + cy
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
                                CLOCK.sleep(1 / 120)
                                continue
                        elif found is not None:
                            cx, cy, radius = found
                            locked_source = "full_scan"
                            locked_score = None
                        else:
                            CLOCK.sleep(1 / 240)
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
                if raw is None:
                    if region is None:
                        half = int(radius * 1.45) + 20
                        gcx = monitor["left"] + cx
                        gcy = monitor["top"] + cy
                        region, ox, oy = region_for(monitor, gcx, gcy, half)
                    # region survives across iterations while ox/oy are reset to
                    # 0 at the top of the loop, so re-derive the crop origin
                    # from the region itself. region_for() sets ox/oy to exactly
                    # region["left"]/region["top"].
                    ox, oy = region["left"], region["top"]
                    grab_started = CLOCK.monotonic()
                    raw = np.asarray(sct.grab(region), dtype=np.uint8)[:, :, :3]
                    # The screenshot represents a frame delivered during
                    # mss.grab(), not necessarily at its completion. Midpoint
                    # timing removes the periodic 250-400 deg/s illusion seen
                    # on a page that is actually rotating at 327 deg/s.
                    # DXGI frames carry the actual present timestamp (QPC
                    # seconds) — use it when available; it removes the
                    # capture-midpoint guess entirely.
                    _ts = getattr(sct, "last_timestamp", None)
                    if _ts is not None:
                        t_cap = float(_ts)
                    else:
                        t_cap = (grab_started + CLOCK.monotonic()) * 0.5
                    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
                if 'preloaded' in locals() and preloaded is not None:
                    preloaded = None
                # The percentile-stretched grey is needed by both the Wiggle
                # fast path and the repair path. Compute it once per captured
                # frame: normalize_frame() is a full 1-99 percentile pass plus
                # a float multiply, and calling it twice per iteration cost
                # ~10% of the frame budget (measured 91% -> 101% throughput).
                gray_n = None
                if gray is not None:
                    gray_n = fast_geo.normalize_frame(gray)
                # Independent carried-survivor fast path. This runs BEFORE the
                # narrow repair-ring gate so a valid Wiggle cannot be discarded
                # by repair-only geometry.
                #
                # It samples the SAME centre crop the repair path already
                # grabbed instead of a fresh full-screen frame. Verified
                # byte-identical on all three Wiggle recordings: PolarSampler
                # only reads the ring band (radius*0.55 .. radius*1.35), which
                # the crop fully contains, so thickness()/red_mask() match the
                # full-frame result exactly. Doing it on the full frame cost
                # ~18 ms per iteration (4K grab + BGR2GRAY + BGR2HSV), which
                # alone overran the 16.7 ms 60 fps budget.
                wiggle_allowed = (not repair_armed) or (hud_label == "wiggle")
                if (wiggle_allowed and raw is not None and gray is not None
                        and ring is not None):
                    wcx = (monitor["left"] + monitor["width"] * fast_geo.RING_CX_FRAC) - ox
                    wcy = (monitor["top"] + monitor["height"] * fast_geo.RING_CY_FRAC) - oy
                    wrad = monitor["height"] * fast_geo.RING_R_FRAC
                    wsampler = fast_geo.PolarSampler(
                        wcx, wcy, wrad, shape=(gray.shape[0], gray.shape[1]))
                    if wsampler.valid(gray.shape):
                        # Same reasoning as the repair path below: thickness()
                        # uses absolute brightness thresholds (140 / 205), so a
                        # dim capture collapses both profiles to zero and the
                        # two-band detector stops seeing the Wiggle arcs. Use
                        # the percentile-normalised image here too; measured
                        # detection went from 15/40 to 40/40 across brightness
                        # 1.0-0.2 with no false positives on non-QTE frames.
                        wgray_n = gray_n if gray_n is not None else fast_geo.normalize_frame(gray)
                        wgood = wsampler.thickness(wgray_n, 140)
                        wgreat = wsampler.thickness(wgray_n, 205)
                        wiggle_history.append(wgood)
                        wiggle_great_history.append(wgreat)
                        if len(wiggle_history) > 8:
                            del wiggle_history[0]
                        if len(wiggle_great_history) > 8:
                            del wiggle_great_history[0]
                        wdual = fast_geo.find_dual_zone_stable(
                            wiggle_history, wiggle_great_history)
                        if wdual is not None:
                            if qte_mode != "wiggle":
                                log("wiggle_mode", good=wdual["good"], great=wdual["great"])
                            qte_mode = "wiggle"
                            sampler = wsampler
                            # HSV conversion is only needed for the ring band
                            # pixels, so do it on the crop as well (0.2 ms vs
                            # 10 ms on a full 4K frame). hsv_bright() pre-stretches
                            # brightness so a dim capture cannot blank the red
                            # needle mask.
                            hsv_fast = fast_geo.hsv_bright(raw, cache=hsv_cache)
                            if fast_geo.feedback_state(hsv_fast, wsampler) is None:
                                ang_fast = fast_geo.pointer_angle(
                                    wsampler.red_mask(hsv_fast))
                                if ang_fast is not None:
                                    if wiggle_fast_t0 is None:
                                        wiggle_fast_t0 = t_cap
                                    rel_t = t_cap - wiggle_fast_t0
                                    if wiggle_fast_angles:
                                        prev = wiggle_fast_angles[-1][1]
                                        step = (ang_fast - wiggle_fast_angles[-1][0] + 540.0) % 360.0 - 180.0
                                        unwrapped = prev + step
                                    else:
                                        unwrapped = float(ang_fast)
                                    wiggle_fast_angles.append((float(rel_t), float(unwrapped)))
                                    if len(wiggle_fast_angles) > 20:
                                        del wiggle_fast_angles[0]
                                    target_fast = wiggle_logic.choose_target(
                                        wdual, ang_fast, 0,
                                        None if wiggle_fast_last_shot is None else wiggle_fast_last_shot,
                                        rel_t, wiggle_fast_angles, wiggle_fast_side)
                                    if (target_fast is not None
                                            and (wiggle_fast_last_abs is None
                                                 or abs(rel_t - wiggle_fast_last_abs) >= 0.35)):
                                        log("wiggle_press", side=target_fast["side"],
                                            angle=round(ang_fast, 2),
                                            aim=round(target_fast["aim"], 2))
                                        wiggle_fast_side = target_fast["side"]
                                        wiggle_fast_last_shot = rel_t
                                        wiggle_fast_last_abs = rel_t
                                        if not args.dry_run:
                                            input_win.key_down(press_vk)
                                            held = True
                                            CLOCK.sleep(0.018)
                                            input_win.key_up(press_vk)
                                            held = False
                                            last_press_at = CLOCK.monotonic()
                                            if control is not None:
                                                control.record_qte()
                                        hits += 1
                                        fired_qt += 1
                                        log("hit", mode="wiggle",
                                            side=target_fast["side"],
                                            angle=round(ang_fast, 2),
                                            aim=round(target_fast["aim"], 2))
                            continue
                if args.debug_frames and len(samples) < 40:
                    debug_dir = Path(args.debug_frames)
                    debug_dir.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(debug_dir / f"sample_{seen_qt:03d}_{len(samples):03d}.png"), raw)
                if ring is not None and not args.full_scan:
                    ring_ref = ring
                    check_cx = (monitor["left"] + ring_ref[0]) - ox
                    check_cy = (monitor["top"] + ring_ref[1]) - oy
                    verified_raw = fast_geo.verify_ring(gray, check_cx, check_cy, ring_ref[2])
                    verified_norm = fast_geo.verify_ring(
                        fast_geo.normalize_frame(gray), check_cx, check_cy, ring_ref[2])
                    verified = verified_raw
                    # The in-game ring is a thick bright band (contrast
                    # 0.6-0.85), so 0.40 keeps scenery out. Third-party
                    # practice simulators draw a thinner ring (contrast
                    # ~0.22) at a noticeably different radius; for those we
                    # accept a lower floor. Any radius close to the measured
                    # in-game constant keeps the original strict gate.
                    _base_r = fast_geo.ring_origin(monitor)[2]
                    # Simulators draw a thin ring: measured contrast 0.18-0.24.
                    # 0.15 keeps them locked while the strict 0.40 in-game gate
                    # is untouched for the real radius.
                    # Simulator geometry can land within a few percent of the
                    # in-game radius (measured 91.2 vs 95.5 px here) while still
                    # being a thin ring. Decide by the shape of the verification
                    # instead of the radius delta: a real in-game check reaches
                    # 0.40+ contrast, a thin simulator ring peaks around 0.30.
                    # v17: relax the in-game contrast floor from 0.40 to 0.30, and
                    # additionally accept a frame whose band coverage is strong (peak
                    # >= 0.50) even when the inner/outer rings are bright and depress
                    # the contrast value. The 0.594/0.186 samples dropped mid-check had
                    # 59% band coverage: a real ring, wrongly rejected.
                    ring_gate = 0.15 if args.simulator else 0.30

                    def ring_passes(value):
                        if value is None:
                            return False
                        if args.simulator:
                            return value[3] >= ring_gate
                        return (value[3] >= ring_gate
                                or (value[0] >= 0.50 and value[3] >= 0.15))

                    # Keep v21's normal-image path and v28's dark-HDR fallback
                    # independently: either image may satisfy the same hard
                    # geometric gate. Normalisation can lower contrast when the
                    # frame is already bright, so it must not be the sole input.
                    if ring_passes(verified_raw):
                        verified = verified_raw
                        ring_ok = True
                    elif ring_passes(verified_norm):
                        verified = verified_norm
                        ring_ok = True
                    else:
                        if (verified_norm is not None
                                and (verified_raw is None or verified_norm[3] > verified_raw[3])):
                            verified = verified_norm
                        else:
                            verified = verified_raw
                        ring_ok = False
                    if not ring_ok and repair_armed:
                        # The fixed 4K geometry can be off by a few pixels on
                        # some displays (DPI scaling / render mode). Calibrate
                        # locally and reuse the result, otherwise every check
                        # verifies at ~0.43 and is discarded.
                        #
                        # The old search box (centre +/-40 px step 6, radius
                        # 0.55x-1.75x step 6) evaluated ~5100 candidates and
                        # measured 0.85 s per call, which is longer than a whole
                        # skill check. It is now limited to a narrow box around
                        # the last known-good geometry and to at most one
                        # attempt every 2 s, so a hopeless frame cannot stall
                        # the loop.
                        if now - ring_cal_at >= 2.0:
                            ring_cal_at = now
                            cal = fast_geo.find_ring_local(
                                gray, ring_ref[0], ring_ref[1], ring_ref[2],
                                center_px=24, radius_px=4,
                                radius_lo=0.82, radius_hi=1.22, coarse=8)
                            if cal is None:
                                cal = fast_geo.find_ring_local(
                                    fast_geo.normalize_frame(gray),
                                    ring_ref[0], ring_ref[1], ring_ref[2],
                                    center_px=24, radius_px=4,
                                    radius_lo=0.82, radius_hi=1.22, coarse=8)
                            if cal is not None:
                                ncx, ncy, nrad, calv = cal
                                log("ring_recalibrated", old=[round(ring_ref[0],1), round(ring_ref[1],1), round(ring_ref[2],1)],
                                    new=[round(ncx,1), round(ncy,1), round(nrad,1)],
                                    peak=round(calv[0],3), contrast=round(calv[3],3))
                                learned_ring = (ncx, ncy, nrad)
                                ring = learned_ring
                                gcx = monitor["left"] + ncx
                                gcy = monitor["top"] + ncy
                                half = int(nrad * 1.45) + 20
                                region, ox, oy = region_for(monitor, gcx, gcy, half)
                                sampler = fast_geo.PolarSampler(
                                    gcx - ox, gcy - oy, nrad,
                                    shape=(region["height"], region["width"]))
                                verified_raw = fast_geo.verify_ring(
                                    gray, gcx - ox, gcy - oy, nrad)
                                verified_norm = fast_geo.verify_ring(
                                    fast_geo.normalize_frame(gray), gcx - ox, gcy - oy, nrad)
                                if ring_passes(verified_raw):
                                    verified = verified_raw
                                    ring_ok = True
                                elif ring_passes(verified_norm):
                                    verified = verified_norm
                                    ring_ok = True
                                else:
                                    verified = verified_raw
                                    ring_ok = False
                    if not ring_ok:
                        # Do not skip the frame: Wiggle and hook struggle
                        # use different arcs and may be valid here.
                        ring_miss += 1
                        zone_confirm = 0
                        last_zone = None
                        first_seen = None
                        samples.clear()
                        unwrapped = None
                        last_angle = None
                        speed = 0.0
                        qte_key = None
                        pending_fired = False
                        if qte_mode != "wiggle":
                            qte_mode = "normal"
                        missing_frames += 1
                        if now - last_stat_log >= 3.0:
                            last_stat_log = now
                            log("stats", seen_qte=seen_qt, hits=hits, fired_qte=fired_qt, radius=None, zone=None, samples=len(samples), ring_ok=False, peak=None if verified is None else round(verified[0], 3), contrast=None if verified is None else round(verified[3], 3))
                        # Unbiased diagnostic dump: save whenever the HUD says
                        # "you are repairing" but the ring gate rejected this
                        # frame. No find_ring_local search here -- that search
                        # is one of the things under suspicion, so gating the
                        # dump on it would only ever capture frames where it
                        # already agrees a ring exists.
                        if diag_dir is not None and repair_armed and raw is not None:
                            diag_state["armed_frames"] += 1
                            # Rate limit: at most one dump per 0.5 s, so a
                            # long dry spell cannot fill the folder with
                            # near-identical frames.
                            if (now - diag_state["last_at"] >= 0.5
                                    and diag_state["saved"] < args.diag_max):
                                diag_state["last_at"] = now
                                save_diag(raw, gray, "ring_fail", {
                                    "version": APP_VERSION,
                                    "t": round(now - started, 3),
                                    "ring": None if ring_ref is None else
                                        [round(ring_ref[0], 2), round(ring_ref[1], 2),
                                         round(ring_ref[2], 2)],
                                    "learned_ring": None if learned_ring is None else
                                        [round(learned_ring[0], 2), round(learned_ring[1], 2),
                                         round(learned_ring[2], 2)],
                                    "region": dict(region) if region else None,
                                    "ox": ox, "oy": oy,
                                    "monitor": dict(monitor),
                                    "hud_score": hud_score, "hud_need": hud_need,
                                    "hud_label": hud_label,
                                    "ring_ok": False,
                                    "peak": None if verified is None else round(verified[0], 3),
                                    "inner": None if verified is None else round(verified[1], 3),
                                    "outer": None if verified is None else round(verified[2], 3),
                                    "contrast": None if verified is None else round(verified[3], 3),
                                    "ring_miss": ring_miss,
                                    "missing_frames": missing_frames,
                                    "qte_mode": qte_mode,
                                    "armed_frames": diag_state["armed_frames"],
                                })
                        if repair_armed:
                            # The repair/medical ring sits at a FIXED screen
                            # position. When the HUD says we are repairing but
                            # the ring gate rejects this frame, there is no
                            # skill check on screen -- the bottom bar alone is
                            # not one. Falling through into the shared zone
                            # logic let a fixed scenery arc accumulate in
                            # zone_hist and get tracked as a fake zone: the
                            # v31 live log shows check_not_pressed firing at
                            # the same [134,145] position four times while all
                            # eight real checks fired at eight different
                            # positions. The detector then waited 1.5 s on the
                            # scenery arc and the real QTE timed out. Drop the
                            # accumulators and skip the frame. Hook struggle
                            # runs with repair_armed=False and is untouched by
                            # this branch.
                            zone_hist.clear()
                            struggle_hist.clear()
                            wiggle_history.clear()
                            wiggle_great_history.clear()
                            last_zone = None
                            missing_frames = 0
                            CLOCK.sleep(1 / 240)
                            continue
                    else:
                        # Only a verified ring clears the miss counter. Leaving
                        # this unconditional (as it was) meant ring_miss was
                        # zeroed on every frame, so the consecutive-miss
                        # bookkeeping could never accumulate.
                        ring_miss = 0
                        learn_failures = 0
                if sampler is None or not sampler.valid(gray.shape):
                    reset_detection("invalid_sampler")
                    CLOCK.sleep(0.05)
                    continue
    
                active_sampler = sampler
                if active_sampler is None or not active_sampler.valid(gray.shape):
                    # Rebuild ring and sampler together.
                    ring = None
                    sampler = None
                    region = None
                    CLOCK.sleep(0.02)
                    continue
                # gray_n was already computed once for this frame at the top of
                # the iteration; reuse it instead of paying for the percentile
                # pass a second time.
                if gray_n is None:
                    gray_n = fast_geo.normalize_frame(gray)
                # thickness() thresholds are absolute brightness levels (140
                # for the hollow Good band, 205 for the solid Great core).
                # Feeding it the raw frame made both collapse on a dim
                # capture: measured on the reference recording, a real check
                # dimmed to 50% gave thickness 0 at 140 and the two-band
                # detector returned nothing at all, while the normalised
                # image still measured 22. Both profiles are computed on
                # gray_n so the 205/140 ratio stays meaningful at any
                # brightness; the zone centre shifts by at most 0.25 deg.
                good_hist = active_sampler.thickness(gray_n, 140)
                great_hist = active_sampler.thickness(gray_n, 205)
                thick_140 = active_sampler.thickness(gray_n, 140)
                thick_205 = active_sampler.thickness(gray_n, 205)
                zone_hist.append(thick_140)
                struggle_hist.append(thick_205)
                if len(struggle_hist) > 12:
                    del struggle_hist[0]
                if len(zone_hist) > 12:
                    del zone_hist[0]
                wiggle_history.append(good_hist)
                wiggle_great_history.append(great_hist)
                if len(wiggle_history) > 8:
                    del wiggle_history[0]
                if len(wiggle_great_history) > 8:
                    del wiggle_great_history[0]
                # find_zone_stable needs six frames. A real QTE remains visible
                # across all of them; requiring that naturally rejects isolated
                # scenery edges. If the ring is still verified but a frame is
                # temporarily ambiguous, just wait instead of tearing down the
                # ring/sampler and restarting the six-frame accumulator.
                found_zone = fast_geo.find_zone_stable(zone_hist)
                wide_zone = None
                dual_zone = None
                # Repair/healing is the safety-critical path and has strict
                # priority: whenever the bottom HUD is armed, never let the
                # two-band Wiggle detector take over. The carried-survivor
                # screen can also show a bottom bar, but in that state the
                # single-zone repair checker will not verify (different ring),
                # so this guard costs nothing and prevents cross-mode stealing.
                if qte_mode == "wiggle" and repair_armed and hud_label != "wiggle":
                    # Hard exit: a live repair/medical HUD always wins. Keep
                    # the learned ring geometry but drop all Wiggle state so a
                    # stale dual-zone cannot press into a generator check.
                    qte_mode = "normal"
                    wiggle_state = "idle"
                    wiggle_side = None
                    wiggle_last_shot = None
                    wiggle_angles.clear()
                    wiggle_history.clear()
                    wiggle_great_history.clear()
                    dual_zone = None
                    found_zone = None
                wiggle_allowed = (not repair_armed) or (hud_label == "wiggle")
                if qte_mode != "wiggle" and wiggle_allowed:
                    # Carried-survivor Wiggle checks are the only in-game
                    # checks with TWO opposing success bands. Enter only when
                    # the HUD label explicitly says "wiggle", or when no repair
                    # HUD is present at all. Unknown labels stay on repair.
                    try:
                        dual_zone = fast_geo.find_dual_zone_stable(
                            wiggle_history, wiggle_great_history)
                    except Exception as exc:
                        log("wiggle_detect_error", error=repr(exc))
                        dual_zone = None
                    if dual_zone is not None:
                        found_zone = None
                        qte_mode = "wiggle"
                # Wiggle has priority over the repair/medical HUD. The
                # carried-survivor screen also draws a bottom bar in some
                # recordings; seeing that bar must not hide the two opposing
                # Wiggle success bands.
                if qte_mode != "wiggle" and not repair_armed:
                    # Hook struggles are a distinct UI: no bottom progress
                    # bar, and a single wide white success arc. Require BOTH
                    # here, before any zone is tracked, so a normal Great
                    # arc without its HUD cannot leak into this path.
                    wide_zone = fast_geo.find_wide_zone_stable(zone_hist)
                    # ASC labels this UI "full white": the whole success band
                    # is a solid 205-bright arc, unlike a repair Great core
                    # whose 205-bright band is only about 11 degrees. Require
                    # the same arc to survive the 205 threshold.
                    white_zone = fast_geo.find_wide_zone_stable(struggle_hist)
                    struggle_ok = (wide_zone is not None
                                   and white_zone is not None
                                   and 300.0 <= speed <= 355.0)
                    if struggle_ok:
                        found_zone = (wide_zone[0], wide_zone[1])
                        qte_mode = "struggle"
                    else:
                        found_zone = None
                        qte_mode = "normal"
                # Keep the width provenance separate from the normal Great
                # path. A stale narrow width must never be paired with a newly
                # detected wide arc (or vice versa).
                width_key = None if found_zone is None else (
                    qte_mode, round(found_zone[0], 1), round(found_zone[1], 1))
                if width_key is not None and (not width_hist
                                              or width_hist[-1][0] != width_key):
                    width_hist = [(width_key, (found_zone[1] - found_zone[0]) % 360.0)]
                if now - last_stat_log >= 3.0:
                    last_stat_log = now
                    log("stats", seen_qte=seen_qt, hits=hits, fired_qte=fired_qt,
                        radius=None if ring is None else round(ring[2], 1),
                        zone=None if found_zone is None else [round(found_zone[0], 1),
                                                              round(found_zone[1], 1)],
                        samples=len(samples))
                # Do not reuse a stale narrow zone after the repair HUD
                # disappears. During a hook struggle only a freshly measured
                # wide arc may be used.
                if (found_zone is None and last_zone is not None
                        and missing_frames < 3 and repair_armed):
                    found_zone = last_zone
                if qte_mode == "wiggle":
                    # Completely separate from the single-zone path.
                    if dual_zone is None or sampler is None or raw is None:
                        continue
                    wangles = [a for a in wiggle_angles]
                    if not wangles:
                        handle_wiggle(dual_zone, t_cap, now, raw, sampler)
                    else:
                        current = fast_geo.pointer_angle(
                            sampler.red_mask(fast_geo.hsv_bright(raw, cache=hsv_cache)))
                        if current is not None:
                            hist = [(i * 0.01, a) for i, (a, _) in enumerate(wiggle_angles)]
                            target = wiggle_logic.choose_target(
                                dual_zone, current, 0,
                                (wiggle_last_shot or {}).get("at"),
                                t_cap, hist,
                                wiggle_side)
                            if target is not None:
                                handle_wiggle(dual_zone, t_cap, now, raw, sampler)
                            else:
                                continue
                        else:
                            continue
                    continue
                if found_zone is None:
                    # During the first five frames the history is intentionally
                    # incomplete. Keep sampling; do not reset the ring or the
                    # accumulator merely because find_zone_stable() cannot
                    # answer yet.
                    if len(zone_hist) < 6:
                        if args.trace and len(zone_hist) == 1:
                            log("warming_zone", n=len(zone_hist))
                        CLOCK.sleep(1 / 240)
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
                # A single frame can under-measure the arc (seen as width 3.0
                # while the same check measures 7-9). Keep a short median so
                # the aim point and half-width are not thrown off by it.
                if width_hist and width_hist[-1][0] != width_key:
                    width_hist.clear()
                width_hist.append((width_key, width))
                if len(width_hist) > 8:
                    del width_hist[0]
                _same = [w for k, w in width_hist if k == width_key]
                if len(_same) >= 3:
                    width = float(np.median(_same))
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
                if qte_mode == "struggle" and zone_confirm < 6:
                    # A struggle white arc is static across the whole check.
                    # Require six consecutive wide-arc measurements so a
                    # transient scenery edge can never get as far as SPACE.
                    continue
                # --- Rapid / Merciless Storm re-arm -----------------------
                # A normal check disappears between attempts. Merciless Storm
                # replaces the consumed zone with a new one almost immediately,
                # so the 5-frame drift debounce + 0.45 s age gate would miss
                # every later check. A new centre at least 15 deg away is
                # unambiguous: no rendering jitter moves a real zone that far.
                _centre_now = (zone[0] + ((zone[1] - zone[0]) % 360.0) / 2.0) % 360.0
                if (args.rapid_qte != "off" and rapid_prev_centre is not None
                        and last_press_at is not None
                        and (t_cap - rapid_prev_at) <= max(1.5, args.rapid_gap_s * 5.0)
                        and abs((( _centre_now - rapid_prev_centre + 180.0) % 360.0) - 180.0) >= 15.0):
                    if zone_confirm >= 2 and (CLOCK.monotonic() - last_press_at) >= args.rapid_gap_s:
                        log("rapid_rearm", prev=round(rapid_prev_centre, 1),
                            now=round(_centre_now, 1), gap_s=round(t_cap - rapid_prev_at, 2))
                        qte_key = (zone[0], zone[1])
                        rapid_prev_centre = _centre_now
                        rapid_prev_at = t_cap
                        rapid_run += 1
                        pending_fired = False
                        fired = False
                        zone_drift_run = 0
                        width_hist.clear()
                        swept_deg = 0.0
                        next_zone_changed = True
                        first_seen = t_cap
                        landing_probe = None
                        zone_confirm = 2
                if qte_key is None:
                    qte_key = (zone[0], zone[1])
                    # Do not double-count one physical check just because a transient
                    # reset (pointer dropout / one rejected ring frame) happened to
                    # clear qte_key. If the same zone reappears within 0.6 s, reuse it.
                    _same_zone = (last_zone_mem is not None
                                  and (t_cap - last_zone_mem_at) < 0.6
                                  and abs(((zone[0] - last_zone_mem[0] + 180.0) % 360.0) - 180.0) < 8.0)
                    if not _same_zone:
                        seen_qt += 1
                    pending_fired = False
                    # Remember this zone AFTER the decision, so the next call can tell
                    # whether the same check reappeared after a transient reset.
                    last_zone_mem = (zone[0], zone[1])
                    last_zone_mem_at = t_cap
                    if rapid_prev_centre is None:
                        rapid_prev_centre = _centre_now
                        rapid_prev_at = t_cap
                    elif abs((( _centre_now - rapid_prev_centre + 180.0) % 360.0) - 180.0) < 15.0:
                        # Same physical zone, not a rapid sequence.
                        rapid_run = 0
                    zone_drift_run = 0
                    drift = abs(((zone[0] - qte_key[0] + 180.0) % 360.0) - 180.0)
                    zone_drift_run = zone_drift_run + 1 if drift > 25.0 else 0
                    # A resolved QTE leaves the screen for a while before the
                    # next one. A zone shift within the same continuous ring
                    # run is rendering jitter / another arc candidate, not a
                    # new skill check. Treating it as new cleared speed samples
                    # and caused real "no press" rounds after a successful hit.
                    ring_age = t_cap - first_seen if first_seen is not None else 0.0
                    # Ring continuity alone is not sufficient: the normal
                    # renderer briefly exposes a second bright candidate in
                    # the same run. Require BOTH sustained drift and evidence
                    # that the prior target has already been consumed.
                    if zone_drift_run >= 5 and ring_age >= 0.45:
                        # This is a genuinely new check. Do not emit a
                        # missed_qte for it: the previous check may already
                        # have been pressed successfully. Reset only the
                        # detection state so the next QTE starts cleanly.
                        qte_key = (zone[0], zone[1])
                        seen_qt += 1
                        pending_fired = False
                        fired = False
                        zone_drift_run = 0
                        width_hist.clear()
                        # Keep the needle-rate samples across a target change:
                        # the needle rotates at a constant rate, so the fit is
                        # still valid. Clearing them forced a fresh 6-frame
                        # warm-up plus smoothing for every check, and on a
                        # continuous simulator (ring never leaves the screen)
                        # that warm-up consumed most of the window and most
                        # checks were never pressed at all.
                        swept_deg = 0.0
                        next_zone_changed = True
                        first_seen = t_cap
                        landing_probe = None
                    else:
                        # Keep the original bounds. Updating qte_key on every
                        # one- or two-frame fluctuation defeated the debounce.
                        pass
    
                # Watchdog: a real skill check lasts only a few seconds. If a target has
                # been tracked this long without a press, record it - otherwise a missed
                # check leaves no trace in the log at all and cannot be diagnosed.
                if (first_seen is not None and qte_key is not None and not pending_fired
                        and (t_cap - first_seen) >= 1.5):
                    log("check_not_pressed",
                        age_s=round(t_cap - first_seen, 2),
                        zone=[round(zone[0], 1), round(zone[1], 1)] if zone else None,
                        angle=None if angle is None else round(angle, 1),
                        speed=round(speed, 1), samples=len(samples),
                        need=None if last_need is None else round(last_need, 1),
                        armed=repair_armed)
                    first_seen = t_cap          # do not repeat the same warning
                
                # The ring can be torn down earlier in this same iteration
                # (e.g. a one-frame red-pointer dropout). Never dereference a
                # stale sampler; simply start a fresh detection cycle.
                if sampler is None:
                    continue
                angle = fast_geo.pointer_angle(
                    sampler.red_mask(fast_geo.hsv_bright(raw, cache=hsv_cache))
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
                        # One physical SPACE press must adjust latency exactly
                        # once. The same frozen angle can remain stable across
                        # the next capture; the old path logged counted_qte
                        # repeatedly and pushed latency to 72/162 ms, which then
                        # corrupted every following Great-check prediction.
                        if landing_probe["still"] >= 2 and not landing_probe.get("counted"):
                            landing_probe["counted"] = True
                            aim_p = landing_probe["aim"]
                            landed = float(angle)
                            err = ((landed - aim_p + 180.0) % 360.0) - 180.0
                            # A landing error past 15 deg almost always means the player pressed
                            # SPACE themselves and the game consumed the check first (self-error
                            # stays inside ~7 deg). Skip learning for that one press.
                            #
                            # But never let this starve the adaptor: if big same-direction errors
                            # keep arriving, the latency estimate itself is wrong (wrong screen,
                            # wrong frame rate). After 4 in a row, learn from them instead.
                            if abs(err) > 15.0:
                                far_dir = 1 if err > 0 else -1
                                if far_dir == far_bias_dir:
                                    far_bias_run += 1
                                else:
                                    far_bias_dir = far_dir
                                    far_bias_run = 1
                                if far_bias_run < 3:
                                    adjust = 0.0
                                    log("skip_learning", reason="landing_far_off",
                                        offset_deg=round(err, 1), aim=round(aim_p, 2),
                                        landing=round(landed, 2), latency_ms=round(latency_ms, 1),
                                        run=far_bias_run)
                                else:
                                    log("learning_despite_far", offset_deg=round(err, 1), run=far_bias_run)
                                    far_bias_run = 0
                                    far_bias_dir = 0
                                    # fall through to the normal learning branch below
                                    _far_override = True
                            else:
                                far_bias_dir = 0
                                far_bias_run = 0
                                _far_override = False
                            if (not _far_override) and (abs(err) > 15.0):
                                adjust = 0.0
                            elif 255.0 <= landing_probe["rate"] <= 420.0:
                                adjust = max(-45.0, min(45.0,
                                    -err / max(80.0, landing_probe["rate"]) * 1000.0))
                                # Allow a wider band: a 30-45 ms per-press
                                # correction must be able to converge on slower
                                # capture/input paths (browser-hosted simulators
                                # land ~40 ms later than the game).
                                # Do not chase a single outlier. One 12-degree
                                # Latency adaptation.
                                #   * Nothing moves while the median error stays inside the 1.5 deg
                                #     dead-band, so a well-centred run does not oscillate. The old
                                #     2 deg dead band sat exactly on the observed real-world errors:
                                #     the v31 live run logged five presses at -5.5..-2.5 deg whose
                                #     median kept landing on 2.0, so bias_run never reached 3 and
                                #     latency never moved off the initial 115 ms while the true value
                                #     was ~132 ms. Two presses at exactly the +-5.5 deg Great half
                                #     width were scored MISS because of it.
                                #   * A persistent error larger than 5 deg is corrected at once:
                                #     waiting for identical presses wasted the first checks of a
                                #     match (measured with the old 8 deg bar: still no move after 8
                                #     presses at -5.5 deg).
                                #   * Smaller errors need 2 same-direction presses before acting.
                                #   * Overshoot guard: once latency has moved the same way 3 times in a
                                #     row, stop pushing and let the median settle. Without it a wrong
                                #     start drove 115 -> 169 ms and sailed past the correct value.
                                # Latency adaptation (v32 rewrite).
                                #
                                # Direction: err < 0 means the needle froze
                                # BEFORE the aim (offset = landing - aim), i.e.
                                # the key arrived early, i.e. latency_ms is too
                                # small -- so a negative error must INCREASE
                                # latency. Verified against the v31 live run:
                                #   err = rate*(latency_ms - true_latency)/1000
                                #   -> true_latency = latency_ms - err*1000/rate
                                #   (-5.5 deg at 115 ms  =>  ~132 ms actual).
                                #
                                # The previous median-of-8 approach never moved:
                                # the five real errors (-2.5..-5.5) have median
                                # pinned around -2.0, which sat inside the old
                                # 2.0 dead-band, so bias_run never reached 3 and
                                # latency stayed 115 while the truth was ~132 ms.
                                # Two presses that happened to land at exactly
                                # +-5.5 deg (the Great half-width) were whiffed
                                # as MISS because of it.
                                #
                                # With ~8 presses per match there is no room to
                                # wait for a stable median. Each press now moves
                                # latency 35% of the way toward what THIS press
                                # implies, so the first -5.5 deg press already
                                # adds ~5.9 ms and the fourth press reaches the
                                # true value. A 35% step cannot overshoot the
                                # way a full push did in v18, and |err|>15 is
                                # already filtered above as a player press.
                                if abs(err) <= 1.5:
                                    adjust = 0.0
                                else:
                                    move = -err / max(80.0, landing_probe["rate"]) * 1000.0 * 0.35
                                    adjust = max(-25.0, min(25.0, move))
                                    latency_ms = max(0.0, min(320.0, latency_ms + adjust))
                            else:
                                adjust = 0.0
                            log("counted_qte",
                                count=control.qte_count if control is not None else hits,
                                landing=round(landed, 2),
                                aim=round(aim_p, 2),
                                offset_deg=round(err, 1),
                                adjust_ms=round(adjust, 1),
                                latency_ms=round(latency_ms, 1),
                                # Without these two the offset cannot be turned
                                # back into a latency estimate after the fact:
                                #   true_latency = latency_ms - offset_deg*1000/rate
                                rate=round(float(landing_probe.get("rate") or 0.0), 1),
                                angle_at_press=round(float(landing_probe.get("angle_at_press") or 0.0), 2),
                                probe_ms=round((t_cap - landing_probe["t_press"]) * 1000.0, 1))
                            # Human-readable one-line verdict: was this press
                            # inside the Great arc, and by how much did it miss?
                            _hw = float(landing_probe.get("half_width") or 0.0)
                            _mode = landing_probe.get("mode", "normal")
                            if _mode == "struggle":
                                _verdict = "STRUGGLE-OK" if _hw > 0 and abs(err) <= _hw else "MISS"
                            else:
                                _verdict = "GREAT" if _hw > 0 and abs(err) <= _hw else "MISS"
                            log("press_result",
                                mode=_mode,
                                aim=round(aim_p, 2),
                                landing=round(landed, 2),
                                offset=round(err, 1),
                                half_width=round(_hw, 1),
                                verdict=_verdict,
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
                        # The teardown above invalidates sampler for this
                        # iteration as well. Continuing used to touch
                        # sampler.red_mask on the next frame and raise, which
                        # restarted the whole detector and silently skipped
                        # the following skill check.
                        continue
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
                # Total angular travel since this target was acquired. On a
                # continuous simulator the ring never disappears, so a full
                # revolution is the cue that a fresh check has begun.
                swept_deg += abs(step)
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
                # Zone identity is owned by the debounced tracker above
                # (zone_drift_run >= 5 plus ring_age). A second, older
                # single-frame drift check used to live here and re-classified
                # one-frame brightness jitter as a brand-new QTE: it cleared the
                # needle-rate samples each time, so the following checks had no
                # usable speed and were never pressed. Removed.
                if qte_key is None:
                    key = (zone[0], zone[1])
                    qte_key = key
                    seen_qt += 1
                    pending_fired = False
    
                width = (zone[1] - zone[0]) % 360.0
                if qte_mode == "struggle":
                    if not 30.0 <= width <= 75.0:
                        continue
                elif not 4.0 <= width <= 45.0:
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
                if qte_mode == "struggle":
                    # Hook struggles rotate at the same measured 327 deg/s as
                    # repair checks. Require a tight band around that value so
                    # a broad arc from scenery or another check cannot trigger.
                    if not (300.0 <= speed <= 355.0):
                        continue
                    if direction[0] >= 0:
                        continue
                elif args.min_needle_rate > 0.0 and speed < args.min_needle_rate:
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
                # Classification uses the measured slope above. Prediction
                # must not: a noisy 6-20 frame slope can shift the landing
                # point by 10-20 degrees and cause an early MISS at 60 FPS.
                # Repair checks rotate at a stable 327 deg/s. Permit a bounded
                # Hyperfocus increase only when the measured rate is sustained
                # higher than that baseline.
                measured_speed = speed
                if qte_mode == "struggle":
                    # Hook struggle was measured at 327 deg/s in all five
                    # target checks. Do not inherit Hyperfocus's faster
                    # scheduling here; this path has a different game rule.
                    rate = 327.0
                elif measured_speed >= 355.0:
                    rate = min(406.0, max(327.0, measured_speed))
                elif rapid_run > 0 and measured_speed >= 300.0:
                    # Back-to-back checks (Merciless Storm / Hyperfocus) can
                    # run faster than the 327 baseline. Once rapid re-arm has
                    # happened, trust the measured slope but keep the hard
                    # Hyperfocus ceiling.
                    rate = min(406.0, max(327.0, measured_speed))
                else:
                    rate = 327.0
                centre = (zone[0] + width / 2.0) % 360.0

                # Aim at the GEOMETRIC CENTRE of the Great arc.
                #
                # Old behaviour aimed 1.5 deg inside the exit edge, reasoning that a
                # late press falls into Good while an early one fails. But measurement
                # on all 27 recorded presses showed the real landing sits ~4.2 deg
                # toward the exit from centre - i.e. the aim was already 3.9 deg past
                # centre, leaving only ~1.2 deg of margin before Good. 19 of 27 were
                # within 3-5 deg of centre and 5 were past 5 deg: almost every press
                # was skimming the exit edge.
                #
                # Centre restores a symmetric +-5.4 deg margin, which is strictly
                # better because the observed error distribution is roughly symmetric
                # around the aim, not biased early.
                if direction[0] == 0:
                    continue
                aim = centre

                if direction[0] < 0:
                    need = (angle - aim) % 360.0
                else:
                    need = (aim - angle) % 360.0
                wait_s = need / rate
                last_need = need
                # For the wide struggle arc, the current pointer may already
                # be safely inside the trailing half of the white band. In
                # that case, fire on this frame instead of extrapolating to
                # the centre through a 25-fps jump. When it is still far from
                # the band, use the normal centre prediction.
                struggle_now = (qte_mode == "struggle" and
                                direction[0] < 0 and
                                ((aim - angle) % 360.0) <= width * 0.38)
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
                if struggle_now:
                    fire_at = now2 = CLOCK.monotonic()
                else:
                    fire_at = t_angle + wait_s - horizon
                    now2 = CLOCK.monotonic()
                # A fired flag belongs only to the current skill-check run.
                # If enough time has passed while the ring is continuously
                # visible, this must be a new chance rather than permanently
                # suppressing input for the rest of the run.
                if fired and first_seen is not None and (t_cap - first_seen) >= 0.85:
                    fired = False
                # Continuous-simulator re-arm: when the ring never leaves the
                # screen, one full revolution of the needle means the game has
                # started the next skill check. In the real game the ring
                # vanishes between checks, so this never fires there.
                # A full revolution is only meaningful when the ring really
                # stayed on screen the whole time. After a real press the game
                # freezes the needle for a moment; counting that frozen period
                # as "swept" manufactured a second press on the same check
                # (seen as hits=33 for 30 rounds). Require fresh angular motion,
                # not just elapsed sweep, before re-arming this way.
                # In simulator mode the ring never disappears, so re-arm only
                # when the target zone actually changed (a new skill check) or
                # a full revolution has passed AND the needle kept moving.
                # In game mode the ring vanishes between checks, so the normal
                # path below already handles it and this never fires.
                if pending_fired and args.simulator:
                    # A new simulator check must be BOTH a different target
                    # zone AND at least a short delay after our own press.
                    # Re-arming on the zone flag alone fired twice 2-15 ms
                    # apart, because the zone bounds twitch right after the
                    # press while the ring is still the same check.
                    _since_press = t_cap - (landing_probe["t_press"] if landing_probe else t_cap)
                    if next_zone_changed and last_press_at is not None and (t_cap - last_press_at) >= 0.35:
                        pending_fired = False
                        fired = False
                        swept_deg = 0.0
                        next_zone_changed = False
                    elif swept_deg >= 330.0 and speed >= 150.0 and abs(step) >= 0.5:
                        pending_fired = False
                        fired = False
                        swept_deg = 0.0
                        next_zone_changed = False
                # Never plan a second shot at the same physical target. The
                # first press freezes/removes the needle; re-planning from the
                # same qte_key produced the observed 8-11 degree early miss.
                # Hard safety net: two SPACE presses closer than 350 ms are
                # always the same physical check. The second one used to overwrite
                # a correct landing with a MISS.
                if last_press_at is not None and (CLOCK.monotonic() - last_press_at) < 0.35:
                    continue
                if pending_fired:
                    continue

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
                # At 60 Hz, the next capture arrives about one frame later.
                # If fire_at is within that next frame, schedule now and sleep
                # precisely to fire_at. A half-frame cutoff skipped the QTE in
                # real-recording replay whenever the estimate fell 8-20 ms
                # ahead, which is exactly the interval the next frame closes.
                if fire_at - now2 > frame_s + 0.006:
                    continue
                # Late side: DO NOT give up just because we are past the Great arc.
                # Zone order along the sweep is  failure -> GREAT -> GOOD -> failure,
                # so a late press still scores Good while skipping the check scores a
                # hard failure. Pressing is always at least as good as not pressing,
                # so only bail out once we are past the END of the Good band too.
                #
                # Good is 13% of the circle (46.8 deg) and Great is the first 3%
                # (10.8 deg), so roughly 36 deg of Good remain after the Great exit.
                GOOD_REMAIN_DEG = 34.0        # conservative: stay inside Good
                # Hook struggle has one wide success arc and no Good band.
                # Its aim is the arc centre, so allow exactly the measured
                # half-width (with a tiny edge margin) on either side.
                if qte_mode == "struggle":
                    GOOD_REMAIN_DEG = max(0.0, width / 2.0 - 8.0)
                    # The normal landing-probe verdict calls anything inside
                    # GAME_GREAT_HALF_DEG "GREAT". That is meaningless for a
                    # struggle check, where the whole white arc is success.
                    # Keep the real half-width for its verdict in log/QA.
                    landing_half_deg = width / 2.0
                else:
                    landing_half_deg = max(width / 2.0, GAME_GREAT_HALF_DEG)
                # fire_at already points at the aim (Great centre), so the
                # remaining room past that point is half Great + rest of Good.
                late_s = (half_s + GOOD_REMAIN_DEG / rate)
                if fire_at < now2 - late_s:
                    continue
                # The needle may legitimately have swept a little past the aim, in
                # which case need wraps toward 360. Only reject a genuinely stale
                # estimate, i.e. still more than 120 deg short of the target.
                if 120.0 < need < 240.0:
                    continue
                # Sleep out the remaining prediction, but never overshoot it:
                # the old busy loop could be entered with a stale fire_at and
                # return immediately, causing the 157 ms -> 115 ms mismatch
                # observed in the reproduced MISS.
                if fire_at > now2:
                    while True:
                        remaining = fire_at - CLOCK.monotonic()
                        if remaining <= 0.0:
                            break
                        if remaining > 0.001:
                            CLOCK.sleep(min(remaining - 0.0005, 0.010))
                        else:
                            pass
    
                if args.debug:
                    print(
                        f"angle={angle:6.1f} centre={centre:6.1f} "
                        f"need={need:5.1f} wait={wait_s*1000:5.1f}ms",
                        flush=True,
                    )
    
                if fired:
                    continue
    
                # Stamp the press BEFORE emitting the key, so the very next
                # loop iteration already sees the cooldown. Setting it only
                # after key_up left a window where a second press 5-15 ms
                # later could still be planned and sent.
                last_press_at = CLOCK.monotonic()
                if rapid_prev_centre is None:
                    rapid_prev_centre = centre
                rapid_prev_at = t_cap
                fired = True
                pending_fired = True
                fired_qt += 1
                hits += 1
                log(
                    "hit",
                    mode=qte_mode,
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
                    CLOCK.sleep(0.018)
                    input_win.key_up(press_vk)
                    held = False
                    last_press_at = CLOCK.monotonic()
                    if control is not None:
                        control.record_qte()
                    # Arm the measured-landing probe. The previous code
                    # computed "landing" as angle - rate*wait, which expands to
                    # exactly the aim point, so offset was ALWAYS 0 and the
                    # latency adaptor never moved from its initial value.
                    # Instead we now watch the frozen needle (see above).
                    landing_probe = {"aim": aim, "rate": rate,
                                     "measured_half_width": width / 2.0,
                                     "half_width": landing_half_deg,
                                     "mode": qte_mode,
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
            if args.seconds and CLOCK.monotonic() - started >= args.seconds:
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
                import traceback
                details = "".join(traceback.format_exception(exc))
                log("recovered", error=repr(exc), failures=failures,
                    trace=details[-4000:])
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
                CLOCK.sleep(delay)
                try:
                    sct = mss.mss()
                except Exception as exc2:
                    log("recover_create_failed", error=repr(exc2))
                    CLOCK.sleep(min(5.0, 0.5 * failures))
    if control is not None:
        detector_thread = threading.Thread(
            target=detector_worker, name="DBDQteDetector", daemon=True
        )
        detector_thread.start()
    else:
        detector_thread = None
    def watchdog():
        while True:
            if control is not None and control.stop_event.is_set():
                return
            if args.seconds and CLOCK.monotonic() - started >= args.seconds:
                if control is not None:
                    control.request_stop()
                elif tray is not None:
                    tray.stop()
                return
            if detector_thread is not None and not detector_thread.is_alive():
                log("detector_stopped")
                return
            CLOCK.sleep(0.5)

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

