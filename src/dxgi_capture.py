# -*- coding: utf-8 -*-
"""DXGI Desktop Duplication capture backend — mss-compatible surface.

Why: mss (GDI BitBlt) was measured at 15.4 ms per 412x412 ROI grab and 46 ms
for a full 2560x1600 frame on this machine, and it returns HDR-tonemapped,
dimmed frames with no timestamp. dxcam (DXGI Desktop Duplication) returns the
GPU-composited desktop frame with a real QPC present timestamp; on the same
machine a grab costs ~0.3-1 ms and BGRA output is pixel-identical to mss
(measured: 200x200 static region, mean abs diff 0.000, max 0).

Drop-in surface for qte_clean.py:

    sct = DxgiCapture()
    sct.monitors              -> mss-style list of dicts
    sct.grab(region)          -> np.ndarray (h, w, 4) BGRA, blocking for a new frame
    sct.grab_latest(region)   -> same but returns the newest available frame without waiting
    sct.last_timestamp        -> QPC seconds (time.monotonic() base) of the frame returned

Design: dxcam's threaded capture mode fills a ring buffer; a reader thread
here keeps the newest frame. qte_clean calls grab() once per main-loop
iteration for the centre crop (must be a fresh frame so angular samples are
not duplicated) and every 4th iteration for the HUD strip (grab_latest: never
consume an extra frame there).
"""
from __future__ import annotations

import threading
import time

import numpy as np


class DxgiCapture:
    def __init__(self, monitor_hint: int | None = None, target_fps: int = 60):
        import dxcam
        import mss as _mss

        self._dxcam = dxcam
        self._target_fps = int(target_fps)
        self._stop = threading.Event()

        # Monitor list (geometry) comes from mss: static per display layout,
        # same dict format qte_clean already consumes.
        with _mss.mss() as s:
            self.monitors = [dict(m) for m in s.monitors]

        # Enumerate DXGI outputs on adapter 0. Each camera is created once
        # (dxcam caches singletons per device/output/backend).
        self._cameras = []   # list of (cam, width, height, state)
        for out_idx in range(8):
            try:
                cam = dxcam.create(device_idx=0, output_idx=out_idx,
                                   output_color="BGRA")
            except Exception:
                break
            try:
                w = int(cam.width)
                h = int(cam.height)
            except Exception:
                w = h = 0
            state = {"frame": None, "ts": None, "seq": 0, "returned": 0}
            self._cameras.append((cam, w, h, state))
        if not self._cameras:
            raise RuntimeError("dxcam: no output available")

        self._lock = threading.Lock()
        self._threads = []
        for cam, w, h, state in self._cameras:
            cam.start(target_fps=self._target_fps, video_mode=False, delay=0)
            th = threading.Thread(target=self._reader, args=(cam, state),
                                  daemon=True, name="dxgi-reader-%dx%d" % (w, h))
            th.start()
            self._threads.append(th)

        self.last_timestamp = None
        # Wait briefly for the first frame from the primary camera.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with self._lock:
                if self._cameras[0][3]["frame"] is not None:
                    break
            time.sleep(0.001)

    # ------------------------------------------------------------------ reader
    def _reader(self, cam, state):
        while not self._stop.is_set():
            try:
                # copy=False: zero-copy view into dxcam's ring buffer. The
                # consumer (grab/grab_latest) copies only the small crop it
                # needs while holding self._lock, long before an 8-slot ring
                # could wrap; a full-frame copy here cost ~half the frame rate
                # under GIL contention.
                r = cam.get_latest_frame(copy=False, with_timestamp=True)
            except Exception:
                time.sleep(0.01)
                continue
            if r is None:
                time.sleep(0.001)
                continue
            frame, ts = r
            with self._lock:
                state["frame"] = frame
                state["ts"] = float(ts)
                state["seq"] += 1

    # ------------------------------------------------------------------ mapping
    def _pick(self, region):
        """Choose the camera whose monitor contains the region centre."""
        try:
            cx = int(region["left"]) + int(region["width"]) // 2
            cy = int(region["top"]) + int(region["height"]) // 2
        except Exception:
            return self._cameras[0]
        # monitors[0] is mss's virtual desktop; entries 1..N are real monitors.
        best = None
        for i in range(1, len(self.monitors)):
            m = self.monitors[i]
            if (m["left"] <= cx < m["left"] + m["width"]
                    and m["top"] <= cy < m["top"] + m["height"]):
                best = m
                break
        if best is None:
            best = self.monitors[1] if len(self.monitors) > 1 else None
        if best is not None:
            # Match by resolution; prefer primary flag if several share size.
            for cam, w, h, state in self._cameras:
                if w == best["width"] and h == best["height"]:
                    return cam, w, h, state, best
        cam, w, h, state = self._cameras[0]
        m0 = self.monitors[1] if len(self.monitors) > 1 else {
            "left": 0, "top": 0, "width": w, "height": h}
        return cam, w, h, state, m0

    # ------------------------------------------------------------------ grabs
    def _slice(self, state, best, region, wait_new, timeout=0.08):
        """Return (frame_crop, ts) from camera state."""
        with self._lock:
            f = state["frame"]
            ts = state["ts"]
        if f is None:
            return None, None
        if wait_new:
            base_seq = state["returned"]
            deadline = time.monotonic() + timeout
            while True:
                with self._lock:
                    if state["seq"] > base_seq:
                        break
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.0004)

        x = int(region["left"]) - int(best["left"])
        y = int(region["top"]) - int(best["top"])
        w = int(region["width"])
        h = int(region["height"])

        # With copy=False in the reader the frame is a view into dxcam's ring
        # buffer, so the crop MUST be copied while holding the lock.
        with self._lock:
            if wait_new:
                state["returned"] = state["seq"]
            f = state["frame"]
            ts = state["ts"]
            fh, fw = f.shape[:2]
            x0 = max(0, min(fw, x)); y0 = max(0, min(fh, y))
            x1 = max(x0, min(fw, x + w)); y1 = max(y0, min(fh, y + h))
            crop = np.ascontiguousarray(f[y0:y1, x0:x1])

        if crop.shape[0] != h or crop.shape[1] != w:
            # pad if region exceeds frame bounds
            out = np.zeros((h, w, crop.shape[2] if crop.ndim == 3 else 4), dtype=crop.dtype)
            out[:crop.shape[0], :crop.shape[1]] = crop
            crop = out
        return crop, ts

    def grab(self, region, _timeout=0.08):
        res = self._pick(region)
        cam, w, h, state, best = res
        crop, ts = self._slice(state, best, region, True, _timeout)
        self.last_timestamp = ts
        return crop

    def grab_latest(self, region):
        res = self._pick(region)
        cam, w, h, state, best = res
        crop, ts = self._slice(state, best, region, False)
        self.last_timestamp = ts
        return crop

    # ------------------------------------------------------------------ cleanup
    def close(self):
        self._stop.set()
        for cam, w, h, state in self._cameras:
            try:
                cam.stop()
            except Exception:
                pass

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
