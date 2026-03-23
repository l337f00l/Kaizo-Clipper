#!/usr/bin/env python3
"""
Kaizo Mario World VOD Auto-Clipper
Detects goal tape / goal orb completions in Super Mario World Kaizo runs
and automatically extracts level clips from vertical (YouTube Shorts) footage.
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import subprocess
import os
import json
import re
import cv2
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
import time

try:
    from PIL import Image, ImageTk
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False


# ─────────────────────────────────────────────
#  Data classes
# ─────────────────────────────────────────────

@dataclass
class DetectionEvent:
    timestamp: float          # seconds in the source video
    event_type: str           # "goal_tape" | "goal_orb"
    confidence: float         # 0-1
    frame_number: int


@dataclass
class ClipResult:
    level_number: int
    start_time: float
    end_time: float
    duration: float
    event_type: str
    output_path: str
    success: bool
    error: str = ""


# ─────────────────────────────────────────────
#  Detection engine
# ─────────────────────────────────────────────

class SMWDetector:
    """
    Detects Super Mario World goal tape and goal orb events using OpenCV.

    Strategy -- calibrated from real pixel samples provided by the streamer:
    -------------------------------------------------------------------------
    Goal Tape  -- The SMW goal tape is a diagonal blue-and-white striped band
                  ~10-12 pixels tall that spans the FULL WIDTH of the screen.
                  Key measured signatures:
                    - >50% of pixels per row exceed brightness 150
                    - Mean horizontal pixel alternation (hdiff) > 18
                      (diagonal stripes cause large L-R pixel differences;
                       sky measures ~2.7, striped poles ~12.8, tape ~26.6)
                    - Band is THIN: < 22% of ROI height (not a full-height pole)
                    - Band is WIDE: left/mid/right thirds all have >28% bright pixels

    Goal Orb   -- Two distinct orb types observed in this hack:

      Type A -- HORIZONTAL BAR (level 2 "one-screen" sections)
                Two diagonal-striped poles connected by a grey-cyan bar.
                Bar colour: HSV H~90 S~87 V~210.
                Detection: horizontal band of H 75-105 / S 55-135 / V 165-245
                spanning >= 35% of frame width for >= 3 consecutive rows.

      Type B -- GREEN ? BALL (level 2 hazy sections and level 1)
                A small (~20-35px) circular sprite with:
                  - Black pixel outline ring (gray < 40)
                  - White ? mark interior
                  - Body colour almost identical to hazy green sky (H~55 S~85 V~218
                    vs sky H~57 S~82 V~255) — colour alone is NOT reliable
                Detection: connected-component blob analysis on dark pixels in
                the lower 40-85% of the frame. Blob must be:
                  - Bounding box 12-50px, aspect ratio < 3.0
                  - Have >= 15% white pixels inside the bounding box (the ? mark)
                  - Not hugging the right edge (wall/pipe exclusion)
                  - Surrounded by >= 40% green pixels in nearby region

    Level Start-- Scans backwards from the goal event for:
                  (a) a near-black fade frame, or
                  (b) the SMW level intro title-card pattern.
    """

    # Fraction of frame height where the goal area lives (vertical video)
    GOAL_ZONE_TOP    = 0.15
    GOAL_ZONE_BOTTOM = 0.75

    # Tape detection parameters (validated against real pixel samples)
    TAPE_BRIGHT_THRESH = 150   # minimum brightness for a "bright" tape pixel
    TAPE_LINE_FILL     = 0.50  # fraction of row that must be bright
    TAPE_HDIFF_MIN     = 18.0  # minimum mean horizontal pixel alternation
                               # sky=2.7, striped poles=12.8, goal tape=26.6
    TAPE_MIN_RUN       = 5     # consecutive qualifying rows needed
    TAPE_MAX_RUN_FRAC  = 0.22  # max_run must be < this fraction of ROI height

    # Orb Type A: horizontal goal bar (HSV range from pixel analysis)
    ORB_H_LOW, ORB_H_HIGH   = 75,  105   # cyan-green hue
    ORB_S_LOW, ORB_S_HIGH   = 55,  135   # moderate saturation
    ORB_V_LOW, ORB_V_HIGH   = 165, 245   # bright
    ORB_MIN_WIDTH_FRAC = 0.30            # bar must cover >= this fraction of centre strip
    ORB_MIN_ROW_RUN    = 3               # consecutive bar-colour rows needed

    # Orb Type B: green ? ball blob detection
    # From pixel analysis of TWO real samples:
    #   - The orb body colour is NEARLY IDENTICAL to hazy sky (both H~40-57, V~240-255)
    #   - There is NO dark black outline ring (min pixel in orb area was 221, not <60)
    #   - The ? mark and internal shading create LOCAL TEXTURE (std~12.6 in orb vs 0 in sky)
    #   - Sky is PERFECTLY FLAT (solid colour fill, local std = 0.0)
    #   - Detection: find a compact textured blob floating above ground in a flat-sky area
    ORB_BLOB_LOCAL_STD_THRESH = 7.0  # local std-dev kernel threshold
    ORB_BLOB_LOCAL_KSIZE      = 10   # kernel size for local std-dev
    ORB_BLOB_MIN_PX      = 10    # minimum bounding box dimension (px)
    ORB_BLOB_MAX_PX      = 70    # maximum bounding box dimension (px)
    ORB_BLOB_MAX_ASPECT  = 2.8   # reject elongated objects (walls, ground lines)
    ORB_BLOB_WHITE_MIN   = 0.25  # min fraction of very-bright pixels inside bbox
    ORB_BLOB_GREEN_MIN   = 0.35  # min green-ish fraction in surrounding region
    ORB_BLOB_EDGE_EXCL   = 0.92  # exclude blobs whose right edge > this x frac
    ORB_BLOB_SKY_MAX_STD = 4.0   # surroundings must be flatter than this (sky check)

    # A frame is "black" (level transition) when mean luminance < this
    BLACK_THRESH = 18

    # Level 2 one-screen room transition detection
    # Calibrated from real screenshot: transition is 43% darker than gameplay
    # and has NO pixels above 173 (gameplay always has 250+ bright pixels).
    # In the VOD game zone these map to approximately:
    #   Normal gameplay:   game_zone mean 140-190, max always > 200
    #   Room transition:   game_zone mean 40-100,  max < 180
    #   CC / black:        game_zone mean 0-12
    TRANSITION_MEAN_MAX = 100   # game zone mean below this = transition or black
    TRANSITION_MAX_MAX  = 180   # game zone max pixel below this = transition (not gameplay)

    # COURSE CLEAR screen detection
    # Calibrated from a real screenshot of the actual VOD layout:
    #
    # Layout (vertical/Shorts format with streaming overlay):
    #   y 0%-30%:   Facecam + chat overlay  (always bright, ~40-107 mean)
    #   y 30%-87%:  Game area               (nearly BLACK on CC screen, mean=3)
    #   y 87%-100%: Controller HUD          (always has some content)
    #
    # On COURSE CLEAR the game area contains 2-3 isolated "text islands":
    #   Island 1: "MARIO" header       ~y 36% of game zone (red pixel-art text)
    #   Island 2: "COURSE CLEAR!" text ~y 36% of game zone (white pixel-art text)
    #   Island 3: Score line           ~y 46% of game zone (white pixel-art text)
    #   Each island: rows with max>150, mean>10, separated by pure-black rows
    #
    # The key discriminator from normal gameplay:
    #   CC screen:      game zone mean < 8,   2-4 isolated bright islands
    #   Normal gameplay: game zone mean > 30,  continuous varied brightness
    #
    CC_GAME_ZONE_TOP   = 0.30   # top of game area (below facecam)
    CC_GAME_ZONE_BOT   = 0.72   # bottom of game area — 0.72 excludes controller HUD
                                 # (false positives from HUD appear at abs_y 0.76-0.87,
                                 #  real CC text appears at abs_y 0.30-0.49 — well clear)
    CC_GAME_DARK_MAX   = 12     # game zone mean must be < this (CC=3, gameplay=30-180)
    CC_TEXT_ROW_MAX    = 150    # a row's max pixel must exceed this to be a "text row"
    CC_TEXT_ROW_MEAN   = 8      # a row's mean must exceed this to be a "text row"
    CC_MIN_ISLANDS     = 2      # need at least 2 isolated text islands
    CC_MAX_ISLANDS     = 6      # more than this = normal gameplay with scattered sprites
    CC_MIN_ISLAND_ROWS = 3      # each island must be at least 3 rows tall

    # How long after a course clear to keep looking before we clip
    GOAL_HOLD_SECONDS = 2.5

    # Minimum gap between two consecutive detections
    MIN_EVENT_GAP = 60.0   # default 60s — exposed in UI

    def __init__(self, log_fn=None):
        self.log = log_fn or print

    # ── Public API ─────────────────────────────

    def scan_video(
        self,
        video_path: str,
        sample_fps: float = 4.0,
        progress_cb=None,
        cancel_flag: list = None,
        scan_start: Optional[float] = None,
        scan_end: Optional[float] = None,
        min_event_gap: float = None,
    ) -> list[DetectionEvent]:
        """
        Scan the video at `sample_fps` between [scan_start, scan_end] and
        return a list of DetectionEvents sorted by timestamp.
        """
        gap = min_event_gap if min_event_gap is not None else self.MIN_EVENT_GAP
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {video_path}")

        src_fps      = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration     = total_frames / src_fps
        step         = max(1, int(src_fps / sample_fps))

        # Clamp range to valid bounds
        t_start = max(0.0, scan_start) if scan_start is not None else 0.0
        t_end   = min(duration, scan_end) if scan_end is not None else duration

        start_frame = int(t_start * src_fps)
        end_frame   = int(t_end   * src_fps)
        scan_dur    = t_end - t_start

        # Auto-detect whether the facecam is active in this video.
        # Probe from within the scan window so we don't hit black intro screens.
        facecam_on = self._probe_facecam(cap, scan_start=t_start)
        self.log(f"  Facecam detected: {'YES' if facecam_on else 'NO (camera off — gate 2 disabled)'}")

        # Seek to start frame
        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        events: list[DetectionEvent] = []
        last_event_ts = -999.0
        frame_idx = start_frame

        self.log(f"[Scan] {Path(video_path).name} | {duration:.1f}s total | "
                 f"scanning {self._fmt(t_start)} → {self._fmt(t_end)} "
                 f"({scan_dur:.0f}s) | sample every {step} frames")

        while frame_idx <= end_frame:
            if cancel_flag and cancel_flag[0]:
                self.log("[Scan] Cancelled.")
                break

            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % step != 0:
                frame_idx += 1
                continue

            ts = frame_idx / src_fps

            # Progress callback relative to the scan window (0-1)
            if progress_cb and frame_idx % (step * 10) == 0:
                progress_cb((ts - t_start) / max(scan_dur, 1.0))

            clear_conf = self._detect_course_clear(frame, facecam_on=facecam_on)

            if clear_conf > 0.55 and (ts - last_event_ts) > gap:
                # Confirm: the 2s before this must have been active gameplay
                # (eliminates black transition frames which look identical to CC
                #  when CC text falls above our game zone boundary)
                confirmed = self._confirm_preceded_by_gameplay(
                    cap, ts, src_fps)
                if not confirmed:
                    frame_idx += 1
                    continue
                evt = DetectionEvent(
                    timestamp    = ts,
                    event_type   = "course_clear",
                    confidence   = clear_conf,
                    frame_number = frame_idx,
                )
                events.append(evt)
                last_event_ts = ts
                self.log(f"  ✓ course_clear @ {self._fmt(ts)}  conf={clear_conf:.2f}")

            frame_idx += 1

        cap.release()
        if progress_cb:
            progress_cb(1.0)
        return events

    def find_level_start(
        self,
        video_path: str,
        goal_ts: float,
        max_lookback: float = 7200.0,
    ) -> float:
        """
        Scan backwards from goal_ts to find the black frame that marks the
        START of the level (not the black frame immediately before the CC screen).

        There are TWO black frames near every CC detection:
          A) ~1s BEFORE goal_ts: the fade FROM gameplay INTO the CC screen  ← WRONG
          B) Potentially 810s+ before goal_ts: the fade INTO this level     ← RIGHT

        Three-phase backwards scan to skip past A and find B:
          Phase 1: walk back until we leave the CC screen (game zone brightens)
          Phase 2: walk back through the black fade following that (still dark)
          Phase 3: walk back through gameplay until we hit a black frame — that
                   is the level-start transition we want.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return max(0.0, goal_ts - max_lookback)

        src_fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step_sec   = 0.25
        scan_start = max(0.0, goal_ts - max_lookback)

        # Auto-detect facecam using frames near the goal timestamp
        facecam_on = self._probe_facecam(cap, scan_start=max(0.0, goal_ts - 600))

        t = goal_ts

        # ── Phase 1: skip backwards past the CC screen ────────────────────
        # Walk back until the game zone is no longer in CC state
        phase1_limit = max(scan_start, goal_ts - 60.0)
        while t > phase1_limit:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * src_fps))
            ret, frame = cap.read()
            if not ret:
                break
            if self._detect_course_clear(frame, facecam_on=facecam_on) < 0.40:
                break
            t -= step_sec
        self.log(f"  Phase 1 done — left CC screen @ {self._fmt(t)}")

        # ── Phase 2: skip backwards past the black fade into CC ───────────
        # Keep walking back while the game zone is still dark
        phase2_limit = max(scan_start, t - 15.0)
        while t > phase2_limit:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * src_fps))
            ret, frame = cap.read()
            if not ret:
                break
            gray      = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            fh        = gray.shape[0]
            game_mean = float(gray[int(fh * self.CC_GAME_ZONE_TOP):
                                   int(fh * self.CC_GAME_ZONE_BOT), :].mean())
            if game_mean > 20.0:
                break   # entered actual gameplay
            t -= step_sec
        self.log(f"  Phase 2 done — entered gameplay @ {self._fmt(t)}")

        # ── Phase 3: walk back through gameplay to find level-start boundary ─
        # Detects BOTH black frames (normal levels) and dim transitions
        # (Level 2 one-screen sections where rooms fade to ~57% brightness).
        #
        # PIPE/DOOR FILTER: Mid-level pipe and door transitions also create
        # brief black frames (~0.2-0.5s). We only want the level-START black
        # which persists for 0.5s+. So when we find a boundary, we probe
        # 0.5s EARLIER — if that frame is ALSO a boundary, the darkness has
        # lasted long enough to be a real level transition, not a pipe flash.
        found_ts = None
        while t > scan_start:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * src_fps))
            ret, frame = cap.read()
            if not ret:
                break
            if self._is_level_boundary(frame):
                # Check duration: probe 0.5s earlier
                t_probe = t - 0.5
                if t_probe > scan_start:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t_probe * src_fps))
                    ret2, frame2 = cap.read()
                    if ret2 and not self._is_level_boundary(frame2):
                        # Darkness lasted < 0.5s — this is a pipe/door flash, skip it
                        self.log(f"  Skipping short transition @ {self._fmt(t)} (pipe/door)")
                        t -= step_sec
                        continue
                found_ts = t
                h2 = frame.shape[0]
                gray2 = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                game2 = gray2[int(h2*self.CC_GAME_ZONE_TOP):int(h2*self.CC_GAME_ZONE_BOT),:]
                btype = "black" if game2.mean() < self.BLACK_THRESH else "dim transition"
                self.log(f"  Level-start boundary ({btype}) @ {self._fmt(t)}")
                break
            t -= step_sec

        cap.release()

        if found_ts is None:
            self.log(
                f"  ⚠ No level-start black frame found within {max_lookback:.0f}s. "
                f"Using furthest lookback as clip start. "
                f"Increase Max Lookback if the clip is cut short."
            )
            found_ts = scan_start

        return max(0.0, found_ts + 0.5)

    def find_level_end(
        self,
        video_path: str,
        goal_ts: float,
        max_lookahead: float = 45.0,
    ) -> float:
        """
        Scan forward from goal_ts to find when the COURSE CLEAR tally screen ends.

        In SMW the sequence after touching the goal is:
          1. Brief screen flash / black  (~0.5-1s)   ← detector fires here
          2. Celebration / star sequence (2-5s bright)
          3. COURSE CLEAR! tally screen  (4-8s dark)  ← we want to include this
          4. Fade out

        The initial detection fires on step 1. We need to keep scanning forward
        to catch step 3, which is the full tally screen that the user wants in the clip.

        Strategy: scan up to max_lookahead seconds ahead, tracking every dark period
        (game_mean < 12). The LAST dark period we find before things go bright and
        stay bright is the CC tally. Return its end + a buffer.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return goal_ts + max_lookahead

        src_fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / src_fps
        step_sec  = 0.25
        scan_end  = min(goal_ts + max_lookahead, total_dur)
        facecam_on = self._probe_facecam(cap, scan_start=max(0.0, goal_ts - 600))

        t              = goal_ts
        last_dark_ts   = goal_ts   # last timestamp where game zone was dark
        bright_run     = 0         # consecutive bright steps after a dark period
        found_tally    = False

        self.log(f"  Scanning forward for CC tally from {self._fmt(goal_ts)}…")

        while t < scan_end:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * src_fps))
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            fh   = gray.shape[0]
            game_mean = float(
                gray[int(fh * self.CC_GAME_ZONE_TOP):
                     int(fh * self.CC_GAME_ZONE_BOT), :].mean())

            if game_mean < 15:
                last_dark_ts = t
                bright_run   = 0
                found_tally  = True
            else:
                bright_run += 1
                # Once we've had 5+ consecutive bright steps (1.25s) after a
                # dark period that was at least 3s into the lookahead window,
                # the tally screen has ended
                if (found_tally
                        and bright_run >= 5
                        and last_dark_ts > goal_ts + 2.0):
                    break

            t += step_sec

        cap.release()
        self.log(f"  CC tally ends @ {self._fmt(last_dark_ts)}")

        # Add a buffer so the fade-out after the tally is included
        return last_dark_ts + 3.0

    # ── Internal helpers ───────────────────────

    def _goal_roi(self, frame):
        """Return the region of interest for goal detection."""
        h, w = frame.shape[:2]
        y1 = int(h * self.GOAL_ZONE_TOP)
        y2 = int(h * self.GOAL_ZONE_BOTTOM)
        return frame[y1:y2, :], y1

    def _detect_goal_tape(self, frame) -> float:
        """
        Return confidence [0-1] that a goal tape is visible.

        Validated against three real samples (tape / striped poles / hazy sky).
        Three independent checks must ALL pass:

          1. Run check  -- at least 5 consecutive rows where:
               • >50% of pixels exceed brightness 150  (bright band)
               • per-row std-dev > 40                  (high contrast, not flat sky)
               • mean horizontal pixel diff > 18        (diagonal stripe alternation;
                                                         sky=2.7, poles=12.8, tape=26.6)
          2. Thin-band  -- max qualifying run < 22% of ROI height.
               Eliminates full-height striped poles (100% coverage).
          3. Spread     -- left/mid/right thirds of the best qualifying row all
               have >28% bright pixels.  Eliminates localised sprites.
        """
        roi, _ = self._goal_roi(frame)
        gray   = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        rh, rw = gray.shape

        bright_mask = (gray > self.TAPE_BRIGHT_THRESH).astype(np.uint8)
        row_fill    = bright_mask.mean(axis=1)
        row_std     = gray.std(axis=1)
        # Mean absolute horizontal pixel difference (diagonal stripe signature)
        hdiff       = np.abs(gray[:, 1:].astype(int) - gray[:, :-1].astype(int))
        row_hdiff   = hdiff.mean(axis=1)

        qualifying = (
            (row_fill  > self.TAPE_LINE_FILL) &
            (row_std   > 40) &
            (row_hdiff > self.TAPE_HDIFF_MIN)
        ).astype(int)

        # Find the longest run of consecutive qualifying rows
        max_run = 0
        run = 0
        for v in qualifying:
            if v:
                run += 1
                max_run = max(max_run, run)
            else:
                run = 0

        # Check 1 & 2: band exists and is thin (not a full-height object)
        if max_run < self.TAPE_MIN_RUN or max_run > rh * self.TAPE_MAX_RUN_FRAC:
            return 0.0

        # Check 3: the band spans the full frame width
        qual_rows = [i for i, v in enumerate(qualifying) if v]
        best_spread = 0.0
        for idx in qual_rows:
            left  = bright_mask[idx, :rw//3].mean()
            mid   = bright_mask[idx, rw//3:2*rw//3].mean()
            right = bright_mask[idx, 2*rw//3:].mean()
            best_spread = max(best_spread, min(left, mid, right))

        if best_spread < 0.28:
            return 0.0

        # Score: run length (5→0.7, 12+→1.0) weighted with spread quality
        run_conf    = min(1.0, max_run / 12.0 * 0.7 + 0.3)
        spread_conf = min(1.0, best_spread / 0.35)
        return float(run_conf * 0.6 + spread_conf * 0.4)

    def _detect_goal_orb(self, frame) -> float:
        """
        Return confidence [0-1] that a goal orb/bar is visible.

        Two types seen in this hack:

        Type A — Horizontal cyan-green bar connecting two striped poles.
                 HSV H~90 S~87 V~210. Reliable colour detection.

        Type B — Green ? ball sitting near the ground.
                 Body colour nearly identical to hazy sky — colour alone fails.
                 The ball has internal texture (the ? mark and shading) while
                 the flat-colour sky background has local std-dev = 0.
                 We find compact textured blobs in an otherwise flat-sky region.
        """
        roi, _ = self._goal_roi(frame)
        fh, fw = roi.shape[:2]
        gray   = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        hsv    = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        # ── Type A: horizontal goal bar (cyan-green) ──────────────────────
        # The bar spans only the gap BETWEEN two striped poles, not the full
        # frame width. The poles occupy the left ~20% and right ~20%, so we
        # test coverage in the CENTRE 60% of the frame where the bar is exposed.
        cx1  = fw // 5
        cx2  = fw - fw // 5
        hsv_centre = hsv[:, cx1:cx2, :]
        bar_mask   = cv2.inRange(
            hsv_centre,
            np.array([self.ORB_H_LOW,  self.ORB_S_LOW,  self.ORB_V_LOW]),
            np.array([self.ORB_H_HIGH, self.ORB_S_HIGH, self.ORB_V_HIGH]),
        )
        row_coverage = bar_mask.mean(axis=1) / 255.0
        bar_run = 0
        max_bar_run = 0
        for v in (row_coverage > self.ORB_MIN_WIDTH_FRAC).astype(int):
            if v:
                bar_run += 1
                max_bar_run = max(max_bar_run, bar_run)
            else:
                bar_run = 0
        bar_conf = min(1.0, max_bar_run / self.ORB_MIN_ROW_RUN)

        # ── Type B: green ? ball — local-texture blob in flat-sky area ────
        # The sky/background is a solid colour fill (local std ~ 0).
        # The orb has internal texture (local std ~ 12) from the ? mark.
        # Strategy: build a local std-dev map, threshold it, find compact blobs
        # in the upper/middle area of the ROI (above ground level).

        # Work only on the upper 70% of the ROI (sky + mid area, not ground clutter)
        sky_zone   = gray[:int(fh * 0.70), :]
        szh, szw   = sky_zone.shape
        sky_zone_f = sky_zone.astype(np.float32)

        ks = self.ORB_BLOB_LOCAL_KSIZE
        mean_map = cv2.blur(sky_zone_f, (ks, ks))
        sq_map   = cv2.blur(sky_zone_f ** 2, (ks, ks))
        std_map  = np.sqrt(np.maximum(sq_map - mean_map ** 2, 0))

        textured = (std_map > self.ORB_BLOB_LOCAL_STD_THRESH).astype(np.uint8)

        # Small morphological close to join nearby textured pixels
        kernel   = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        textured = cv2.morphologyEx(textured, cv2.MORPH_CLOSE, kernel)

        n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(textured)

        sphere_conf = 0.0
        sky_hsv     = hsv[:int(fh * 0.70), :]

        for i in range(1, n_labels):
            bx, by, bw, bh, area = stats[i]

            # Size gate: compact, orb-sized blob
            if not (self.ORB_BLOB_MIN_PX <= bw <= self.ORB_BLOB_MAX_PX and
                    self.ORB_BLOB_MIN_PX <= bh <= self.ORB_BLOB_MAX_PX):
                continue

            # Shape gate: roughly square / roundish (not a long wall or ground line)
            aspect = max(bw, bh) / max(min(bw, bh), 1)
            if aspect > self.ORB_BLOB_MAX_ASPECT:
                continue

            # Exclude blobs pressed against the right edge (wall / pipe)
            if (bx + bw) > szw * self.ORB_BLOB_EDGE_EXCL:
                continue

            # Interior brightness: the ? mark is very bright (white)
            inner      = sky_zone[by:by + bh, bx:bx + bw]
            white_frac = float((inner > 210).mean())
            if white_frac < self.ORB_BLOB_WHITE_MIN:
                continue

            # Surroundings flatness: the orb floats in flat-sky area
            # Nearby pixels (outside the blob) should have very low std-dev
            pad  = max(8, int(max(bw, bh) * 0.8))
            sy1  = max(0, by - pad);  sy2 = min(szh, by + bh + pad)
            sx1  = max(0, bx - pad);  sx2 = min(szw, bx + bw + pad)
            surr_std = std_map[sy1:sy2, sx1:sx2].mean()
            # High surrounding std = complex texture area (ground, Mario, tiles)
            # We want a FLAT surrounding with just this one textured blob poking out
            # Allow up to ORB_BLOB_SKY_MAX_STD * 1.8 to account for haze
            if surr_std > self.ORB_BLOB_SKY_MAX_STD * 1.8:
                continue

            # Green-ish surroundings (sky in this hack is green-tinted)
            surr_hsv   = sky_hsv[sy1:sy2, sx1:sx2]
            green_frac = float(
                ((surr_hsv[:, :, 0] > 25) &
                 (surr_hsv[:, :, 0] < 95) &
                 (surr_hsv[:, :, 1] > 30)).mean()
            )
            if green_frac < self.ORB_BLOB_GREEN_MIN:
                continue

            # Score the candidate
            shape_score = max(0.0, 1.0 - (aspect - 1.0) / 1.8)
            white_score = min(1.0, (white_frac - self.ORB_BLOB_WHITE_MIN) / 0.35)
            flat_score  = max(0.0, 1.0 - surr_std / (self.ORB_BLOB_SKY_MAX_STD * 1.8))
            cand_conf   = 0.45 + shape_score * 0.20 + white_score * 0.20 + flat_score * 0.15
            sphere_conf = max(sphere_conf, min(1.0, cand_conf))

        return float(max(bar_conf, sphere_conf))

    def _confirm_preceded_by_gameplay(
        self,
        cap: cv2.VideoCapture,
        ts: float,
        src_fps: float,
        lookback: float = 6.0,
        bright_thresh: float = 35.0,
    ) -> bool:
        """
        Check that the seconds before ts contained active gameplay.

        Samples 5 frames spread over the lookback window and checks that
        at least one has a game zone mean above bright_thresh.

        bright_thresh is set low (35) to accommodate the Level 2 dim room
        transition (game_mean ~78) which immediately precedes each CC screen —
        that transition IS gameplay context and should pass this check.
        The only thing we want to reject is a pure black frame (mean ~0)
        with no preceding activity.
        """
        check_times = [
            ts - lookback,
            ts - lookback * 0.66,
            ts - lookback * 0.33,
            ts - 2.0,
            ts - 0.5,
        ]
        for t_check in check_times:
            if t_check < 0:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t_check * src_fps))
            ret, frame = cap.read()
            if not ret:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            fh   = gray.shape[0]
            game_mean = float(
                gray[int(fh * self.CC_GAME_ZONE_TOP):
                     int(fh * self.CC_GAME_ZONE_BOT), :].mean())
            if game_mean > bright_thresh:
                # Restore position to continue scan from ts
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(ts * src_fps))
                return True
        return False

    def _is_black_frame(self, frame) -> bool:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return float(gray.mean()) < self.BLACK_THRESH

    def _is_level_boundary(self, frame) -> bool:
        """
        Return True if this frame is a level boundary — either a black frame
        (normal SMW transition) OR a dimmed room transition (Level 2 one-screen
        sections where the screen dims to ~57% brightness between rooms).

        Calibrated from real Level 2 screenshots:
          Black frame:      game_zone mean < 18
          Dim transition:   game_zone mean 18-100 AND game_zone max < 180
                            (gameplay always has pixels > 200, transition capped at 173)
          Normal gameplay:  game_zone mean > 100 OR game_zone max > 180
        """
        h, w  = frame.shape[:2]
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Use game zone only to avoid facecam/HUD influence
        game  = gray[int(h * self.CC_GAME_ZONE_TOP):int(h * self.CC_GAME_ZONE_BOT), :]
        game_mean = float(game.mean())
        game_max  = float(game.max())

        # Pure black frame
        if game_mean < self.BLACK_THRESH:
            return True

        # Dim room transition (level 2 style)
        if game_mean < self.TRANSITION_MEAN_MAX and game_max < self.TRANSITION_MAX_MAX:
            return True

        return False

    def _probe_facecam(self, cap: cv2.VideoCapture,
                       scan_start: float = 0.0) -> bool:
        """
        Determine if the facecam is active by sampling frames from within
        the actual gameplay section (not the very start of the file, which
        may be black/intro).

        Samples 5 frames spread across the first 10 minutes after scan_start
        and checks the face zone (y 0-28%) mean.  If ANY frame shows
        face_mean > 40, the camera is on.  If ALL frames show face_mean < 25,
        the camera is off.
        """
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        dur     = total / src_fps

        # Sample at 1min, 2min, 4min, 7min, 10min after scan_start
        offsets = [60, 120, 240, 420, 600]
        face_means = []
        for off in offsets:
            t = scan_start + off
            if t >= dur:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * src_fps))
            ret, frame = cap.read()
            if not ret:
                continue
            ph   = frame.shape[0]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            face_means.append(float(gray[0:int(ph * 0.28), :].mean()))

        if not face_means:
            return False

        max_face = max(face_means)
        avg_face = sum(face_means) / len(face_means)
        self.log(f"  Facecam probe: max={max_face:.1f}  avg={avg_face:.1f}  "
                 f"→ {'ON' if max_face > 40 else 'OFF'}")
        return max_face > 40.0

    def _detect_course_clear(self, frame, facecam_on: bool = True) -> float:
        """
        Return confidence [0-1] that a COURSE CLEAR! screen is visible.

        Two signals:
          Signal 1: Game zone (0.30-0.72) is very dark — mean < CC_GAME_DARK_MAX (12)
          Signal 2: Facecam zone (0.00-0.28) is bright — mean > 30
                    ONLY checked when facecam_on=True. When the camera is off
                    (facecam_on=False) the face zone is always black so gate 2
                    is skipped and we rely solely on gate 1 + gameplay confirmation.
        """
        h, w  = frame.shape[:2]
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        game_zone = gray[int(h * self.CC_GAME_ZONE_TOP):int(h * self.CC_GAME_ZONE_BOT), :]
        game_mean = float(game_zone.mean())

        # Gate 1: game area must be very dark
        if game_mean > self.CC_GAME_DARK_MAX:
            return 0.0

        # Gate 2: facecam check (only when camera is on)
        if facecam_on:
            face_zone = gray[0:int(h * 0.28), :]
            face_mean = float(face_zone.mean())
            if face_mean < 30.0:
                return 0.0
            face_score = min(1.0, (face_mean - 30.0) / 40.0)
            dark_score = max(0.0, 1.0 - game_mean / self.CC_GAME_DARK_MAX)
            return float(0.65 * dark_score + 0.35 * face_score)

        # No facecam — score from darkness alone
        # Returns 0.8 when game is fully black (mean=0), scales down to 0.55 at threshold
        dark_score = max(0.0, 1.0 - game_mean / self.CC_GAME_DARK_MAX)
        return float(0.55 + dark_score * 0.45)

    @staticmethod
    def _fmt(seconds: float) -> str:
        m, s = divmod(int(seconds), 60)
        h, m = divmod(m, 60)
        return f"{h:02d}:{m:02d}:{s:02d}"


# ─────────────────────────────────────────────
#  FFmpeg clip extractor
# ─────────────────────────────────────────────

class ClipExtractor:
    def __init__(self, log_fn=None):
        self.log = log_fn or print

    def extract(
        self,
        source: str,
        start: float,
        end: float,
        output_path: str,
        pad_start: float = 1.0,   # extra seconds before level start
        pad_end: float   = 3.5,   # extra seconds after goal event
        encode: bool = True,
    ) -> ClipResult:
        """
        Extract a clip from `source` between [start-pad_start, end+pad_end].
        Uses stream-copy by default for speed; set encode=True for re-encode.
        """
        t_start = max(0.0, start - pad_start)
        t_end   = end + pad_end
        duration = t_end - t_start

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        if encode:
            cmd = [
                "ffmpeg", "-y",
                "-ss", f"{t_start:.3f}",
                "-i", source,
                "-t", f"{duration:.3f}",
                "-c:v", "libx264",
                "-preset", "fast",
                "-crf", "18",
                "-c:a", "aac",
                "-b:a", "192k",
                "-movflags", "+faststart",
                output_path,
            ]
        else:
            cmd = [
                "ffmpeg", "-y",
                "-ss", f"{t_start:.3f}",
                "-i", source,
                "-t", f"{duration:.3f}",
                "-c", "copy",
                output_path,
            ]

        self.log(f"  ffmpeg clip: {t_start:.1f}s → {t_end:.1f}s  ({duration:.1f}s)")
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=300,
            )
            if result.returncode != 0:
                raise RuntimeError(result.stderr[-400:])
            return ClipResult(
                level_number=0,
                start_time=t_start,
                end_time=t_end,
                duration=duration,
                event_type="",
                output_path=output_path,
                success=True,
            )
        except Exception as e:
            return ClipResult(
                level_number=0,
                start_time=t_start,
                end_time=t_end,
                duration=duration,
                event_type="",
                output_path=output_path,
                success=False,
                error=str(e),
            )


# ─────────────────────────────────────────────
#  GUI
# ─────────────────────────────────────────────

DARK_BG     = "#0f0f13"
PANEL_BG    = "#17171f"
ACCENT      = "#e83030"       # Kaizo red
ACCENT2     = "#f5a623"       # goal-orb gold
TEXT        = "#e8e8f0"
SUBTEXT     = "#888899"
BORDER      = "#2a2a38"
SUCCESS     = "#3ddc84"
FAIL        = "#ff4444"
FONT_MONO   = ("Courier New", 10)
FONT_LABEL  = ("Segoe UI", 10)
FONT_TITLE  = ("Segoe UI", 13, "bold")
FONT_SMALL  = ("Segoe UI", 9)


class KaizoClipperApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Kaizo Clipper  //  SMW Auto-VOD Cutter")
        self.geometry("1200x900")
        self.minsize(1000, 700)
        self.configure(bg=DARK_BG)

        self._video_path  = tk.StringVar()
        self._output_dir  = tk.StringVar()
        self._sample_fps  = tk.DoubleVar(value=4.0)
        self._pad_start   = tk.DoubleVar(value=1.0)
        self._pad_end     = tk.DoubleVar(value=15.0)
        self._max_lookback  = tk.DoubleVar(value=7200.0)  # backwards to level start (up to 2hr)
        self._max_lookahead = tk.DoubleVar(value=45.0)    # forwards to CC tally end
        self._min_gap     = tk.DoubleVar(value=10.0)
        self._encode_mode = tk.BooleanVar(value=True)
        self._prefix      = tk.StringVar(value="level")
        self._scan_start  = tk.StringVar(value="")
        self._scan_end    = tk.StringVar(value="")
        self._manual_ts_var = tk.StringVar(value="")

        self._events: list[DetectionEvent] = []
        self._cancel_flag = [False]
        self._worker: Optional[threading.Thread] = None

        # ── Preview player state ───────────────
        self._preview_cap: Optional[cv2.VideoCapture] = None
        self._preview_playing   = False
        self._preview_thread: Optional[threading.Thread] = None
        self._preview_ts        = 0.0   # current position (seconds)
        self._preview_end_ts    = 0.0   # end of clip window
        self._preview_start_ts  = 0.0   # start of clip window
        self._preview_photo     = None  # keep reference to avoid GC
        self._preview_evt_idx   = -1    # which event is loaded

        self._build_ui()
        self._style_ttk()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _on_close(self):
        self._preview_stop()
        self._cancel_flag[0] = True
        if self._preview_cap:
            self._preview_cap.release()
        self.destroy()

    # ── Build UI ──────────────────────────────

    def _build_ui(self):
        # ── Header ─────────────────────────────
        hdr = tk.Frame(self, bg=DARK_BG)
        hdr.pack(fill="x", padx=20, pady=(18, 0))
        tk.Label(hdr, text="⚡ KAIZO CLIPPER", bg=DARK_BG, fg=ACCENT,
                 font=("Courier New", 18, "bold")).pack(side="left")
        tk.Label(hdr, text="  Super Mario World  •  Auto VOD Cutter",
                 bg=DARK_BG, fg=SUBTEXT, font=FONT_LABEL).pack(side="left", pady=(4, 0))
        tk.Frame(self, bg=BORDER, height=1).pack(fill="x", padx=20, pady=10)

        # ── Three-column layout ─────────────────
        # left=settings (scrollable) | mid=event list | right=preview
        content = tk.Frame(self, bg=DARK_BG)
        content.pack(fill="both", expand=True, padx=20)

        # Left panel: Canvas + Scrollbar so settings can scroll
        left_outer = tk.Frame(content, bg=DARK_BG, width=270)
        left_outer.pack(side="left", fill="y", padx=(0, 10))
        left_outer.pack_propagate(False)

        left_canvas = tk.Canvas(left_outer, bg=DARK_BG, highlightthickness=0,
                                width=252)
        left_sb = ttk.Scrollbar(left_outer, orient="vertical",
                                command=left_canvas.yview)
        left_canvas.configure(yscrollcommand=left_sb.set)
        left_sb.pack(side="right", fill="y")
        left_canvas.pack(side="left", fill="both", expand=True)

        # The actual settings frame lives inside the canvas
        left = tk.Frame(left_canvas, bg=DARK_BG)
        left_win = left_canvas.create_window((0, 0), window=left, anchor="nw")

        def _on_left_configure(_event=None):
            left_canvas.configure(scrollregion=left_canvas.bbox("all"))

        def _on_canvas_width(_event=None):
            left_canvas.itemconfig(left_win, width=left_canvas.winfo_width())

        left.bind("<Configure>", _on_left_configure)
        left_canvas.bind("<Configure>", _on_canvas_width)

        # Mouse-wheel scrolling on the left panel
        def _on_mousewheel(event):
            left_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        left_canvas.bind_all("<MouseWheel>", _on_mousewheel)

        mid   = tk.Frame(content, bg=DARK_BG, width=310)
        right = tk.Frame(content, bg=DARK_BG)
        mid.pack( side="left", fill="both", padx=(0, 10))
        right.pack(side="left", fill="both", expand=True)
        mid.pack_propagate(False)

        # ── LEFT: Settings ──────────────────────
        self._section(left, "INPUT / OUTPUT")
        self._file_row(left, "VOD File",      self._video_path,  self._browse_video)
        self._file_row(left, "Output Folder", self._output_dir,  self._browse_output)

        self._section(left, "DETECTION SETTINGS")
        self._slider_row(left, "Sample Rate (fps)",       self._sample_fps,    1,    10,    1)
        self._slider_row(left, "Max Lookback (sec)",      self._max_lookback,  30,  7200,  30)
        self._slider_row(left, "Max Lookahead (sec)",     self._max_lookahead, 15,   120,   5)
        self._slider_row(left, "Min gap between clears (sec)", self._min_gap,   5,   600,   5)
        self._timerange_row(left, self._scan_start, self._scan_end)

        self._section(left, "CLIP SETTINGS")
        self._slider_row(left, "Lead-in padding (sec)", self._pad_start, 0, 10, 0.5)
        self._slider_row(left, "Tail padding (sec)",    self._pad_end,   0, 30, 0.5)
        self._entry_row(left,  "Clip filename prefix",  self._prefix)

        enc_frame = tk.Frame(left, bg=DARK_BG)
        enc_frame.pack(fill="x", pady=(4, 0))
        tk.Checkbutton(
            enc_frame, text="Re-encode clips (slower, better compat)",
            variable=self._encode_mode,
            bg=DARK_BG, fg=TEXT, selectcolor=PANEL_BG,
            activebackground=DARK_BG, activeforeground=ACCENT2,
            font=FONT_SMALL,
        ).pack(side="left")

        if not PIL_AVAILABLE:
            tk.Label(left, text="⚠ pip install Pillow  for preview",
                     bg=DARK_BG, fg=FAIL, font=FONT_SMALL,
                     wraplength=240, justify="left").pack(anchor="w", pady=(12, 0))

        # ── MID: Event list ─────────────────────
        self._section(mid, "DETECTED EVENTS")
        hint = tk.Label(mid,
            text="Click a row to preview  •  Ctrl+click to multi-select  •  Extract only saves selected",
            bg=DARK_BG, fg=SUBTEXT, font=FONT_SMALL, wraplength=290, justify="left")
        hint.pack(anchor="w", pady=(0, 4))

        list_frame = tk.Frame(mid, bg=PANEL_BG,
                              highlightthickness=1, highlightbackground=BORDER)
        list_frame.pack(fill="both", expand=True)

        cols = ("ts", "type", "conf", "clip_start", "clip_end", "status")
        self._tree = ttk.Treeview(list_frame, columns=cols, show="headings",
                                  selectmode="extended")
        self._tree.heading("ts",         text="Goal Time")
        self._tree.heading("type",       text="Type")
        self._tree.heading("conf",       text="Conf")
        self._tree.heading("clip_start", text="Clip Start")
        self._tree.heading("clip_end",   text="Clip End")
        self._tree.heading("status",     text="Status")
        self._tree.column("ts",         width=68,  anchor="center")
        self._tree.column("type",       width=75,  anchor="center")
        self._tree.column("conf",       width=42,  anchor="center")
        self._tree.column("clip_start", width=68,  anchor="center")
        self._tree.column("clip_end",   width=68,  anchor="center")
        self._tree.column("status",     width=60,  anchor="center")

        sb = ttk.Scrollbar(list_frame, orient="vertical", command=self._tree.yview)
        self._tree.configure(yscrollcommand=sb.set)
        self._tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        # Bind single click → load preview
        self._tree.bind("<<TreeviewSelect>>", self._on_tree_select)

        # Select-all / clear / manual clip buttons
        sel_row = tk.Frame(mid, bg=DARK_BG)
        sel_row.pack(fill="x", pady=(4, 0))
        tk.Button(sel_row, text="Select All", command=self._select_all,
                  bg=PANEL_BG, fg=TEXT, relief="flat", font=FONT_SMALL,
                  cursor="hand2", activebackground=BORDER).pack(side="left", padx=(0, 6))
        tk.Button(sel_row, text="Deselect All", command=self._deselect_all,
                  bg=PANEL_BG, fg=TEXT, relief="flat", font=FONT_SMALL,
                  cursor="hand2", activebackground=BORDER).pack(side="left", padx=(0, 6))
        tk.Button(sel_row, text="Clear Events", command=self._clear_events,
                  bg=PANEL_BG, fg=SUBTEXT, relief="flat", font=FONT_SMALL,
                  cursor="hand2", activebackground=BORDER).pack(side="right")

        # Manual clip row — for keyholes, switch palaces, anything CC doesn't catch
        manual_row = tk.Frame(mid, bg=DARK_BG)
        manual_row.pack(fill="x", pady=(6, 0))
        tk.Label(manual_row, text="✚ Manual clip at",
                 bg=DARK_BG, fg=ACCENT2, font=FONT_SMALL).pack(side="left")
        self._manual_ts_var = tk.StringVar(value="")
        tk.Entry(manual_row, textvariable=self._manual_ts_var, width=9,
                 bg=PANEL_BG, fg=TEXT, insertbackground=TEXT,
                 relief="flat", highlightthickness=1,
                 highlightbackground=BORDER, font=FONT_SMALL,
                 justify="center").pack(side="left", padx=4)
        tk.Label(manual_row, text="HH:MM:SS",
                 bg=DARK_BG, fg=SUBTEXT, font=FONT_SMALL).pack(side="left")
        tk.Button(manual_row, text="Add", command=self._add_manual_clip,
                  bg=PANEL_BG, fg=TEXT, relief="flat", font=FONT_SMALL,
                  cursor="hand2", padx=6,
                  activebackground=ACCENT2).pack(side="left", padx=(6, 0))

        # ── RIGHT: Preview ──────────────────────
        self._section(right, "CLIP PREVIEW")

        # Canvas for video frames — 9:16 aspect, fills available space
        self._preview_canvas = tk.Canvas(right, bg="#000000",
                                         highlightthickness=1,
                                         highlightbackground=BORDER)
        self._preview_canvas.pack(fill="both", expand=True)
        self._preview_canvas.bind("<Configure>", self._on_canvas_resize)

        # Placeholder text
        self._preview_canvas.create_text(
            200, 120, text="Select an event\nto preview",
            fill=SUBTEXT, font=("Courier New", 11),
            tags="placeholder", justify="center")

        # Scrubber
        self._scrubber_var = tk.DoubleVar(value=0.0)
        self._scrubber = ttk.Scale(right, from_=0, to=1,
                                   orient="horizontal",
                                   variable=self._scrubber_var,
                                   command=self._on_scrub)
        self._scrubber.pack(fill="x", pady=(4, 0))

        # Time label + playback controls
        ctrl_row = tk.Frame(right, bg=DARK_BG)
        ctrl_row.pack(fill="x", pady=(4, 0))

        self._time_label = tk.Label(ctrl_row, text="--:--:-- / --:--:--",
                                    bg=DARK_BG, fg=SUBTEXT, font=FONT_MONO)
        self._time_label.pack(side="left")

        self._btn_play = tk.Button(ctrl_row, text="▶  Play",
                                   command=self._toggle_play,
                                   bg=PANEL_BG, fg=TEXT, relief="flat",
                                   font=FONT_SMALL, cursor="hand2",
                                   state="disabled",
                                   activebackground=ACCENT)
        self._btn_play.pack(side="right", padx=(6, 0))

        tk.Button(ctrl_row, text="⏮ Start", command=self._preview_go_start,
                  bg=PANEL_BG, fg=TEXT, relief="flat",
                  font=FONT_SMALL, cursor="hand2",
                  activebackground=BORDER).pack(side="right", padx=(6, 0))

        # ── Progress + log below the three columns ─────
        prog_frame = tk.Frame(self, bg=DARK_BG)
        prog_frame.pack(fill="x", padx=20, pady=(8, 0))
        self._progress = ttk.Progressbar(prog_frame, mode="determinate", maximum=100)
        self._progress.pack(fill="x")
        self._status_var = tk.StringVar(value="Ready")
        tk.Label(prog_frame, textvariable=self._status_var,
                 bg=DARK_BG, fg=SUBTEXT, font=FONT_SMALL,
                 anchor="w").pack(fill="x", pady=(2, 0))

        self._section_raw(self, "LOG")
        log_frame = tk.Frame(self, bg=PANEL_BG,
                             highlightthickness=1, highlightbackground=BORDER)
        log_frame.pack(fill="x", padx=20, pady=(0, 8))
        self._log_text = tk.Text(log_frame, height=5, bg=PANEL_BG, fg=TEXT,
                                 font=FONT_MONO, relief="flat", wrap="word",
                                 insertbackground=ACCENT)
        log_sb = ttk.Scrollbar(log_frame, command=self._log_text.yview)
        self._log_text.configure(yscrollcommand=log_sb.set)
        self._log_text.pack(side="left", fill="x", expand=True, padx=6, pady=6)
        log_sb.pack(side="right", fill="y")
        self._log_text.tag_config("ok",   foreground=SUCCESS)
        self._log_text.tag_config("err",  foreground=FAIL)
        self._log_text.tag_config("info", foreground=ACCENT2)
        self._log_text.tag_config("dim",  foreground=SUBTEXT)

        # ── Bottom buttons ─────────────────────
        btn_frame = tk.Frame(self, bg=DARK_BG)
        btn_frame.pack(fill="x", padx=20, pady=(0, 16))

        self._btn_scan = self._btn(btn_frame, "▶  SCAN FOR COMPLETIONS",
                                   self._start_scan, ACCENT)
        self._btn_scan.pack(side="left", padx=(0, 8))

        self._btn_clip = self._btn(btn_frame, "✂  EXTRACT SELECTED",
                                   self._start_clipping, ACCENT2)
        self._btn_clip.pack(side="left", padx=(0, 8))
        self._btn_clip.config(state="disabled")

        self._btn_merge = self._btn(btn_frame, "⊕  MERGE SELECTED",
                                    self._start_merge, "#5b4fcf")
        self._btn_merge.pack(side="left", padx=(0, 8))
        self._btn_merge.config(state="disabled")

        self._btn_cancel = self._btn(btn_frame, "✕  CANCEL",
                                     self._cancel, BORDER)
        self._btn_cancel.pack(side="left")
        self._btn_cancel.config(state="disabled")

    # ── Preview player ────────────────────────

    def _on_tree_select(self, _event=None):
        """Load the selected event's clip into the preview player."""
        sel = self._tree.selection()
        if not sel:
            return
        iid = sel[0]   # preview the first selected row
        try:
            idx = int(iid.split("_")[1])
        except (IndexError, ValueError):
            return
        if idx < 0 or idx >= len(self._events):
            return

        evt = self._events[idx]
        clip_start = getattr(evt, "_clip_start", max(0.0, evt.timestamp - 60))
        clip_end   = getattr(evt, "_clip_end",   evt.timestamp + self._pad_end.get())

        self._preview_stop()
        self._preview_evt_idx   = idx
        self._preview_start_ts  = max(0.0, clip_start - self._pad_start.get())
        self._preview_end_ts    = clip_end
        self._preview_ts        = self._preview_start_ts

        if not PIL_AVAILABLE:
            self._preview_canvas.delete("all")
            self._preview_canvas.create_text(
                self._preview_canvas.winfo_width() // 2,
                self._preview_canvas.winfo_height() // 2,
                text="Install Pillow for preview:\npip install Pillow",
                fill=FAIL, font=("Courier New", 10), justify="center")
            return

        src = self._video_path.get()
        if not src or not os.path.isfile(src):
            return

        if self._preview_cap:
            self._preview_cap.release()
        self._preview_cap = cv2.VideoCapture(src)

        dur = self._preview_end_ts - self._preview_start_ts
        self._scrubber.config(from_=self._preview_start_ts, to=self._preview_end_ts)
        self._scrubber_var.set(self._preview_start_ts)
        self._btn_play.config(state="normal")

        self._preview_seek(self._preview_start_ts)

    def _preview_seek(self, ts: float):
        """Seek to ts and render a single frame."""
        if not self._preview_cap or not PIL_AVAILABLE:
            return
        src_fps = self._preview_cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._preview_cap.set(cv2.CAP_PROP_POS_FRAMES, int(ts * src_fps))
        ret, frame = self._preview_cap.read()
        if not ret:
            return
        self._preview_ts = ts
        self._scrubber_var.set(ts)
        self._render_frame(frame)
        self._update_time_label()

    def _render_frame(self, frame):
        """Convert a BGR OpenCV frame to a PhotoImage and draw it on the canvas."""
        if not PIL_AVAILABLE:
            return
        cw = self._preview_canvas.winfo_width()
        ch = self._preview_canvas.winfo_height()
        if cw < 10 or ch < 10:
            return

        fh, fw = frame.shape[:2]
        # Fit inside canvas maintaining aspect ratio
        scale = min(cw / fw, ch / fh)
        nw    = max(1, int(fw * scale))
        nh    = max(1, int(fh * scale))
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img   = Image.fromarray(frame_rgb).resize((nw, nh), Image.LANCZOS)
        photo = ImageTk.PhotoImage(img)

        self._preview_canvas.delete("all")
        x = (cw - nw) // 2
        y = (ch - nh) // 2
        self._preview_canvas.create_image(x, y, anchor="nw", image=photo)
        self._preview_photo = photo   # prevent GC

        # Overlay: clip window indicators
        self._draw_clip_overlay(nw, nh, x, y)

    def _draw_clip_overlay(self, nw, nh, ox, oy):
        """Draw a small HUD showing clip start / goal timestamps."""
        evt = self._events[self._preview_evt_idx] if self._preview_evt_idx >= 0 else None
        if evt is None:
            return
        clip_start = getattr(evt, "_clip_start", evt.timestamp)
        # Bottom bar
        self._preview_canvas.create_rectangle(
            ox, oy + nh - 22, ox + nw, oy + nh,
            fill="#000000", stipple="gray50", outline="")
        self._preview_canvas.create_text(
            ox + 6, oy + nh - 11,
            text=f"▶ {self._fmt(clip_start)}",
            fill=SUCCESS, font=("Courier New", 8), anchor="w")
        self._preview_canvas.create_text(
            ox + nw - 6, oy + nh - 11,
            text=f"{self._fmt(evt.timestamp)} ◼",
            fill=ACCENT2, font=("Courier New", 8), anchor="e")

    def _toggle_play(self):
        if self._preview_playing:
            self._preview_stop()
        else:
            self._preview_play()

    def _preview_play(self):
        if not self._preview_cap or not PIL_AVAILABLE:
            return
        if self._preview_ts >= self._preview_end_ts:
            self._preview_ts = self._preview_start_ts

        self._preview_playing = True
        self._btn_play.config(text="⏸  Pause")
        self._preview_thread = threading.Thread(
            target=self._playback_loop, daemon=True)
        self._preview_thread.start()

    def _preview_stop(self):
        self._preview_playing = False
        self._btn_play.config(text="▶  Play")

    def _playback_loop(self):
        """Run in a thread — reads frames at source FPS and posts to canvas."""
        if not self._preview_cap:
            return
        src_fps  = self._preview_cap.get(cv2.CAP_PROP_FPS) or 30.0
        delay    = 1.0 / src_fps
        self._preview_cap.set(cv2.CAP_PROP_POS_FRAMES,
                              int(self._preview_ts * src_fps))
        while self._preview_playing:
            t0  = time.perf_counter()
            ret, frame = self._preview_cap.read()
            if not ret:
                break
            self._preview_ts = self._preview_cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if self._preview_ts >= self._preview_end_ts:
                self.after(0, self._preview_stop)
                break
            # Post frame render to the main thread
            frame_copy = frame.copy()
            self.after(0, lambda f=frame_copy: self._render_frame(f))
            self.after(0, self._update_time_label)
            elapsed = time.perf_counter() - t0
            time.sleep(max(0.0, delay - elapsed))

        self._preview_playing = False

    def _on_scrub(self, val):
        """User dragged the scrubber — seek to that position."""
        if self._preview_cap and PIL_AVAILABLE:
            was_playing = self._preview_playing
            if was_playing:
                self._preview_stop()
                time.sleep(0.05)
            try:
                ts = float(val)
            except ValueError:
                return
            ts = max(self._preview_start_ts,
                     min(ts, self._preview_end_ts))
            self._preview_seek(ts)

    def _preview_go_start(self):
        self._preview_stop()
        time.sleep(0.05)
        self._preview_seek(self._preview_start_ts)

    def _on_canvas_resize(self, _event=None):
        """Re-render the current frame when the canvas changes size."""
        if (self._preview_cap and PIL_AVAILABLE
                and not self._preview_playing):
            self._preview_seek(self._preview_ts)

    def _update_time_label(self):
        pos = self._preview_ts
        end = self._preview_end_ts
        self._time_label.config(
            text=f"{self._fmt(pos)} / {self._fmt(end)}")

    # ── Select helpers ────────────────────────

    def _select_all(self):
        for iid in self._tree.get_children():
            self._tree.selection_add(iid)

    def _deselect_all(self):
        self._tree.selection_remove(*self._tree.get_children())

    def _add_manual_clip(self):
        """
        Add a manual clip event at a user-specified timestamp.
        Used for endings that don't produce a COURSE CLEAR screen:
          - Keyhole exits
          - Switch Palace completions
          - Any other custom clip point
        The user types the goal timestamp (HH:MM:SS) and the tool
        finds the level start by scanning backwards just like auto-detected events.
        """
        raw = self._manual_ts_var.get().strip()
        if not raw:
            messagebox.showwarning("No timestamp",
                "Enter a timestamp in the format HH:MM:SS or MM:SS.")
            return

        ts = self._parse_time(raw)
        if ts is None or ts <= 0:
            messagebox.showerror("Invalid timestamp",
                f"Could not parse '{raw}'.\nUse HH:MM:SS, MM:SS, or plain seconds.")
            return

        src = self._video_path.get()
        if not src or not os.path.isfile(src):
            messagebox.showwarning("No video",
                "Load a VOD file first so the level start can be found.")
            return

        # Create a synthetic DetectionEvent at this timestamp
        evt = DetectionEvent(
            timestamp    = ts,
            event_type   = "manual",
            confidence   = 1.0,
            frame_number = 0,
        )

        idx = len(self._events)
        self._events.append(evt)

        self._log(f"Manual clip added @ {self._fmt(ts)} — finding level start…", "info")
        self._btn_clip.config(state="disabled")
        self._btn_merge.config(state="disabled")

        def _worker():
            try:
                detector = SMWDetector(log_fn=self._log)
                start_ts = detector.find_level_start(
                    src, ts, max_lookback=self._max_lookback.get())
                # For manual clips, end = goal_ts + tail padding (no CC tally scan)
                end_ts = ts + self._pad_end.get()
                evt._clip_start = start_ts
                evt._clip_end   = end_ts
                self._log(
                    f"  Manual clip: {self._fmt(start_ts)} → {self._fmt(end_ts)}", "dim")
                self._add_tree_row(idx, evt, start_ts)
                self.after(0, lambda: self._btn_clip.config(state="normal"))
                self.after(0, lambda: self._btn_merge.config(state="normal"))
                self._manual_ts_var.set("")   # clear the entry
            except Exception as e:
                self._log(f"  Error finding level start: {e}", "err")
                self.after(0, lambda: self._btn_clip.config(state="normal"))
                self.after(0, lambda: self._btn_merge.config(state="normal"))

        threading.Thread(target=_worker, daemon=True).start()

    # ── Widget helpers ────────────────────────

    def _section(self, parent, text):
        f = tk.Frame(parent, bg=DARK_BG)
        f.pack(fill="x", pady=(10, 2))
        tk.Label(f, text=text, bg=DARK_BG, fg=ACCENT2,
                 font=("Courier New", 9, "bold")).pack(side="left")
        tk.Frame(f, bg=BORDER, height=1).pack(side="left", fill="x",
                                               expand=True, padx=(6, 0))

    def _section_raw(self, parent, text):
        f = tk.Frame(parent, bg=DARK_BG)
        f.pack(fill="x", padx=20, pady=(6, 2))
        tk.Label(f, text=text, bg=DARK_BG, fg=ACCENT2,
                 font=("Courier New", 9, "bold")).pack(side="left")
        tk.Frame(f, bg=BORDER, height=1).pack(side="left", fill="x",
                                               expand=True, padx=(6, 0))

    def _file_row(self, parent, label, var, cmd):
        """Two-line file picker: label+entry on first line, Browse button below."""
        outer = tk.Frame(parent, bg=DARK_BG)
        outer.pack(fill="x", pady=(4, 2))
        # Line 1: label
        tk.Label(outer, text=label, anchor="w",
                 bg=DARK_BG, fg=TEXT, font=FONT_LABEL).pack(fill="x")
        # Line 2: entry + browse
        row = tk.Frame(outer, bg=DARK_BG)
        row.pack(fill="x")
        tk.Entry(row, textvariable=var, bg=PANEL_BG, fg=TEXT,
                 insertbackground=TEXT, relief="flat",
                 highlightthickness=1, highlightbackground=BORDER,
                 font=FONT_SMALL).pack(side="left", fill="x", expand=True, padx=(0, 4))
        tk.Button(row, text="Browse", command=cmd,
                  bg=BORDER, fg=TEXT, relief="flat",
                  font=FONT_SMALL, cursor="hand2", padx=6,
                  activebackground=ACCENT).pack(side="left")

    def _slider_row(self, parent, label, var, mn, mx, resolution):
        """
        Two-line setting row:
          Line 1: label
          Line 2: full-width slider  +  editable numeric entry
        The entry box lets the user type any value directly rather than
        fighting a tiny slider, which is especially useful for large ranges
        like Max Lookback (30-7200).
        """
        outer = tk.Frame(parent, bg=DARK_BG)
        outer.pack(fill="x", pady=(5, 1))

        # Line 1: label
        tk.Label(outer, text=label, anchor="w",
                 bg=DARK_BG, fg=TEXT, font=FONT_LABEL).pack(fill="x")

        # Line 2: slider + entry
        row = tk.Frame(outer, bg=DARK_BG)
        row.pack(fill="x")

        # Numeric entry — 7 chars wide, directly editable
        entry = tk.Entry(row, textvariable=var, width=7,
                         bg=PANEL_BG, fg=ACCENT2,
                         insertbackground=ACCENT2,
                         relief="flat", highlightthickness=1,
                         highlightbackground=BORDER,
                         font=FONT_LABEL, justify="right")
        entry.pack(side="right", padx=(4, 0))

        # Clamp and sync when the user finishes typing
        def _on_entry(_event=None):
            try:
                raw = float(var.get())
                clamped = max(mn, min(mx, raw))
                # Round to nearest resolution step
                steps = round((clamped - mn) / resolution)
                clamped = mn + steps * resolution
                var.set(round(clamped, 4))
            except (ValueError, tk.TclError):
                var.set(mn)

        entry.bind("<FocusOut>", _on_entry)
        entry.bind("<Return>",   _on_entry)

        # Full-width slider
        sl = tk.Scale(row, variable=var, from_=mn, to=mx,
                      resolution=resolution, orient="horizontal",
                      bg=DARK_BG, fg=TEXT, troughcolor=PANEL_BG,
                      highlightthickness=0, sliderrelief="flat",
                      activebackground=ACCENT,
                      showvalue=False)
        sl.pack(side="left", fill="x", expand=True)

    def _entry_row(self, parent, label, var):
        row = tk.Frame(parent, bg=DARK_BG)
        row.pack(fill="x", pady=3)
        tk.Label(row, text=label, anchor="w",
                 bg=DARK_BG, fg=TEXT, font=FONT_LABEL).pack(side="left")
        tk.Entry(row, textvariable=var, width=14,
                 bg=PANEL_BG, fg=TEXT, insertbackground=TEXT,
                 relief="flat", highlightthickness=1,
                 highlightbackground=BORDER, font=FONT_SMALL).pack(side="right")

    def _timerange_row(self, parent, start_var, end_var):
        """A paired HH:MM:SS entry row for scan start/end time."""
        row = tk.Frame(parent, bg=DARK_BG)
        row.pack(fill="x", pady=3)
        tk.Label(row, text="Scan range", anchor="w",
                 bg=DARK_BG, fg=TEXT, font=FONT_LABEL).pack(side="left")

        def _make_entry(var, placeholder):
            e = tk.Entry(row, textvariable=var, width=9,
                         bg=PANEL_BG, fg=TEXT, insertbackground=TEXT,
                         relief="flat", highlightthickness=1,
                         highlightbackground=BORDER, font=FONT_SMALL,
                         justify="center")
            # Show placeholder in grey when empty
            def _focus_in(_):
                if e.get() == placeholder:
                    var.set("")
                    e.config(fg=TEXT)
            def _focus_out(_):
                if not e.get().strip():
                    var.set(placeholder)
                    e.config(fg=SUBTEXT)
            if not var.get():
                var.set(placeholder)
                e.config(fg=SUBTEXT)
            e.bind("<FocusIn>",  _focus_in)
            e.bind("<FocusOut>", _focus_out)
            return e

        _make_entry(start_var, "start (opt)").pack(side="left", padx=(0, 4))
        tk.Label(row, text="→", bg=DARK_BG, fg=SUBTEXT,
                 font=FONT_LABEL).pack(side="left", padx=2)
        _make_entry(end_var, "end (opt)").pack(side="left", padx=(4, 0))
        tk.Label(row, text="  HH:MM:SS or seconds",
                 bg=DARK_BG, fg=SUBTEXT, font=FONT_SMALL).pack(side="left", padx=(6, 0))

    def _btn(self, parent, text, cmd, color):
        return tk.Button(
            parent, text=text, command=cmd,
            bg=color, fg="white" if color != BORDER else TEXT,
            relief="flat", font=("Segoe UI", 10, "bold"),
            padx=14, pady=7, cursor="hand2",
            activebackground=DARK_BG, activeforeground=TEXT,
        )

    def _style_ttk(self):
        style = ttk.Style(self)
        style.theme_use("default")
        style.configure("Treeview",
                        background=PANEL_BG, foreground=TEXT,
                        rowheight=24, fieldbackground=PANEL_BG,
                        borderwidth=0, font=FONT_SMALL)
        style.configure("Treeview.Heading",
                        background=BORDER, foreground=ACCENT2,
                        relief="flat", font=("Segoe UI", 9, "bold"))
        style.map("Treeview", background=[("selected", ACCENT)])
        style.configure("Horizontal.TProgressbar",
                        troughcolor=PANEL_BG, background=ACCENT,
                        borderwidth=0, thickness=6)
        style.configure("Vertical.TScrollbar",
                        background=BORDER, troughcolor=PANEL_BG,
                        arrowcolor=SUBTEXT, relief="flat")

    # ── Time helpers ──────────────────────────

    @staticmethod
    def _parse_time(raw: str) -> Optional[float]:
        """
        Parse a user-supplied time string into seconds (float), or None.
        Accepts:  blank / placeholder text  → None
                  "42:00"   (MM:SS)         → 2520.0
                  "1:42:00" (HH:MM:SS)      → 6120.0
                  "2520"    (plain seconds)  → 2520.0
        """
        s = raw.strip()
        if not s or s in ("start (opt)", "end (opt)"):
            return None
        # HH:MM:SS or MM:SS
        if ":" in s:
            parts = s.split(":")
            try:
                parts = [float(p) for p in parts]
                if len(parts) == 2:
                    return parts[0] * 60 + parts[1]
                if len(parts) == 3:
                    return parts[0] * 3600 + parts[1] * 60 + parts[2]
            except ValueError:
                pass
            return None
        try:
            return float(s)
        except ValueError:
            return None

    # ── Browse handlers ───────────────────────

    def _browse_video(self):
        path = filedialog.askopenfilename(
            title="Select VOD file",
            filetypes=[("Video files", "*.mp4 *.mkv *.mov *.avi *.webm"),
                       ("All files", "*.*")],
        )
        if path:
            self._video_path.set(path)
            if not self._output_dir.get():
                self._output_dir.set(str(Path(path).parent / "clips"))

    def _browse_output(self):
        path = filedialog.askdirectory(title="Select output folder")
        if path:
            self._output_dir.set(path)

    # ── Core actions ──────────────────────────

    def _start_scan(self):
        if not self._video_path.get():
            messagebox.showwarning("No video", "Please select a VOD file first.")
            return
        if not os.path.isfile(self._video_path.get()):
            messagebox.showerror("File not found", "The selected video file does not exist.")
            return

        self._cancel_flag[0] = False
        self._btn_scan.config(state="disabled")
        self._btn_clip.config(state="disabled")
        self._btn_cancel.config(state="normal")
        self._clear_events()

        self._worker = threading.Thread(target=self._scan_worker, daemon=True)
        self._worker.start()

    def _scan_worker(self):
        try:
            self._log("Scanning video for goal events…", "info")
            detector = SMWDetector(log_fn=self._log)

            scan_start = self._parse_time(self._scan_start.get())
            scan_end   = self._parse_time(self._scan_end.get())

            if scan_start is not None:
                self._log(f"  Scan start offset: {self._fmt(scan_start)}", "dim")
            if scan_end is not None:
                self._log(f"  Scan end offset:   {self._fmt(scan_end)}", "dim")

            events = detector.scan_video(
                self._video_path.get(),
                sample_fps=self._sample_fps.get(),
                progress_cb=self._set_progress,
                cancel_flag=self._cancel_flag,
                scan_start=scan_start,
                scan_end=scan_end,
                min_event_gap=self._min_gap.get(),
            )

            self._events = events

            if not events:
                self._log("No goal events detected. Try lowering Sample Rate or check the video.", "err")
            else:
                self._log(f"Found {len(events)} completion(s). Now finding level boundaries…", "info")
                for i, evt in enumerate(events):
                    self._set_status(f"Finding boundaries {i+1}/{len(events)}…")
                    start_ts = detector.find_level_start(
                        self._video_path.get(),
                        evt.timestamp,
                        max_lookback=self._max_lookback.get(),
                    )
                    end_ts = detector.find_level_end(
                        self._video_path.get(),
                        evt.timestamp,
                        max_lookahead=self._max_lookahead.get(),
                    )
                    self._log(
                        f"  Event {i+1}: goal={self._fmt(evt.timestamp)}  "
                        f"clip={self._fmt(start_ts)} → {self._fmt(end_ts)}  "
                        f"(dur={end_ts-start_ts:.0f}s)", "dim"
                    )
                    evt._clip_start = start_ts
                    evt._clip_end   = end_ts
                    self._add_tree_row(i, evt, start_ts)

                self._log(f"✓ Scan complete — {len(events)} level(s) ready to clip.", "ok")
                self.after(0, lambda: self._btn_clip.config(state="normal"))
                self.after(0, lambda: self._btn_merge.config(state="normal"))

        except Exception as e:
            self._log(f"ERROR: {e}", "err")
        finally:
            self.after(0, self._reset_buttons)

    def _start_clipping(self):
        if not self._events:
            messagebox.showinfo("Nothing to clip", "Run a scan first.")
            return

        out_dir = self._output_dir.get()
        if not out_dir:
            messagebox.showwarning("No output folder", "Please select an output folder.")
            return

        # Use only the selected rows; if nothing selected, warn rather than clip all
        selected_ids = self._tree.selection()
        if not selected_ids:
            if not messagebox.askyesno(
                "No selection",
                "No events are selected.\nExtract ALL detected clips?"):
                return
            events_to_clip = list(enumerate(self._events))
        else:
            events_to_clip = []
            for iid in selected_ids:
                try:
                    idx = int(iid.split("_")[1])
                    events_to_clip.append((idx, self._events[idx]))
                except (IndexError, ValueError):
                    pass

        if not events_to_clip:
            return

        self._preview_stop()
        self._cancel_flag[0] = False
        self._btn_scan.config(state="disabled")
        self._btn_clip.config(state="disabled")
        self._btn_merge.config(state="disabled")
        self._btn_cancel.config(state="normal")

        self._worker = threading.Thread(
            target=self._clip_worker,
            args=(events_to_clip, out_dir),
            daemon=True,
        )
        self._worker.start()

    def _clip_worker(self, events_with_idx, out_dir):
        extractor = ClipExtractor(log_fn=self._log)
        os.makedirs(out_dir, exist_ok=True)
        prefix = self._prefix.get() or "level"
        pad_s  = self._pad_start.get()
        pad_e  = self._pad_end.get()
        encode = self._encode_mode.get()
        ext    = ".mp4"

        for n, (idx, evt) in enumerate(events_with_idx):
            if self._cancel_flag[0]:
                break

            self._set_progress(n / len(events_with_idx))
            self._set_status(f"Extracting clip {n+1}/{len(events_with_idx)}…")

            clip_start = getattr(evt, "_clip_start", max(0.0, evt.timestamp - 60))
            # Use the detected CC screen end if available, otherwise fall back to
            # evt.timestamp + tail padding (old behaviour)
            clip_end   = getattr(evt, "_clip_end",  evt.timestamp)
            out_path   = os.path.join(out_dir, f"{prefix}_{idx+1:03d}{ext}")

            self._log(f"Clip {idx+1}: {self._fmt(clip_start)} → {self._fmt(clip_end)}", "dim")

            result = extractor.extract(
                source=self._video_path.get(),
                start=clip_start,
                end=clip_end,
                output_path=out_path,
                pad_start=pad_s,
                pad_end=pad_e,   # tail padding applied on top of CC screen end
                encode=encode,
            )

            if result.success:
                self._log(f"  ✓ Saved: {os.path.basename(out_path)}", "ok")
                self._update_tree_status(idx, "✓ Saved")
            else:
                self._log(f"  ✗ Failed: {result.error[:120]}", "err")
                self._update_tree_status(idx, "✗ Failed")

        self._set_progress(1.0)
        self._log(f"Done! Clips saved to: {out_dir}", "ok")
        self._set_status("Complete.")
        self.after(0, self._reset_buttons)

    def _start_merge(self):
        """
        Merge the currently selected events — in the ORDER they were selected —
        into a single output file using FFmpeg's concat demuxer.

        Each segment is the same clip window that Extract uses (clip_start →
        goal_ts + tail padding). Segments are joined seamlessly with no
        re-encode if the source is already H.264/AAC; set Re-encode ON to
        force a clean encode (recommended if mixing clips from different points).
        """
        if not self._events:
            messagebox.showinfo("Nothing to merge", "Run a scan first.")
            return

        selected_ids = self._tree.selection()
        if len(selected_ids) < 2:
            messagebox.showwarning(
                "Select at least 2",
                "Select 2 or more events in the order you want them merged.\n\n"
                "Ctrl+click each row in the order you want them joined.")
            return

        # Build ordered list — tree.selection() preserves click order
        events_to_merge = []
        for iid in selected_ids:
            try:
                idx = int(iid.split("_")[1])
                events_to_merge.append((idx, self._events[idx]))
            except (IndexError, ValueError):
                pass

        if len(events_to_merge) < 2:
            return

        out_dir = self._output_dir.get()
        if not out_dir:
            messagebox.showwarning("No output folder", "Please select an output folder.")
            return

        # Ask for output filename
        default_name = f"{self._prefix.get() or 'level'}_merged.mp4"
        out_path = filedialog.asksaveasfilename(
            title="Save merged clip as…",
            initialdir=out_dir,
            initialfile=default_name,
            defaultextension=".mp4",
            filetypes=[("MP4 video", "*.mp4"), ("All files", "*.*")],
        )
        if not out_path:
            return

        self._preview_stop()
        self._cancel_flag[0] = False
        self._btn_scan.config(state="disabled")
        self._btn_clip.config(state="disabled")
        self._btn_merge.config(state="disabled")
        self._btn_cancel.config(state="normal")

        self._worker = threading.Thread(
            target=self._merge_worker,
            args=(events_to_merge, out_path),
            daemon=True,
        )
        self._worker.start()

    def _merge_worker(self, events_with_idx, out_path):
        """
        1. Extract each segment to a temp file (re-encoded or copied)
        2. Write a concat list file
        3. Run ffmpeg -f concat to join them
        4. Clean up temp files
        """
        import tempfile

        extractor = ClipExtractor(log_fn=self._log)
        pad_s     = self._pad_start.get()
        pad_e     = self._pad_end.get()
        encode    = self._encode_mode.get()
        source    = self._video_path.get()
        n_segs    = len(events_with_idx)

        tmp_dir   = tempfile.mkdtemp(prefix="kaizo_merge_")
        tmp_files = []

        try:
            # ── Step 1: extract each segment ──────────────────────────────
            for n, (idx, evt) in enumerate(events_with_idx):
                if self._cancel_flag[0]:
                    break
                self._set_progress(n / (n_segs + 1))
                self._set_status(f"Extracting segment {n+1}/{n_segs}…")

                clip_start = getattr(evt, "_clip_start", max(0.0, evt.timestamp - 60))
                clip_end   = getattr(evt, "_clip_end",   evt.timestamp)
                tmp_path   = os.path.join(tmp_dir, f"seg_{n:03d}.mp4")

                self._log(f"Segment {n+1}: {self._fmt(clip_start)} → "
                          f"{self._fmt(clip_end)}", "dim")

                result = extractor.extract(
                    source=source,
                    start=clip_start,
                    end=clip_end,
                    output_path=tmp_path,
                    pad_start=pad_s,
                    pad_end=pad_e,
                    encode=encode,
                )
                if not result.success:
                    self._log(f"  ✗ Segment {n+1} failed: {result.error[:100]}", "err")
                    return
                tmp_files.append(tmp_path)

            if self._cancel_flag[0] or not tmp_files:
                return

            # ── Step 2: write concat list ──────────────────────────────────
            concat_list = os.path.join(tmp_dir, "concat.txt")
            with open(concat_list, "w", encoding="utf-8") as f:
                for p in tmp_files:
                    # FFmpeg concat list requires forward slashes and escaped paths
                    safe = p.replace("\\", "/").replace("'", "\\'")
                    f.write(f"file '{safe}'\n")

            # ── Step 3: concatenate ────────────────────────────────────────
            self._set_progress(n_segs / (n_segs + 1))
            self._set_status("Merging segments…")
            self._log(f"Merging {len(tmp_files)} segments → "
                      f"{os.path.basename(out_path)}", "info")

            cmd = [
                "ffmpeg", "-y",
                "-f", "concat",
                "-safe", "0",
                "-i", concat_list,
                "-c", "copy",
                out_path,
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            if result.returncode != 0:
                self._log(f"  ✗ Merge failed: {result.stderr[-300:]}", "err")
                return

            self._set_progress(1.0)
            self._log(f"  ✓ Merged clip saved: {os.path.basename(out_path)}", "ok")
            self._set_status("Merge complete.")

        finally:
            # ── Step 4: clean up temp files ────────────────────────────────
            import shutil
            try:
                shutil.rmtree(tmp_dir, ignore_errors=True)
            except Exception:
                pass
            self.after(0, self._reset_buttons)

    def _cancel(self):
        self._cancel_flag[0] = True
        self._log("Cancelling…", "dim")
        self._reset_buttons()

    def _reset_buttons(self):
        self._btn_scan.config(state="normal")
        self._btn_cancel.config(state="disabled")
        if self._events:
            self._btn_clip.config(state="normal")
            self._btn_merge.config(state="normal")

    # ── Tree helpers ──────────────────────────

    def _add_tree_row(self, idx, evt: DetectionEvent, clip_start: float):
        clip_end = getattr(evt, "_clip_end", evt.timestamp)
        def _do():
            self._tree.insert("", "end", iid=f"evt_{idx}",
                              values=(
                                  self._fmt(evt.timestamp),
                                  evt.event_type.replace("_", " "),
                                  f"{evt.confidence:.0%}",
                                  self._fmt(clip_start),
                                  self._fmt(clip_end),
                                  "Pending",
                              ))
        self.after(0, _do)

    def _update_tree_status(self, idx, status):
        def _do():
            iid = f"evt_{idx}"
            if self._tree.exists(iid):
                vals = list(self._tree.item(iid, "values"))
                vals[5] = status   # status is now col 5 (0-indexed)
                self._tree.item(iid, values=vals)
        self.after(0, _do)

    def _clear_events(self):
        self._events = []
        for row in self._tree.get_children():
            self._tree.delete(row)

    # ── Log / progress helpers ────────────────

    def _log(self, msg: str, tag: str = ""):
        def _do():
            self._log_text.config(state="normal")
            self._log_text.insert("end", msg + "\n", tag or "")
            self._log_text.see("end")
            self._log_text.config(state="disabled")
        self.after(0, _do)

    def _set_progress(self, frac: float):
        def _do():
            self._progress["value"] = frac * 100
        self.after(0, _do)

    def _set_status(self, msg: str):
        def _do():
            self._status_var.set(msg)
        self.after(0, _do)

    @staticmethod
    def _fmt(seconds: float) -> str:
        m, s = divmod(int(seconds), 60)
        h, m = divmod(m, 60)
        return f"{h:02d}:{m:02d}:{s:02d}"


# ─────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────

def main():
    app = KaizoClipperApp()
    app.mainloop()


if __name__ == "__main__":
    main()
