#!/usr/bin/env python3
"""
Kaizo Clipper — Video Diagnostic Tool
Run this on any VOD to see exactly what the CC detector sees.
Usage:
    python diagnose_video.py "path/to/your/video.mp4"
    python diagnose_video.py "path/to/your/video.mp4" --start 41:00 --end 45:00
"""

import cv2
import numpy as np
import sys
import argparse

CC_GAME_ZONE_TOP = 0.30
CC_GAME_ZONE_BOT = 0.72
CC_GAME_DARK_MAX = 12


def parse_time(s):
    if not s:
        return None
    if ":" in s:
        parts = s.split(":")
        if len(parts) == 2:
            return float(parts[0]) * 60 + float(parts[1])
        if len(parts) == 3:
            return float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
    return float(s)


def fmt(seconds):
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def probe_facecam(cap, t_start=0.0):
    fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur   = total / fps
    offsets = [60, 120, 240, 420, 600]
    face_means = []
    for off in offsets:
        t = t_start + off
        if t >= dur:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ret, frame = cap.read()
        if not ret:
            continue
        ph = frame.shape[0]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face_means.append(float(gray[0:int(ph * 0.28), :].mean()))
    if not face_means:
        return False
    print(f"  Facecam probe face means: {[f'{m:.1f}' for m in face_means]}")
    return max(face_means) > 40.0


def detect_cc(frame, facecam_on):
    h = frame.shape[0]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    game_zone = gray[int(h * CC_GAME_ZONE_TOP):int(h * CC_GAME_ZONE_BOT), :]
    game_mean = float(game_zone.mean())

    if game_mean > CC_GAME_DARK_MAX:
        return 0.0

    if facecam_on:
        face_zone = gray[0:int(h * 0.28), :]
        face_mean = float(face_zone.mean())
        if face_mean < 30.0:
            return 0.0
        dark_score = max(0.0, 1.0 - game_mean / CC_GAME_DARK_MAX)
        face_score = min(1.0, (face_mean - 30.0) / 40.0)
        return float(0.65 * dark_score + 0.35 * face_score)

    dark_score = max(0.0, 1.0 - game_mean / CC_GAME_DARK_MAX)
    return float(0.55 + dark_score * 0.45)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("--start", default=None, help="Start time e.g. 41:00")
    parser.add_argument("--end",   default=None, help="End time e.g. 45:00")
    parser.add_argument("--step",  default=1.0, type=float,
                        help="Sample interval in seconds (default 1.0)")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"ERROR: Cannot open {args.video}")
        sys.exit(1)

    fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur   = total / fps
    fh    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    t_start = parse_time(args.start) or 0.0
    t_end   = parse_time(args.end)   or min(dur, t_start + 300.0)

    facecam_on = probe_facecam(cap, t_start)
    print(f"Video:    {args.video}")
    print(f"Duration: {fmt(dur)}  ({fps:.0f}fps)")
    print(f"Scanning: {fmt(t_start)} → {fmt(t_end)}")
    print(f"Facecam:  {'ON' if facecam_on else 'OFF (camera disabled)'}")
    print(f"")
    print(f"{'Time':>10}  {'game_mean':>10}  {'face_mean':>10}  {'cc_conf':>8}  note")
    print("-" * 65)

    t = t_start
    prev_game_mean = None
    while t <= t_end:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        game_mean = float(gray[int(fh*CC_GAME_ZONE_TOP):int(fh*CC_GAME_ZONE_BOT), :].mean())
        face_mean = float(gray[0:int(fh*0.28), :].mean())
        cc        = detect_cc(frame, facecam_on)

        note = ""
        if cc > 0.55:
            note = "◀ CC DETECTED"
        elif game_mean < 15:
            note = "◀ game zone DARK"
        elif prev_game_mean is not None and prev_game_mean > 50 and game_mean < 50:
            note = "◀ brightness drop"

        # Only print interesting rows — dark frames, CC hits, big drops
        interesting = (game_mean < 50 or cc > 0.3 or note)
        if interesting or t == t_start:
            print(f"{fmt(t):>10}  {game_mean:>10.1f}  {face_mean:>10.1f}  {cc:>8.3f}  {note}")

        prev_game_mean = game_mean
        t += args.step

    cap.release()
    print()
    print("Done. If no '◀ CC DETECTED' rows appeared, the game zone never")
    print("went dark during this window. Try a different time range.")


if __name__ == "__main__":
    main()
