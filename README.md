# ⚡ Kaizo Clipper
### Super Mario World Kaizo — Automatic VOD Clip Extractor

Kaizo Clipper automatically scans your Twitch or YouTube Shorts VODs, detects every **COURSE CLEAR!** screen, and extracts each level attempt as its own clip — no more manually scrubbing through hours of footage in DaVinci Resolve.

Built specifically for vertical (9:16) Kaizo SMW streams with a streaming overlay layout.

---

## Features

- **Automatic COURSE CLEAR detection** — finds the CC screen in the game area, works whether your camera is on or off
- **Smart level start detection** — walks backwards through the VOD to find the black fade that started the level
- **Clip preview** — click any detected event to preview it before extracting
- **Extract selected clips** — Ctrl+click to pick exactly the clips you want
- **Merge selected clips** — stitch multiple clips into one file (great for multi-room levels)
- **Scan range** — set a start time to skip dead time at the start of a VOD
- **Auto-detects camera on/off** — no settings to change between videos

---

## Requirements

### FFmpeg (required — all users including exe)
FFmpeg handles all the video cutting. It must be installed and on your PATH.

- **Windows:** `winget install Gyan.FFmpeg`  or download from [ffmpeg.org](https://ffmpeg.org/download.html)
- **macOS:** `brew install ffmpeg`
- **Linux:** `sudo apt install ffmpeg`

Verify: open a terminal and run `ffmpeg -version`

### Python + packages (source only — not needed for the exe)
```
Python 3.10+    →  python.org
pip install opencv-python numpy Pillow
```

---

## Running from Source

```bash
pip install opencv-python numpy Pillow
python kaizo_clipper.py
```

---

## Building the EXE (Windows)

```
1. Install Python 3.10+
2. Double-click  build_exe.bat
3. Wait 1–3 minutes
4. Exe will be at:  dist\KaizoClipper.exe
```

The exe bundles Python and all Python packages. Users only need FFmpeg installed separately.

> Build on Windows to get a Windows exe. The build is platform-specific.

---

## How It Works

**Detection** — the scanner samples the video at 4fps and checks each frame:
- Game zone (y 30–72% of frame) drops from ~150 during gameplay to ~0 during CC
- If the camera is on, the facecam zone stays bright during CC — used to reject black transition frames
- A gameplay confirmation check ensures the 6 seconds before any CC candidate were active gameplay

**Level start** — scans backwards in three phases: skip the CC screen, skip the black fade into CC, then walk back through gameplay until the first black frame.

**Level end** — scans forward up to 45 seconds to find where the full score tally screen ends.

---

## Settings

| Setting | Default | Notes |
|---|---|---|
| Sample Rate | 4 fps | Higher = more accurate, slower scan |
| Max Lookback | 7200 s | How far back to find level start (covers a 2-hour VOD) |
| Max Lookahead | 45 s | How far forward to find CC tally end |
| Min gap between clears | 10 s | Minimum time between two detections |
| Scan range | blank | Set a start time, e.g. `41:00`, to skip dead time |
| Lead-in padding | 1.0 s | Extra seconds before clip start |
| Tail padding | 15.0 s | Extra seconds after CC tally ends |
| Re-encode | On | Clean cut points; turn off for faster stream-copy |
| Filename prefix | level | Clips named level_001.mp4, level_002.mp4, etc. |

---

## Workflow

1. Load your VOD and set the output folder
2. Set a scan range start time if your first clear is deep in the video
3. Click **SCAN FOR COMPLETIONS**
4. Click any row to preview the clip
5. Ctrl+click the clips you want and click **EXTRACT SELECTED**
6. For multi-room levels: Ctrl+click the successful rooms in order → **MERGE SELECTED**

---

## Troubleshooting

**No clears detected**
→ Check the log for "Facecam detected: YES/NO" to confirm auto-detection worked  
→ Run `diagnose_video.py` on a window where you know a clear happens  
→ Make sure the scan range starts before your first clear  

**Clips start too early / too late**
→ Adjust Lead-in padding and Max Lookback  

**CC screen not in the clip**
→ Increase Max Lookahead and Tail padding  

**Too many false detections**
→ Increase Min gap between clears  
→ Deselect false positives in the list before extracting  

**FFmpeg not found**
→ Run `ffmpeg -version` in a terminal and reinstall if missing  

---

## Diagnostic Tool

If the app isn't finding clears, run this to see exactly what the detector sees:

```bash
python diagnose_video.py "path/to/video.mp4" --start 41:00 --end 43:00
```

Look for `◀ CC DETECTED` rows. If the game zone never goes dark in your window, try a different time range.

---

## Credits

Built with [OpenCV](https://opencv.org/), [FFmpeg](https://ffmpeg.org/), [Pillow](https://python-pillow.org/), and [tkinter](https://docs.python.org/3/library/tkinter.html).

*Made for the Kaizo community. Good luck on your runs.* 🍄
