"""Create notebooks/06_live_demo.ipynb: the demo pipeline of notebook 05 on live video (a camera, a phone or a stream,
or a video file played in real time).

The detector, floor, tracking, metrics and dashboard code is copied from notebooks/05_demo_pipeline.ipynb, which this
script regenerates first (scripts/make_demo_notebook.py), so both notebooks always run the same pipeline.

Usage:  python scripts/make_live_notebook.py
"""
import ast
import runpy
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
NB05 = ROOT / "notebooks/05_demo_pipeline.ipynb"
OUT = ROOT / "notebooks/06_live_demo.ipynb"
md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell

runpy.run_path(str(ROOT / "scripts/make_demo_notebook.py"), run_name="__main__")


# --------------------------------------------------------------------------------------------------------------------
# The shared code: top-level definitions of notebook 05, by name
def target_names(t):
    if isinstance(t, ast.Name):
        return [t.id]
    if isinstance(t, (ast.Tuple, ast.List)):
        return [n for e in t.elts for n in target_names(e)]
    return []


defs, counts = {}, {}
for cell in nbformat.read(NB05, as_version=4).cells:
    if cell.cell_type != "code":
        continue
    lines = cell.source.splitlines()
    for node in ast.parse(cell.source).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names, is_def = [node.name], True
        elif isinstance(node, ast.Assign):
            names, is_def = [n for t in node.targets for n in target_names(t)], False
        else:
            continue
        start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        while start > 1 and lines[start - 2].lstrip().startswith("#"):   # comment lines right above
            start -= 1
        for n in names:
            defs[n] = ("\n".join(lines[start - 1:node.end_lineno]), is_def)
            counts[n] = counts.get(n, 0) + 1


def shared(*names):
    # The source of these definitions of notebook 05, in this order (each statement once).
    parts = []
    for n in names:
        assert counts.get(n) == 1, f"{n} is defined {counts.get(n, 0)} times in notebook 05"
        if defs[n] not in parts:
            parts.append(defs[n])
    out = parts[0][0]
    for (_, prev_def), (text, is_def) in zip(parts, parts[1:]):
        out += ("\n" if not (prev_def or is_def) else "\n\n\n") + text
    return out


# --------------------------------------------------------------------------------------------------------------------
cells = []
cells.append(md(r"""# 06 · Live demo: CrowdSense in real time

The demo pipeline of notebook 05 on **live video**. Every frame from a camera, a phone or a stream goes through the
detector, the floor mapping, tracking and the crowd metrics, and the dashboard is shown in a window while the frames
arrive. Without a camera, a video file is played at its real speed as if it came from one (the default: the MOT20-01
station clip, © MOTChallenge, CC BY-NC-SA 3.0).

**How to use**
1. Set `SOURCE` in the next cell:
   - a video file, like `"data/demo_videos/MOT20-01-raw.webm"` (the default);
   - a camera of this computer: `0` for the first one;
   - a phone or an IP camera: its stream address, like `"http://192.168.1.23:8080/video"` (the IP Webcam app on
     Android shows it) or `"rtsp://..."`.
2. Run all cells. A window opens with the dashboard. Click it, then use the keys: **q** or **Esc** stop ·
   **space** pause · **s** snapshot · **r** estimate the floor again (after moving the camera) · **f** full screen.
   With `SHOW = "notebook"` the dashboard is shown in the cell output instead (slower; stop with the Interrupt
   button).

**The floor.** The crowd metrics need distances in metres. The floor comes from a calibrated camera file
(`CAMERA_YAML`), or from the camera height and tilt if you know them (`CAMERA_HEIGHT_M` and `CAMERA_TILT_DEG`), or
else it is estimated from the people in the first `CALIB_SECONDS` seconds, as in notebook 05. That estimate needs
people whose whole body is in view, seen from above head height. Until it succeeds, the dashboard shows the detections
and the people count only.

**WSL2 (Linux on Windows).** Linux there does not see the laptop camera, so `SOURCE = 0` does not work. Stream the
camera from Windows instead: run `py scripts\webcam_stream.py` with Python on Windows (it needs `py -m pip install
opencv-python`) and set `SOURCE = "http://<windows-ip>:8080/video"`, where `<windows-ip>` is what
`ip route show default | awk '{print $3}'` prints in WSL. A phone works the same way (an IP camera app on the same
Wi-Fi). The window appears on the Windows desktop.

**Speed.** On the project laptop (RTX 4070) it keeps up with 25 fps video without skipping frames, and processes about
50 frames per second with `REALTIME = False`. When the frames come faster than the pipeline can process them, the
newest frame is used and the others are skipped, so the picture never falls behind. Panel 4 shows the speed reached
on the computer it runs on.

**Placeholders.** As in notebook 05: the tracker, motion and metrics code are small stand-ins for the project's
modules in `src/crowdsense/`, following `configs/settings.yaml`.
"""))

cells.append(code(r"""SOURCE = "data/demo_videos/MOT20-01-raw.webm"  # video file, camera number (0 for the first camera) or stream URL
REALTIME = True              # video files: play at their real speed and skip frames when the pipeline falls behind
LOOP = True                  # video files: start again at the end
CAMERA_YAML = ""             # calibrated camera file from configs/cameras (floor homography and zones), if any
CAMERA_HEIGHT_M = None       # or the camera height above the floor in metres ...
CAMERA_TILT_DEG = None       # ... and how far it looks down in degrees (0 for horizontal)
CALIB_SECONDS = 4.0          # without those, the floor is estimated from the people seen in the first seconds
HFOV_DEG = 60.0              # horizontal field of view of the camera, assumed for the floor
PERSON_HEIGHT_M = 1.70       # assumed height of a standing person
MAX_FLOOR_M_PER_PX = 0.15    # the estimated zone ends where one pixel covers more floor than this (metres)
SHOW = "window"              # window (separate window with keys), notebook (in the cell output, slower) or none
WINDOW_WIDTH = 1600          # initial window width in pixels (the dashboard is 1920 x 1080)
RUN_SECONDS = 0.0            # stop after this many seconds, 0 to run until stopped
TIMELINE_SECONDS = 60.0      # time shown on the timeline
RUN_NAME = "auto"            # auto picks the finished run with the best minival AP50, or give a run folder name
RUNS_DIR = "runs/detector"
SETTINGS = "configs/settings.yaml"
DETECT_SIZE = 0              # long side of the network input in pixels, 0 for the size recommended by the model card
OUT_DIR = "runs/live"        # snapshots, the last dashboard and the log of the session
DEVICE = "cuda"
""", metadata={"tags": ["parameters"]}))

cells.append(code(r"""import bisect
import json
import os
import platform
import sys
import threading
import time
import urllib.request
from collections import deque
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from matplotlib import font_manager
from matplotlib.path import Path as MplPath
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial import cKDTree

try:
    from IPython.display import Image as NbImage, display
except ImportError:  # plain Python
    NbImage, display = None, print


""" + shared("find_root") + r"""


root = find_root()
out_dir = root / OUT_DIR
out_dir.mkdir(parents=True, exist_ok=True)
dev = torch.device(DEVICE if DEVICE != "cuda" or torch.cuda.is_available() else "cpu")
settings = yaml.safe_load((root / SETTINGS).read_text())
""" + shared("LEVELS", "LEVEL_HEX", "MOTIONS", "MOTION_HEX", "CONFLICT_HEX", "OUTSIDE_HEX") + r"""


""" + shared("hex2rgb", "hex2bgr") + r"""


# the default clip: a MOTChallenge preview video, downloaded when it is missing (as in notebook 05)
clip = root / str(SOURCE)
if str(SOURCE).endswith("-raw.webm") and "://" not in str(SOURCE) and not clip.exists():
    clip.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading https://motchallenge.net/sequenceVideos/{clip.name}")
    urllib.request.urlretrieve(f"https://motchallenge.net/sequenceVideos/{clip.name}", clip)

# the detector: the finished run with the best minival AP50, or RUN_NAME
runs = {d.name: json.loads((d / "summary.json").read_text())["minival_AP50"] for d in sorted((root / RUNS_DIR).iterdir())
        if (d / "summary.json").exists() and (d / "detector.torchscript.pt").exists()}
assert runs or RUN_NAME != "auto", f"no finished detector run in {RUNS_DIR}"
run_name = max(runs, key=runs.get) if RUN_NAME == "auto" else RUN_NAME
run_dir = root / RUNS_DIR / run_name
card = json.loads((run_dir / "model_card.json").read_text())
detector = torch.jit.load(str(run_dir / card["files"]["torchscript"]), map_location=dev).eval()
net = detector.net
SIZE = DETECT_SIZE or card["input"]["recommended_size"]
STRIDE, TOPK, THR = 4, card["output"]["K"], card["score_threshold"]
print(f"detector: run {run_name} (minival AP50 {card['metrics']['minival']['AP50']:.3f}) · input {SIZE} px · "
      f"score threshold {THR:.3f} · on {dev}")
"""))

cells.append(md(r"""## The pipeline
The next four cells are **copied from notebook 05** when this notebook is generated (`scripts/make_live_notebook.py`),
so both run exactly the same code: the detector and its decoding, the floor (camera model, estimate from the people,
zone), the placeholder tracker, speeds and metrics, and the dashboard. Notebook 05 explains each step. To change them,
edit `scripts/make_demo_notebook.py` and run `scripts/make_live_notebook.py`, which regenerates both notebooks.
"""))

cells.append(code(shared("letterbox", "to_input", "network", "decode", "remove_second_boxes", "detect")))
cells.append(code(shared("foot_points", "FloorMap", "GroundCamera", "standing", "calibrate_from_people", "polygon_area",
                         "merged", "Zone", "visible_floor_zone", "load_camera_yaml", "floor_from_people", "grid_step")))
cells.append(code(shared("PlaceholderTracker", "SpeedEstimator", "classify", "level_of", "METRICS", "local_densities",
                         "zone_metrics", "zone_level", "Smoother", "CrowdPipeline")))
cells.append(code(shared("PW", "FONT", "FONT_B", "_fonts", "_text_cache", "text_patch", "draw_texts", "panel_geometry",
                         "fit", "static_overlay", "PlanView", "METRIC_ROWS", "metric_bar", "panel_detections",
                         "panel_heatmap", "draw_timeline", "render")))

# --------------------------------------------------------------------------------------------------------------------
cells.append(md(r"""## Live video
- **Frames.** A background thread reads the source and keeps only the newest frame. When the pipeline is slower than
  the source, frames are skipped instead of queueing up, so the dashboard always shows the present moment. A video
  file is played at its own frame rate and loops, like a camera that never stops (`REALTIME = False` processes every
  frame instead, as fast as possible). The tracker uses the time of each frame: its position in the video for files,
  its arrival time for cameras and streams.
- **Detector in parallel.** A second thread runs the detector on the next frame while the main thread draws the
  dashboard of the previous one. On a laptop this keeps the frame rate up: under a light load the GPU lowers its clock
  to save power, and the detector then takes 3 to 4 times longer (about 25 ms instead of 7 ms on the RTX 4070 laptop).
- **Display.** An OpenCV window (WSLg puts it on the Windows desktop), or a picture in the cell output.
- **Floor.** From the camera file, from the camera height and tilt, or estimated from the people: their detections are
  pooled five times per second, and once `CALIB_SECONDS` of footage are in, the estimate of notebook 05 is tried every
  second until it succeeds. Meanwhile the dashboard shows which people can be used for it (upright and fully in view).
"""))

cells.append(code(r"""WEBCAM_HELP = '''cannot open camera {n}.
Under WSL2 (Linux on Windows), Linux does not see the laptop camera. Instead:
  - use a phone as the camera: install an IP camera app (for example IP Webcam on Android), connect the phone to the
    same Wi-Fi as this computer and set SOURCE to the address the app shows, like "http://192.168.1.23:8080/video";
  - or run this notebook with Python on Windows, where SOURCE = 0 is the laptop camera;
  - or play a video file in real time, like SOURCE = "data/demo_videos/MOT20-01-raw.webm".'''


def open_source(source):
    # What SOURCE is: ("camera", index, label), ("stream", url, label) or ("file", path, label). The label is shown on
    # the dashboard; for a stream it leaves out any user name and password in the address.
    if isinstance(source, int) or str(source).strip().isdigit():
        return "camera", int(source), f"camera {int(source)}"
    source = str(source)
    if "://" in source:
        u = urlsplit(source)
        return "stream", source, f"{u.scheme}://{u.hostname}{f':{u.port}' if u.port else ''}{u.path}"
    path = Path(source) if Path(source).is_absolute() else root / source
    if not path.exists():
        raise FileNotFoundError(f"video not found: {path}")
    return "file", str(path), path.name


class Latest:
    # A one-slot mailbox between two threads. get() waits for an item newer than the one it returned last. put()
    # replaces the item, so a slow reader skips items (counted in .skipped) instead of falling behind; with keep_all,
    # put() waits instead until the previous item was taken, and nothing is skipped.

    def __init__(self, keep_all=False):
        self.cond, self.item, self.keep_all, self.closed = threading.Condition(), None, keep_all, False
        self.seq = self.taken = self.skipped = 0

    def put(self, item, stop=None):
        with self.cond:
            while self.keep_all and self.seq > self.taken and not (stop is not None and stop.is_set()):
                self.cond.wait(0.1)
            self.item, self.seq = item, self.seq + 1
            self.cond.notify_all()

    def get(self, timeout):
        with self.cond:
            self.cond.wait_for(lambda: self.seq > self.taken or self.closed, timeout)
            if self.seq == self.taken:
                return None
            self.skipped += self.seq - self.taken - 1
            self.taken = self.seq
            self.cond.notify_all()
            return self.item

    def drop(self):
        # forget what is in it (after a pause), without counting it as skipped
        with self.cond:
            self.taken = self.seq

    def close(self):
        with self.cond:
            self.closed = True
            self.cond.notify_all()

    @property
    def done(self):
        return self.closed and self.seq == self.taken


class FrameSource:
    # Frames from a camera, a stream or a video file, read by a background thread that keeps only the newest one.
    # Frame times are in seconds: the position in the video for files (continued when the video loops), the arrival
    # time for cameras and streams.

    def __init__(self, source, realtime=True, loop=True):
        self.kind, self.where, self.label = open_source(source)
        if self.kind == "stream":   # give up after 10 s instead of hanging on a wrong address
            self.cap = cv2.VideoCapture(self.where, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000,
                                                                       cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10000])
        else:
            self.cap = cv2.VideoCapture(self.where)
        if not self.cap.isOpened():
            if self.kind == "camera":
                if "microsoft" in platform.uname().release.lower():   # WSL
                    raise RuntimeError(WEBCAM_HELP.format(n=self.where))
                raise RuntimeError(f"cannot open camera {self.where}: is it connected and not used by another program? "
                                   "Other cameras have other numbers (1, 2, ...).")
            raise RuntimeError(f"cannot open {self.label}" + (" (is the camera app running, on the same network?)"
                                                              if self.kind == "stream" else ""))
        if self.kind == "camera":
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if 1 <= fps <= 240 else 25.0
        self.loop, self.threaded = loop and self.kind == "file", realtime or self.kind != "file"
        self.i, self.offset, self.restarts, self.t0 = 0, 0.0, 0, time.perf_counter()
        first = self._next()
        if first is None:
            raise RuntimeError(f"cannot read a frame from {self.label}")
        self.H, self.W = first[0].shape[:2]
        self.frames = Latest()
        self.frames.put((*first, 0))
        self.paused_at, self.paused_total, self.thread, self._stop = None, 0.0, None, threading.Event()

    def _next(self):
        # the next frame and its time, or None at the end (a looping video file starts again)
        ok, frame = self.cap.read()
        if self.kind != "file":
            return (frame, time.perf_counter() - self.t0) if ok else None
        if not ok and self.loop and self.i > 0:
            self.cap.release()
            self.cap = cv2.VideoCapture(self.where)
            self.offset, self.i, self.restarts = self.offset + self.i / self.fps, 0, self.restarts + 1
            ok, frame = self.cap.read()
        if not ok:
            return None
        self.i += 1
        return frame, self.offset + (self.i - 1) / self.fps

    def start(self):
        self.wall0 = time.perf_counter()   # video files: the first frame is due now
        if self.threaded:
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()

    def _run(self):
        failures = 0
        try:
            while not self._stop.is_set():
                got = self._next()
                if got is None:
                    failures += 1
                    if self.kind == "file" or failures > 100:   # end of the file, or no frame for about 5 s
                        break
                    self._stop.wait(0.05)
                    continue
                failures = 0
                if self.kind == "file":   # wait until the frame is due (the clock stands still while paused)
                    while not self._stop.is_set():
                        delay = self.wall0 + self.paused_total + got[1] - time.perf_counter()
                        if self.paused_at is None and delay <= 0:
                            break
                        self._stop.wait(0.02 if self.paused_at is not None else min(delay, 0.05))
                self.frames.put((*got, self.restarts))
        finally:
            self.frames.close()
            self.cap.release()

    def read(self, timeout=0.1):
        # The newest frame not read yet, as (frame, t, restarts), or None when none came within `timeout` seconds.
        if self.thread is None:   # REALTIME = False: every frame in turn
            if self.frames.seq > self.frames.taken:
                return self.frames.get(0)
            got = None if self.frames.closed else self._next()
            if got is None:
                self.frames.close()
                return None
            return (*got, self.restarts)
        return self.frames.get(timeout)

    @property
    def ended(self):
        return self.frames.done

    def pause(self, paused):
        # A video file waits while paused; a camera or stream keeps running and what it sends meanwhile is dropped.
        now = time.perf_counter()
        if paused and self.paused_at is None:
            self.paused_at = now
        elif not paused and self.paused_at is not None:
            self.paused_total += now - self.paused_at
            self.paused_at = None
            if self.threaded:
                self.frames.drop()

    def close(self):
        self._stop.set()
        if self.thread is not None:
            self.thread.join(timeout=2)   # the thread releases the capture when it stops
        else:
            self.cap.release()


class DetectorThread:
    # Runs the detector in its own thread, so the GPU works on the next frame while the main thread draws the
    # dashboard of the previous one. This matters on laptops: under a light load (one small frame every 40 ms) the
    # GPU lowers its clock to save power and the detector gets 3 to 4 times slower; without the overlap the frame rate
    # would drop with it. Live: always the newest frame. REALTIME = False: every frame in turn, none skipped.
    # Items: (frame, t, restarts, detections, detector seconds).

    def __init__(self, src):
        self.src, self.out, self.error, self._stop = src, Latest(keep_all=not src.threaded), None, threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.src.start()
        self.thread.start()

    def _run(self):
        try:
            while not self._stop.is_set():
                got = self.src.read(timeout=0.1)
                if got is None:
                    if self.src.ended:
                        break
                    continue
                t0 = time.perf_counter()
                det = detect(got[0])
                self.out.put((*got, det, time.perf_counter() - t0), self._stop)
        except Exception as e:   # raised again in the main thread
            self.error = e
        finally:
            self.out.close()

    def read(self, timeout=0.1):
        return self.out.get(timeout)

    @property
    def ended(self):
        return self.out.done

    @property
    def skipped(self):   # frames of the source that were never shown
        return self.src.frames.skipped + self.out.skipped

    def pause(self, paused):
        self.src.pause(paused)
        if not paused and not self.out.keep_all:
            self.out.drop()

    def close(self):
        self._stop.set()
        self.thread.join(timeout=2)
        self.src.close()


class Display:
    # Shows the dashboard. "window": an OpenCV window that also takes the keys; "notebook": a picture in the cell
    # output, updated about 8 times per second; "none": nothing (for tests; the last dashboard is still saved).
    KEYS = {ord("q"): "quit", 27: "quit", ord(" "): "pause", ord("s"): "snapshot", ord("r"): "refloor",
            ord("f"): "fullscreen"}
    HINT = {"window": "keys: q stop · space pause · s snapshot · r new floor · f full screen",
            "notebook": "stop with the Interrupt button of the notebook", "none": ""}

    def __init__(self, mode, width, title="CrowdSense live"):
        assert mode in self.HINT, f'SHOW must be "window", "notebook" or "none", not {mode!r}'
        self.mode, self.title, self.full, self.last, self.hint = mode, title, False, 0.0, self.HINT[mode]
        if mode == "window":
            if sys.platform.startswith("linux"):
                if not os.environ.get("DISPLAY") and Path("/mnt/wslg/.X11-unix/X0").exists():
                    os.environ["DISPLAY"] = ":0"    # WSLg: Linux windows appear on the Windows desktop
                d = os.environ.get("DISPLAY", "")
                if not d or (d.startswith(":") and not Path(f"/tmp/.X11-unix/X{d[1:].split('.')[0]}").exists()):
                    raise RuntimeError('no screen to open a window on: use SHOW = "notebook"')
            cv2.namedWindow(title, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
            cv2.resizeWindow(title, width, width * 9 // 16)
        elif mode == "notebook":
            assert NbImage is not None, 'SHOW = "notebook" needs Jupyter'
            self.handle = display(NbImage(data=self.jpeg(np.zeros((90, 160, 3), np.uint8)), format="jpeg"),
                                  display_id=True)

    @staticmethod
    def jpeg(img):
        return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()

    def show(self, img):
        # Shows a dashboard; returns what a key pressed in the window asks for ("quit" also when it was closed).
        if self.mode == "window":
            cv2.imshow(self.title, img)
            return self.poll()
        if self.mode == "notebook" and time.perf_counter() - self.last >= 0.12:
            small = cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA)
            self.handle.update(NbImage(data=self.jpeg(small), format="jpeg"))
            self.last = time.perf_counter()
        return None

    def poll(self):
        if self.mode != "window":
            return None
        key = cv2.waitKey(1)
        try:
            closed = cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:
            closed = True
        if closed:
            return "quit"
        action = self.KEYS.get(key & 0xFF) if key >= 0 else None
        if action == "fullscreen":
            self.full = not self.full
            cv2.setWindowProperty(self.title, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if self.full else cv2.WINDOW_NORMAL)
            return None
        return action

    def close(self):
        if self.mode == "window":
            cv2.destroyWindow(self.title)
            cv2.waitKey(1)


def floor_from_camera(height_m, tilt_deg, img_w, img_h):
    # Floor and zone from a known camera height and downward tilt (and HFOV_DEG). The zone is the visible floor up to
    # where one pixel covers more than MAX_FLOOR_M_PER_PX of floor, at most 40 m away.
    cam = GroundCamera(img_w, img_h, np.radians(tilt_deg), height_m)
    assert cam.horizon < 0.8 * img_h, f"with a tilt of {tilt_deg:g}° the camera sees almost no floor"
    floor = cam.floor_map()
    zones = [visible_floor_zone(floor, np.zeros((0, 2)), img_w, img_h)]
    return floor, zones, f"floor from the given camera: {height_m:g} m high, {tilt_deg:g}° down (FOV {HFOV_DEG:g}°)"


def render_calibrating(frame, det, geo, hist, info, status):
    # The dashboard until the floor is known: the detections (blue = upright and fully in view, the people the floor
    # estimate uses), the heatmap, the progress of the estimate and the number of people detected.
    canvas, texts, boxes = np.zeros((2 * PH, 2 * PW, 3), np.uint8), [], det["boxes"]
    people = [{"box": b, "feet": f, "in_zone": bool(u), "motion": "walking", "from_head": False, "conflict": False}
              for b, f, u in zip(boxes, foot_points(boxes), standing(boxes, frame.shape[0]))]
    base = fit(frame, geo)
    p1 = panel_detections(frame, people, geo, None, base)
    cv2.rectangle(p1, (14, 50), (310, 96), (110, 110, 110), -1)
    texts.append((26, 57, "FINDING FLOOR", 26, (245, 245, 245), True))
    cv2.rectangle(p1, (PW - 470, PH - 40), (PW - 10, PH - 10), (18, 18, 18), -1)
    for dx, (label, hx) in zip((0, 230), [("upright, fully in view", MOTION_HEX["walking"]), ("other people", OUTSIDE_HEX)]):
        cv2.rectangle(p1, (PW - 460 + dx, PH - 31), (PW - 448 + dx, PH - 19), hex2bgr(hx), -1)
        texts.append((PW - 442 + dx, PH - 35, label, 15, (230, 230, 230), False))
    canvas[:PH, :PW] = p1
    canvas[:PH, PW:] = panel_heatmap(frame, det, geo, base)
    texts.append((PW + 14, PH - 30, f"{len(boxes)} peaks above the score threshold {THR:.2f} (cyan circles)",
                  15, (230, 230, 230), False))
    canvas[PH:, :PW] = 24
    for k, line in enumerate(status):
        texts.append((40, PH + 76 + 36 * k, line, 21 if k == 0 else 17, (240, 240, 240) if k == 0 else (190, 190, 190),
                      k == 0))
    X, Y = PW, PH
    cv2.rectangle(canvas, (X + 30, Y + 56), (X + 300, Y + 128), (110, 110, 110), -1)
    texts += [(X + 44, Y + 70, "no level yet", 30, (245, 245, 245), True),
              (X + 324, Y + 56, f"{len(boxes)} people detected", 24, (235, 235, 235), True),
              (X + 324, Y + 92, "the metrics need the floor in metres", 17, (190, 190, 190), False)]
    draw_timeline(canvas, texts, hist, X + 40, Y + 408, 880, 68)
    cv2.line(canvas, (PW, 0), (PW, 2 * PH), (70, 70, 70), 2)
    cv2.line(canvas, (0, PH), (2 * PW, PH), (70, 70, 70), 2)
    texts += [(14, 9, "1 · Detections", 20, (255, 255, 255), True),
              (PW + 14, 9, "2 · What the network sees: centre heatmap", 20, (255, 255, 255), True),
              (14, PH + 9, "3 · Finding the floor", 20, (255, 255, 255), True),
              (PW + 14, PH + 9, "4 · Crowd level", 20, (255, 255, 255), True),
              (PW + 14, 2 * PH - 48, info[0], 14, (160, 160, 160), False),
              (PW + 14, 2 * PH - 26, info[1], 14, (160, 160, 160), False)]
    return draw_texts(canvas, texts)
"""))

cells.append(code(r"""class LiveDemo:
    # The live loop: newest frame -> detector -> floor estimate (until there is a floor) -> pipeline -> dashboard.

    def __init__(self, source):
        self.src = FrameSource(source, REALTIME, LOOP)
        self.W, self.H = self.src.W, self.src.H
        self.geo = panel_geometry(self.W, self.H)
        self.mot = self.src.label.upper().startswith("MOT")      # MOTChallenge footage: show its licence
        self.hist = {"t": [], "count": [], "level": [], "duration": TIMELINE_SECONDS,
                     "label": f"people over the last {TIMELINE_SECONDS:g} s"}
        self.timing = {k: deque(maxlen=60) for k in ("detector", "pipeline", "drawing", "shown")}
        self.log, self.restarts, self.flash, self.dash, self.found_after = [], 0, ("", 0.0), None, None
        self.refloor()
        if CAMERA_YAML:
            floor, zones = load_camera_yaml(root / CAMERA_YAML, self.W, self.H)
            self.set_floor(floor, zones, f"floor from {CAMERA_YAML}", f"floor from {Path(CAMERA_YAML).name}")
        elif CAMERA_HEIGHT_M is not None and CAMERA_TILT_DEG is not None:
            self.set_floor(*floor_from_camera(CAMERA_HEIGHT_M, CAMERA_TILT_DEG, self.W, self.H),
                           "floor from the given camera")

    def refloor(self):
        # forget the floor and estimate it again from the people
        self.floor, self.pool, self.calib_t0, self.calib_try, self.calib_msg = None, deque(), None, -np.inf, ""

    def set_floor(self, floor, zones, note, kind):
        self.floor, self.zones, self.floor_note, self.floor_kind = floor, zones, note, kind
        self.step = grid_step(zones)
        self.pipe = CrowdPipeline(floor, zones, self.H)
        self.overlay, self.plan = static_overlay(floor, zones, self.geo, self.step), PlanView(zones, self.step)
        print(f"{note} · zone {sum(z.area for z in zones):.0f} m²")

    def find_floor(self, t, boxes):
        # Pools the detections 5 times per second (the last 30 s) and, once CALIB_SECONDS of footage are in, tries to
        # estimate the floor from them every second. Returns the progress lines for the dashboard.
        if self.calib_t0 is None:
            self.calib_t0 = t
        if not self.pool or t - self.pool[-1][0] >= 0.2:
            self.pool.append((t, boxes, int(standing(boxes, self.H).sum())))
            while t - self.pool[0][0] > 30:
                self.pool.popleft()
        seen = t - self.calib_t0
        if seen >= CALIB_SECONDS and t - self.calib_try >= 1.0:
            self.calib_try = t
            try:
                floor, zones, note = floor_from_people(np.concatenate([b for _, b, _ in self.pool]), self.W, self.H)
                self.set_floor(floor, zones, note, "floor estimated from the people")
                self.found_after = seen
                return []
            except AssertionError as e:
                self.calib_msg = str(e).split(":")[0]
        n_up = sum(n for _, _, n in self.pool)
        return ["Estimating the floor from the people (for distances in metres)",
                f"footage so far: {seen:.1f} s (at least {CALIB_SECONDS:g} s)",
                f"upright people fully in view: {n_up} boxes pooled over {t - self.pool[0][0]:.0f} s (at least 10 needed)",
                f"last try: {self.calib_msg}" if self.calib_msg else "first try once the footage is in",
                "",
                "Works best with the camera above head height, looking down at",
                "people at different distances from it. Or give the floor:",
                "CAMERA_YAML, or CAMERA_HEIGHT_M and CAMERA_TILT_DEG."]

    def process(self, frame, t, restarts, det, det_s):
        # One frame (already through the detector) through the rest of the pipeline; returns the dashboard.
        if restarts != self.restarts:   # the video file started again: no tracks across the jump
            self.restarts = restarts
            if self.floor is not None:
                self.pipe.reset()
        t1 = time.perf_counter()
        status = self.find_floor(t, det["boxes"]) if self.floor is None else None
        if self.floor is not None:
            people, zstate, worst = self.pipe.step(t, det)
        t2 = time.perf_counter()

        h = self.hist   # the timeline: the last TIMELINE_SECONDS, the present at the right edge
        h["t"].append(t)
        h["count"].append(worst["count"] if self.floor is not None else len(det["boxes"]))
        h["level"].append(worst["level"] if self.floor is not None else None)
        h["start"] = t - TIMELINE_SECONDS
        old = bisect.bisect_left(h["t"], h["start"])
        if old:
            for k in ("t", "count", "level"):
                del h[k][:old]

        tm = self.timing
        tm["detector"].append(det_s)
        tm["pipeline"].append(t2 - t1)
        shown = tm["shown"]
        fps = (len(shown) - 1) / (shown[-1] - shown[0]) if len(shown) > 1 else 0.0
        info = (f"live on this computer: {fps:.0f} frames/s on screen · detector {1000 * np.median(tm['detector']):.1f} ms"
                f" (in parallel) · floor, tracking and metrics {1000 * np.median(tm['pipeline']):.1f} ms · drawing "
                f"{1000 * np.median(tm['drawing']) if tm['drawing'] else 0:.0f} ms",
                f"{self.src.label} · run {run_name} · {'finding the floor' if self.floor is None else self.floor_kind}"
                + (" · footage © MOTChallenge, CC BY-NC-SA 3.0" if self.mot else ""))
        if self.floor is None:
            dash = render_calibrating(frame, det, self.geo, self.hist, info, status)
        else:
            dash = render(frame, det, people, self.zones, zstate, self.geo, self.overlay, self.plan, self.hist, info,
                          self.step)
        extra = []
        if self.view.hint:
            width = text_patch(self.view.hint, 14, (150, 150, 150), False)[0].shape[1]
            extra.append((2 * PW - 16 - width, PH + 14, self.view.hint, 14, (150, 150, 150), False))
        if time.perf_counter() < self.flash[1]:
            extra.append((14, 2 * PH - 56, self.flash[0], 17, (255, 214, 102), True))
        draw_texts(dash, extra)
        t3 = time.perf_counter()
        tm["drawing"].append(t3 - t2)

        row = {"time_s": t3 - self.t_start, "video_t": t, "detected": len(det["boxes"]),
               "detector_ms": 1000 * det_s, "pipeline_ms": 1000 * (t2 - t1), "drawing_ms": 1000 * (t3 - t2)}
        if self.floor is not None:
            row.update(count=worst["count"], density=worst["density"], local_density=worst["local_density"],
                       proximity=worst["proximity"],
                       occupancy=worst["occupancy"], level=worst["level"], driven_by=" and ".join(worst["drivers"]),
                       **{f"n_{k}": worst["motions"][k] for k in MOTIONS})
        self.log.append(row)
        return dash

    @staticmethod
    def paused(dash):
        img = dash.copy()
        cv2.rectangle(img, (PW - 400, 50), (PW - 14, 96), (40, 40, 40), -1)
        return draw_texts(img, [(PW - 386, 58, "PAUSED · space to go on", 22, (255, 255, 255), True)])

    def run(self):
        # The loop, until q / Esc / the window is closed, RUN_SECONDS, the end of a video that does not loop, or an
        # interrupt. Returns the log of every frame.
        for _ in range(3):   # warm up the detector: the first calls of a TorchScript model are slow
            detect(np.zeros((self.H, self.W, 3), np.uint8))
        self.view, self.stage = Display(SHOW, WINDOW_WIDTH), DetectorThread(self.src)
        print(f"{self.src.label}: {self.W}x{self.H}" + (f" @ {self.src.fps:g} fps" if self.src.kind == "file" else "")
              + {"window": " · dashboard in a separate window (click it, then: q stop, space pause, s snapshot, "
                           "r new floor, f full screen)",
                 "notebook": " · dashboard below (stop with the Interrupt button)", "none": " · no display"}[SHOW])
        self.t_start = time.perf_counter()
        self.stage.start()
        paused, last_frame = False, time.perf_counter()
        try:
            while not RUN_SECONDS or time.perf_counter() - self.t_start < RUN_SECONDS:
                got = None if paused else self.stage.read(timeout=0.1)
                if got is not None:
                    last_frame = time.perf_counter()
                    self.dash = self.process(*got)
                    action = self.view.show(self.dash)
                    self.timing["shown"].append(time.perf_counter())
                else:
                    if self.stage.error is not None:
                        raise self.stage.error
                    if self.stage.ended:
                        print("the video ended" if self.src.kind == "file" else f"{self.src.label} stopped sending frames")
                        break
                    if not paused and time.perf_counter() - last_frame > 10:
                        print(f"no frames from {self.src.label} for 10 s: stopped")
                        break
                    action = self.view.poll()
                    if paused:
                        time.sleep(0.03)
                if action == "quit":
                    break
                if action == "pause" and self.dash is not None:
                    paused = not paused
                    self.stage.pause(paused)
                    if paused:
                        self.view.show(self.paused(self.dash))
                    last_frame = time.perf_counter()
                elif action == "snapshot" and self.dash is not None:
                    path = out_dir / f"live_{datetime.now():%Y%m%d_%H%M%S}.png"
                    cv2.imwrite(str(path), self.dash)
                    self.flash = (f"snapshot saved: {path.name}", time.perf_counter() + 3)
                    print(f"snapshot: {path}")
                elif action == "refloor":
                    self.refloor()
                    self.flash = ("estimating the floor again", time.perf_counter() + 3)
        except KeyboardInterrupt:
            print("stopped")
        finally:
            self.stage.close()
            self.view.close()
        return self.finish()

    def finish(self):
        # Summary of the session; saves the last dashboard and the log.
        log = pd.DataFrame(self.log)
        if not len(log):
            print("no frame was processed")
            return log
        log.to_csv(out_dir / "live_log.csv", index=False)
        cv2.imwrite(str(out_dir / "live_last.png"), self.dash)
        dur, skipped = log.time_s.iloc[-1], self.stage.skipped
        print(f"session: {dur:.1f} s · {len(log)} frames processed ({len(log) / max(dur, 1e-9):.1f} per second) · "
              f"source frames skipped to stay live: {skipped} of {len(log) + skipped} ({skipped / (len(log) + skipped):.0%})"
              + (f" · video restarts: {self.src.restarts}" if self.src.loop else ""))
        print(f"median per frame: detector {log.detector_ms.median():.1f} ms · floor, tracking and metrics "
              f"{log.pipeline_ms.median():.1f} ms · drawing {log.drawing_ms.median():.1f} ms")
        if self.floor is not None:
            print(self.floor_note + (f" (after {self.found_after:.1f} s)" if self.found_after is not None else ""))
            lv = log["level"].dropna()
            print("share of the time per level, once the floor was known: "
                  + " · ".join(f"{l} {(lv == l).mean():.0%}" for l in LEVELS if (lv == l).any()))
        else:
            print("the floor was not found" + (f": {self.calib_msg}" if self.calib_msg else ""))
        print(f"saved in {OUT_DIR}: live_last.png (the last dashboard), live_log.csv (every frame)")
        return log
"""))

cells.append(md(r"""## Run
| key (in the window) | |
|---|---|
| **q** or **Esc** | stop (closing the window also stops) |
| **space** | pause and go on (a video file waits; a camera keeps running) |
| **s** | save the dashboard as a picture in `OUT_DIR` |
| **r** | estimate the floor again from the people (after moving the camera) |
| **f** | full screen on and off |

At the end, a summary of the session is printed, and the last dashboard (`live_last.png`) and a log of every frame
(`live_log.csv`: people, metrics, level, timings) are saved in `OUT_DIR`.
"""))

cells.append(code(r"""demo = LiveDemo(SOURCE)
log = demo.run()
if demo.dash is not None:
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.imshow(cv2.cvtColor(demo.dash, cv2.COLOR_BGR2RGB))
    ax.set_title("the last dashboard of the session")
    ax.axis("off")
    fig.tight_layout()
    plt.show()
"""))

nb = nbformat.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
for k, c in enumerate(nb.cells):
    c["id"] = f"live-{k:03d}"
nbformat.validate(nb)
for c in nb.cells:
    if c.cell_type == "code":
        compile(c.source, "<cell>", "exec")
nbformat.write(nb, OUT)
print(f"wrote {OUT.relative_to(ROOT)}: {len(nb.cells)} cells")
