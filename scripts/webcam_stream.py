from __future__ import annotations

import argparse
import os
import signal
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

BOUNDARY = "frame"


class Camera:
    """Reads the camera in a background thread and keeps the newest frame as JPEG."""

    def __init__(self, source, width: int, height: int, fps: int, quality: int, backend: str = "auto"):
        src = int(source) if str(source).isdigit() else source
        backends = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}
        if backend == "auto":
            backend = "dshow" if os.name == "nt" and isinstance(src, int) else "any"
        backend = backends[backend]
        self.cap = cv2.VideoCapture(src, backend)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open camera {source}")
        if isinstance(src, int):
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.is_file = not isinstance(src, int)
        self.period = 1.0 / max(fps, 1)
        self.quality = quality
        self.jpeg, self.seq = b"", 0
        self.blank, self.warned = 0, False
        self.cond = threading.Condition()
        ok, frame = self.cap.read()
        if not ok:
            raise SystemExit(f"camera {source} opened but gives no picture (in use by another program?)")
        self.size = frame.shape[1], frame.shape[0]
        self._publish(frame)
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def close(self):
        # Stop the reader before releasing the camera: releasing it during a read crashes OpenCV.
        self.stopping.set()
        self.thread.join(timeout=2.0)
        self.cap.release()

    def _publish(self, frame):
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if ok:
            with self.cond:
                self.jpeg, self.seq = buf.tobytes(), self.seq + 1
                self.cond.notify_all()

    def _run(self):
        while not self.stopping.is_set():
            t0 = time.perf_counter()
            ok, frame = self.cap.read()
            if not ok:
                if self.is_file:                       # a video file (for testing): start again
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                time.sleep(0.05)
                continue
            self._publish(frame)
            self._check_blank(frame)
            if self.is_file:                           # play files at their frame rate, cameras pace themselves
                time.sleep(max(0.0, self.period - (time.perf_counter() - t0)))

    def _check_blank(self, frame):
        # A picture of one flat colour for 3 s is a blocked camera, not a dark room.
        self.blank = self.blank + 1 if int(frame.max()) - int(frame.min()) < 8 else 0
        if self.blank >= 90 and not self.warned:
            self.warned = True
            print("WARNING: the camera sends a blank picture (one flat colour). Check the privacy shutter or camera "
                  "switch on the laptop, a camera privacy mode in the vendor app (e.g. Lenovo Vantage), or try "
                  "--backend msmf.", flush=True)

    def wait_newer(self, seq: int, timeout: float = 2.0):
        with self.cond:
            self.cond.wait_for(lambda: self.seq != seq, timeout=timeout)
            return self.seq, self.jpeg


def make_handler(camera: Camera):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.split("?")[0] == "/video":
                self.send_response(200)
                self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                seq = -1
                try:
                    while True:
                        seq, jpeg = camera.wait_newer(seq)
                        self.wfile.write(f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                                         f"Content-Length: {len(jpeg)}\r\n\r\n".encode() + jpeg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass                               # the viewer went away
            elif self.path == "/":
                page = (f"<html><body style='margin:0;background:#111'><img src='/video' "
                        f"style='max-width:100%'></body></html>").encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(page)))
                self.end_headers()
                self.wfile.write(page)
            else:
                self.send_error(404)

        def log_message(self, fmt, *args):            # one line per viewer instead of per request
            if args and "/video" in str(args[0]):       # args[0] is the request line, or the status code on errors
                print(f"viewer {self.client_address[0]} connected", flush=True)

    return Handler


def addresses() -> list[str]:
    try:
        return sorted({a for a in socket.gethostbyname_ex(socket.gethostname())[2] if not a.startswith("127.")})
    except OSError:
        return []


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--camera", default="0", help="camera number (0 = first camera), or a video file for testing")
    p.add_argument("--host", default="0.0.0.0", help="address to listen on (default: all)")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--quality", type=int, default=85, help="JPEG quality 1-100")
    p.add_argument("--backend", default="auto", choices=["auto", "dshow", "msmf", "any"],
                   help="OpenCV camera backend (auto: DirectShow on Windows)")
    a = p.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))   # stop cleanly on kill too
    try:   # the port first: if it is taken, stop before the camera is opened
        server = ThreadingHTTPServer((a.host, a.port), None)
    except OSError as e:
        raise SystemExit(f"cannot listen on {a.host}:{a.port} ({e.strerror}): another program uses it, try --port")
    server.daemon_threads = True
    cam = Camera(a.camera, a.width, a.height, a.fps, a.quality, a.backend)
    server.RequestHandlerClass = make_handler(cam)
    hosts = addresses() if a.host == "0.0.0.0" else [a.host]
    print(f"camera {a.camera}: {cam.size[0]}x{cam.size[1]}")
    for h in hosts:
        print(f"  stream: http://{h}:{a.port}/video")
    check = "localhost" if a.host == "0.0.0.0" else a.host
    print(f"  check in a browser: http://{check}:{a.port}/  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped")
    finally:
        server.server_close()
        cam.close()


if __name__ == "__main__":
    main()
