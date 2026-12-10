"""Live web view of the G1 head RealSense D435i: color | colorized depth (aligned), as MJPEG over HTTP.

Read-only camera use; no robot I/O. Serves on the robot-network address only.
    http://<host>:<port>/          page with the live stream
    http://<host>:<port>/stream    MJPEG stream
    http://<host>:<port>/snapshot  saves one RGB-D frame (+ intrinsics) to logs/camera/<time>.npz and returns its path
    http://<host>:<port>/color.jpg   newest colour frame only, JPEG (the live real-robot UI polls it a few times a second)
    http://<host>:<port>/color.mjpg  colour only as MJPEG at --color-fps
    http://<host>:<port>/rgbd.npz    newest aligned RGB-D frame (rgb, depth_m, K) as npz bytes; nothing written on the robot
The camera has one user: while this runs, perception's capture goes through /snapshot (capture.sh) or /rgbd.npz.
Usage (system python3 on the Orin): python3 cam_stream.py --host <robot-network address> --port 8090
Overlay: depth (m) at the image centre (white cross), frame rate.
"""
import argparse, io, os, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import pyrealsense2 as rs

ap = argparse.ArgumentParser()
ap.add_argument("--host", required=True, help="robot-network address to serve on (not 0.0.0.0)")
ap.add_argument("--port", type=int, default=8090)
ap.add_argument("--max-depth", type=float, default=3.0, help="depth colormap range (m)")
ap.add_argument("--color-fps", type=float, default=5.0, help="rate of /color.mjpg (the UI polls /color.jpg itself)")
a = ap.parse_args()
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "camera")

pipe = rs.pipeline()
cfg = rs.config()
cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
prof = pipe.start(cfg)
scale = prof.get_device().first_depth_sensor().get_depth_scale()
align = rs.align(rs.stream.color)
intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]])
print(f"D435i color intrinsics: fx={intr.fx:.1f} fy={intr.fy:.1f} cx={intr.ppx:.1f} cy={intr.ppy:.1f}; depth scale {scale}", flush=True)

lock = threading.Lock()
latest = {"jpg": None, "bgr": None, "depth_m": None, "n": 0}
color_cache = {"n": -1, "jpg": None}


def color_jpg():
    """JPEG of the newest colour frame, encoded once per frame and only when asked for."""
    with lock:
        n, bgr, c = latest["n"], latest["bgr"], dict(color_cache)
    if bgr is None:
        return None
    if c["n"] == n:
        return c["jpg"]
    ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        return c["jpg"]
    with lock:
        color_cache.update(n=n, jpg=jpg.tobytes())
    return jpg.tobytes()

def grab_loop():
    n, t0, fps = 0, time.time(), 0.0
    while True:
        fr = align.process(pipe.wait_for_frames())
        c, d = fr.get_color_frame(), fr.get_depth_frame()
        if not c or not d:
            continue
        bgr = np.asanyarray(c.get_data()).copy()
        depth_m = np.asanyarray(d.get_data()).astype(np.float32) * scale
        dvis = cv2.applyColorMap((np.clip(depth_m / a.max_depth, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        dvis[depth_m == 0] = 0
        h, w = depth_m.shape
        zc = float(np.median(depth_m[h//2-3:h//2+4, w//2-3:w//2+4][depth_m[h//2-3:h//2+4, w//2-3:w//2+4] > 0])) \
            if (depth_m[h//2-3:h//2+4, w//2-3:w//2+4] > 0).any() else 0.0
        view = np.hstack([bgr, dvis])
        for x0 in (0, w):
            cv2.drawMarker(view, (x0 + w//2, h//2), (255, 255, 255), cv2.MARKER_CROSS, 20, 2)
        cv2.putText(view, f"centre depth {zc:.2f} m   {fps:.0f} fps", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        ok, jpg = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with lock:
            latest.update(jpg=jpg.tobytes() if ok else latest["jpg"], bgr=bgr, depth_m=depth_m, n=latest["n"] + 1)
        n += 1
        if time.time() - t0 >= 1.0:
            fps, n, t0 = n / (time.time() - t0), 0, time.time()

PAGE = (b"<html><body style='background:#111;color:#ddd;font-family:sans-serif'>"
        b"<h3>G1 head D435i: color | depth (0-3 m)</h3><img src='/stream' style='max-width:100%'>"
        b"<p><a style='color:#8cf' href='/snapshot'>save RGB-D snapshot</a></p></body></html>")

class H(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/":
            self.send_response(200); self.send_header("Content-Type", "text/html"); self.end_headers(); self.wfile.write(PAGE)
        elif self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame"); self.end_headers()
            try:
                while True:
                    with lock:
                        jpg = latest["jpg"]
                    if jpg:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                    time.sleep(1 / 15)
            except (BrokenPipeError, ConnectionResetError):
                pass
        elif self.path == "/color.jpg":
            jpg = color_jpg()
            if jpg is None:
                self.send_error(503, "no frame yet")
                return
            self.send_response(200); self.send_header("Content-Type", "image/jpeg"); self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(jpg))); self.end_headers(); self.wfile.write(jpg)
        elif self.path == "/color.mjpg":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame"); self.end_headers()
            try:
                while True:
                    jpg = color_jpg()
                    if jpg:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                    time.sleep(1 / max(a.color_fps, 0.5))
            except (BrokenPipeError, ConnectionResetError):
                pass
        elif self.path == "/rgbd.npz":
            with lock:
                bgr, dm = latest["bgr"], latest["depth_m"]
            if bgr is None:
                self.send_error(503, "no frame yet")
                return
            buf = io.BytesIO()
            np.savez_compressed(buf, rgb=bgr[..., ::-1], depth_m=dm, K=K, width=640, height=480, stamp=time.strftime("%Y%m%d_%H%M%S"))
            body = buf.getvalue()
            self.send_response(200); self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        elif self.path == "/snapshot":
            with lock:
                bgr, dm = latest["bgr"], latest["depth_m"]
            os.makedirs(OUT, exist_ok=True)
            p = os.path.join(OUT, time.strftime("%Y%m%d_%H%M%S") + ".npz")
            np.savez_compressed(p, rgb=bgr[..., ::-1], depth_m=dm, K=K, width=640, height=480)
            self.send_response(200); self.send_header("Content-Type", "text/plain"); self.end_headers()
            self.wfile.write(f"saved {p}\n".encode())
        else:
            self.send_error(404)

threading.Thread(target=grab_loop, daemon=True).start()
print(f"serving http://{a.host}:{a.port}/", flush=True)
ThreadingHTTPServer((a.host, a.port), H).serve_forever()
