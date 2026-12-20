"""
MachineMitra SafeZone: camera-based human safety guard.

ESP32-CAM (or the laptop webcam as a backup) -> this module -> person detection (YOLOv8n, offline)
-> "is a person inside the WARNING / DANGER zone of the machine?"

What makes it smarter than a normal "person detected" camera:
  1. Machine-aware: a person near a STOPPED machine is normal (maintenance), so no alarm,
     but the machine is BLOCKED from starting. A person near a RUNNING machine = alarm / stop.
  2. Two zones: WARNING (yellow) only warns, DANGER (red) stops the machine within ~0.5 s.
  3. Persistence: must be seen in 2 frames in a row (no single-frame false stops).
  4. Body-part aware: a hand/arm reaching into the conveyor counts (box overlap, not only feet).
  5. Fail-safe heartbeat: if the camera goes silent while the machine runs, the app is told
     "Safety camera offline" and the ESP32 stops trusting the old "clear" signal after 3 s.
  6. Near-miss log with a photo, plus a heat map of where people stand -> the safety officer
     can move a guard rail or mark the floor where most near-misses happen.
"""
import os, json, time, threading
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "models", "yolov8n_320.onnx")
ZONES_FILE = os.path.join(HERE, "vision_zones.json")
SNAP_DIR = os.path.join(HERE, "snapshots")
os.makedirs(SNAP_DIR, exist_ok=True)

DEFAULT_ZONES = {"warn": [0.15, 0.10, 0.85, 0.95], "danger": [0.35, 0.30, 0.65, 0.95]}   # x1,y1,x2,y2 (0..1)
HM_W, HM_H = 32, 24


def load_zones():
    try:
        with open(ZONES_FILE) as f:
            z = json.load(f)
        if all(k in z and len(z[k]) == 4 for k in ("warn", "danger")):
            return z
    except Exception:
        pass
    return dict(DEFAULT_ZONES)


class SafeZone:
    def __init__(self, source, esp_url, get_machine_running, log_event, conf=0.40):
        self.source = source                    # "http://192.168.4.200" (ESP32-CAM), "webcam", or "off"
        self.esp = esp_url
        self.machine_running = get_machine_running
        self.log_event = log_event              # callback(level, msg, snapshot_name)
        self.conf = conf
        self.zones = load_zones()
        self.lock = threading.Lock()
        self.jpeg = None                        # latest annotated frame
        self.st = {"enabled": source != "off", "online": False, "fps": 0.0, "level": 0, "raw_level": 0,
                   "persons": [], "running": False, "error": "", "source": source, "model": os.path.basename(MODEL),
                   "last_frame": 0, "action": "", "infer_ms": 0}
        self.heat = np.zeros((HM_H, HM_W), np.float32)
        self.hits = {1: 0, 2: 0}
        self.net = None
        self.cap = None
        self._last_snap = 0
        self._prev_level = 0

    # ------------------------------------------------------------------ model
    def _load(self):
        import cv2
        if not os.path.exists(MODEL):
            raise RuntimeError("models/yolov8n_320.onnx missing")
        self.net = cv2.dnn.readNetFromONNX(MODEL)

    def detect(self, img):
        """Returns [(x1,y1,x2,y2,conf)] of PEOPLE in pixel coords."""
        import cv2
        h, w = img.shape[:2]
        s = 320
        r = min(s / w, s / h)
        nw, nh = int(round(w * r)), int(round(h * r))
        canvas = np.full((s, s, 3), 114, np.uint8)
        dx, dy = (s - nw) // 2, (s - nh) // 2
        canvas[dy:dy + nh, dx:dx + nw] = cv2.resize(img, (nw, nh))
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (s, s), swapRB=True)
        self.net.setInput(blob)
        out = self.net.forward()[0]           # (84, N): cx,cy,w,h + 80 class scores
        out = out.T
        scores = out[:, 4]                    # class 0 = person
        keep = scores > self.conf
        if not keep.any():
            return []
        b, sc = out[keep, :4], scores[keep]
        x1 = (b[:, 0] - b[:, 2] / 2 - dx) / r
        y1 = (b[:, 1] - b[:, 3] / 2 - dy) / r
        bw, bh = b[:, 2] / r, b[:, 3] / r
        boxes = [[float(a), float(c), float(d), float(e)] for a, c, d, e in zip(x1, y1, bw, bh)]
        idx = cv2.dnn.NMSBoxes(boxes, sc.astype(float).tolist(), self.conf, 0.45)
        res = []
        for i in np.array(idx).flatten():
            x, y, bw_, bh_ = boxes[i]
            res.append((max(0, x), max(0, y), min(w, x + bw_), min(h, y + bh_), float(sc[i])))
        return res

    # ------------------------------------------------------------------ camera
    def grab(self):
        import cv2
        if self.source == "webcam":
            if self.cap is None:
                self.cap = cv2.VideoCapture(0)
            ok, img = self.cap.read()
            return img if ok else None
        import requests
        r = requests.get(self.source.rstrip("/") + "/capture", timeout=3, proxies={"http": None, "https": None})
        return cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)

    # ------------------------------------------------------------------ zones
    @staticmethod
    def overlap(box, z, w, h):
        x1, y1, x2, y2 = box[:4]
        zx1, zy1, zx2, zy2 = z[0] * w, z[1] * h, z[2] * w, z[3] * h
        ix = max(0, min(x2, zx2) - max(x1, zx1))
        iy = max(0, min(y2, zy2) - max(y1, zy1))
        area = max(1.0, (x2 - x1) * (y2 - y1))
        return ix * iy / area

    def classify(self, persons, w, h):
        level, out = 0, []
        for p in persons:
            lv = 2 if self.overlap(p, self.zones["danger"], w, h) > 0.08 else (1 if self.overlap(p, self.zones["warn"], w, h) > 0.10 else 0)
            level = max(level, lv)
            out.append({"box": [p[0] / w, p[1] / h, p[2] / w, p[3] / h], "conf": round(p[4], 2), "zone": lv})
            cx, cy = (p[0] + p[2]) / 2 / w, p[3] / h            # feet position for the heat map
            self.heat[min(HM_H - 1, int(cy * HM_H)), min(HM_W - 1, int(cx * HM_W))] += 1
        return level, out

    def draw(self, img, persons, level, running):
        import cv2
        h, w = img.shape[:2]
        over = img.copy()
        for k, col in (("warn", (0, 170, 255)), ("danger", (40, 40, 255))):
            z = self.zones[k]
            cv2.rectangle(over, (int(z[0] * w), int(z[1] * h)), (int(z[2] * w), int(z[3] * h)), col, -1)
        img = cv2.addWeighted(over, 0.18, img, 0.82, 0)
        for k, col in (("warn", (0, 170, 255)), ("danger", (40, 40, 255))):
            z = self.zones[k]
            cv2.rectangle(img, (int(z[0] * w), int(z[1] * h)), (int(z[2] * w), int(z[3] * h)), col, 2)
        for p in persons:
            b = p["box"]
            col = (40, 40, 255) if p["zone"] == 2 else (0, 170, 255) if p["zone"] == 1 else (255, 255, 255)
            cv2.rectangle(img, (int(b[0] * w), int(b[1] * h)), (int(b[2] * w), int(b[3] * h)), col, 2)
            cv2.putText(img, f"person {p['conf']:.0%}", (int(b[0] * w), max(12, int(b[1] * h) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        txt = ["CLEAR", "PERSON NEAR", "DANGER ZONE"][level] + ("  | machine RUNNING" if running else "  | machine stopped")
        cv2.rectangle(img, (0, 0), (w, 20), (0, 0, 0), -1)
        cv2.putText(img, txt, (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        return img

    # ------------------------------------------------------------------ main loop
    def send_guard(self, z):
        if self.source == "off":
            return
        try:
            import requests
            requests.get(self.esp + "/guard", params={"z": z}, timeout=1, proxies={"http": None, "https": None})
        except Exception:
            pass

    def run(self):
        import cv2
        if self.source == "off":
            return
        try:
            self._load()
        except Exception as ex:
            self.st.update(error=f"AI model: {ex}")
            return
        streak = {1: 0, 2: 0}
        offline_logged = False
        t_last = time.time()
        while True:
            t0 = time.time()
            try:
                img = self.grab()
                if img is None:
                    raise RuntimeError("no image")
                h, w = img.shape[:2]
                ti = time.time()
                persons = self.detect(img)
                infer_ms = (time.time() - ti) * 1000
                raw, plist = self.classify(persons, w, h)
                # persistence: 2 frames for DANGER, 3 for WARNING (stops single-frame false alarms)
                for lv in (1, 2):
                    streak[lv] = streak[lv] + 1 if raw >= lv else 0
                level = 2 if streak[2] >= 2 else (1 if streak[1] >= 3 or streak[2] >= 1 else 0)
                running = bool(self.machine_running())
                self.send_guard(level)
                action = ""
                if level == 2:
                    action = "Machine stopped: person in danger zone" if running else "Start blocked: person at the machine"
                elif level == 1:
                    action = "Warning: person near a running machine" if running else ""
                ann = self.draw(img, plist, level, running)
                ok, jpg = cv2.imencode(".jpg", ann, [cv2.IMWRITE_JPEG_QUALITY, 75])
                now = time.time()
                with self.lock:
                    self.jpeg = jpg.tobytes() if ok else self.jpeg
                    fps = 1.0 / max(1e-3, now - t_last)
                    self.st.update(online=True, error="", persons=plist, level=level, raw_level=raw, running=running,
                                   fps=round(0.7 * self.st["fps"] + 0.3 * fps, 1), last_frame=now, action=action,
                                   infer_ms=round(infer_ms))
                t_last = now
                offline_logged = False
                # near-miss log (only when the machine is running = real risk), with a photo
                if level >= 1 and running and (level > self._prev_level or now - self._last_snap > 15):
                    name = time.strftime("nm_%Y%m%d_%H%M%S.jpg")
                    with open(os.path.join(SNAP_DIR, name), "wb") as f:
                        f.write(self.jpeg)
                    self._last_snap = now
                    self.hits[level] += 1
                    self.log_event(level, "DANGER: person in danger zone, machine stopped" if level == 2
                                   else "Near-miss: person close to running machine", name)
                self._prev_level = level
            except Exception as ex:
                with self.lock:
                    was = self.st["online"]
                    self.st.update(online=False, error=f"Camera: {str(ex)[:80]}")
                if (was or not offline_logged) and self.machine_running():
                    self.log_event(0, "Safety camera offline while machine running", None)
                    offline_logged = True
                time.sleep(1.0)
            time.sleep(max(0.0, 0.25 - (time.time() - t0)))      # ~4 frames per second max

    # ------------------------------------------------------------------ API helpers
    def status(self):
        with self.lock:
            s = dict(self.st)
        s["zones"] = self.zones
        s["age"] = round(time.time() - s["last_frame"], 1) if s["last_frame"] else None
        s["hits"] = self.hits
        return s

    def set_zones(self, z):
        for k in ("warn", "danger"):
            v = [min(1.0, max(0.0, float(x))) for x in z[k]]
            if v[2] - v[0] < 0.02 or v[3] - v[1] < 0.02:
                raise ValueError("zone too small")
            self.zones[k] = v
        with open(ZONES_FILE, "w") as f:
            json.dump(self.zones, f)

    def heatmap(self):
        m = self.heat
        return {"w": HM_W, "h": HM_H, "max": float(m.max()), "cells": m.round(1).tolist()}
