"""
MachineMitra Backend + AI Dashboard
-----------------------------------
Runs on the laptop. The laptop joins the "MachineMitra" Wi-Fi, this server pulls
http://192.168.4.1/data once per second and stores everything in SQLite.

  * readings   : every sensor sample (temperature, vibration, current, smell, ...)
  * events     : the ESP32 event log (trips, anomalies, manual-mode "would stop", ...)
  * repairs    : maintenance log typed in by the workshop (what broke, what was done, who)
  * ML         : operator-labelled recordings -> Random Forest fault classifier
                 + Isolation Forest anomaly detector, with honest accuracy on held-out data

SafeZone camera (vision.py): ESP32-CAM at MM_CAM (default http://192.168.4.200) -> YOLOv8n person
detection -> warning / danger zones -> stops the machine through the ESP32 (/guard).

Run:   python app.py            (real ESP32 + ESP32-CAM)
       python app.py --webcam   (real ESP32 + the laptop's own webcam as the safety camera)
       python app.py --nocam    (no camera)
       python app.py --sim      (SIMULATED data for testing without hardware; separate DB,
                                 dashboard shows a big SIMULATED banner)
Open:  http://localhost:8000
"""
import json
import math
import os
import random
import sqlite3
import sys
import threading
import time
from collections import defaultdict

import numpy as np
import requests
from flask import Flask, jsonify, request, send_from_directory

import pretrain
import vision

try:
    import joblib
    from sklearn.ensemble import IsolationForest, RandomForestClassifier
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
    HAVE_SK = True
except ImportError:
    HAVE_SK = False

SIM = "--sim" in sys.argv
ESP = os.environ.get("MM_ESP", "http://192.168.4.1")
HERE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(HERE, "machinemitra_sim.db" if SIM else "machinemitra.db")
MODEL = os.path.join(HERE, "model_sim.pkl" if SIM else "model.pkl")
POLL_S = float(os.environ.get("MM_POLL", "1.0"))
CAM = "webcam" if "--webcam" in sys.argv else ("off" if "--nocam" in sys.argv else os.environ.get("MM_CAM", "http://192.168.4.200"))
SETTINGS = os.path.join(HERE, "settings.json")


def settings():
    s = {"tariff": 8.0, "ideal_pph": [0, 0, 0, 0], "shift_hours": 8, "days_month": 26}
    try:
        with open(SETTINGS) as f:
            s.update(json.load(f))
    except Exception:
        pass
    return s

FEATURES = ["vib", "vib_ratio", "match", "dom_f", "amps", "temp", "temp_rise", "slope", "gas", "gas_ratio"]
LABELS = ["normal", "imbalance", "bearing", "looseness", "overload", "overheating", "burning"]

app = Flask(__name__, static_folder=os.path.join(HERE, "static"))
lock = threading.Lock()
status = {"online": False, "last": None, "error": "", "sim": SIM}
label_session = {"label": None, "machine": None, "started": None, "sid": None}
model_bundle = {"rf": None, "iso": None, "metrics": None}
pre = {"bearing": None, "process": None, "metrics": {}, "error": "training..."}
wear_cache = {"t": 0, "m": None, "h": 0.0}


# ---------------------------------------------------------------- database
def db():
    c = sqlite3.connect(DB, timeout=10)
    c.row_factory = sqlite3.Row
    return c


def init_db():
    with db() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS readings(
          id INTEGER PRIMARY KEY, ts REAL, machine INT, name TEXT, state TEXT, manual INT, relay INT,
          temp REAL, amb REAL, hum REAL, vib REAL, exp_rms REAL, amps REAL, gas REAL, gas_ref REAL,
          dom_f REAL, match REAL, score REAL, slope REAL, health REAL, anomaly INT, smell INT, smoke INT,
          label TEXT, sid INT, ai_label TEXT, ai_conf REAL, iso_anom INT, source TEXT);
        CREATE INDEX IF NOT EXISTS ix_r_ts ON readings(ts);
        CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, ts REAL, machine INT, msg TEXT, UNIQUE(msg, ts));
        CREATE TABLE IF NOT EXISTS repairs(
          id INTEGER PRIMARY KEY, ts REAL, machine INT, component TEXT, defect TEXT, action TEXT,
          technician TEXT, parts TEXT, downtime_min REAL, cost REAL, notes TEXT);
        CREATE TABLE IF NOT EXISTS sessions(id INTEGER PRIMARY KEY, label TEXT, machine INT, start REAL, stop REAL);
        CREATE TABLE IF NOT EXISTS nearmiss(id INTEGER PRIMARY KEY, ts REAL, machine INT, level INT, msg TEXT, snap TEXT);
        CREATE TABLE IF NOT EXISTS rejects(id INTEGER PRIMARY KEY, ts REAL, machine INT, n INT);
        """)
        for col in ["bear_label TEXT", "bear_p REAL", "proc_label TEXT", "proc_p REAL"]:
            try:
                c.execute("ALTER TABLE readings ADD COLUMN " + col)
            except sqlite3.OperationalError:
                pass


# ---------------------------------------------------------------- ingest
def row_from_esp(d):
    s = d.get("smart", {}) or {}
    m = d.get("active", 0)
    names = d.get("m", [])
    return {
        "ts": time.time(), "machine": m, "name": names[m]["n"] if m < len(names) else f"M{m+1}",
        "state": d.get("state"), "manual": int(bool(d.get("manual"))), "relay": int(bool(d.get("on"))),
        "temp": d.get("temp") if d.get("hasTemp") else None, "amb": d.get("amb"), "hum": d.get("hum"),
        "vib": s.get("vib", d.get("vib")), "exp_rms": s.get("expRms"), "amps": d.get("amps"),
        "gas": s.get("gasV") if s.get("gas") else None, "gas_ref": s.get("gasRef"),
        "dom_f": s.get("domF"), "match": s.get("match"), "score": s.get("score"), "slope": s.get("slope"),
        "health": d.get("health"), "anomaly": int(bool(s.get("anom"))), "smell": int(bool(s.get("smellA"))),
        "smoke": int(bool(s.get("smoke"))), "source": "esp32",
    }


def feats(r):
    """feature vector used by the ML models (None-safe)."""
    def f(x, default=0.0):
        return default if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)
    vib, exp = f(r["vib"]), f(r["exp_rms"])
    temp, amb = f(r["temp"], 30), f(r["amb"], 30)
    gas, ref = f(r["gas"]), f(r["gas_ref"])
    return [vib, vib / exp if exp > 0.01 else 1.0, f(r["match"], 1), f(r["dom_f"]), f(r["amps"]),
            temp, temp - amb, f(r["slope"]), gas, gas / ref if ref > 1 else 1.0]


def ai_predict(r):
    rf, iso = model_bundle["rf"], model_bundle["iso"]
    if rf is None:
        return None, None, None
    x = np.array([feats(r)])
    p = rf.predict_proba(x)[0]
    i = int(np.argmax(p))
    iso_a = int(iso.predict(x)[0] == -1) if iso is not None else None
    return rf.classes_[i], float(p[i]), iso_a


def store(r):
    with lock:
        if label_session["label"] and label_session["machine"] == r["machine"]:
            r["label"], r["sid"] = label_session["label"], label_session["sid"]
        else:
            r["label"], r["sid"] = None, None
    r["ai_label"], r["ai_conf"], r["iso_anom"] = ai_predict(r)
    cols = list(r.keys())
    with db() as c:
        c.execute(f"INSERT INTO readings({','.join(cols)}) VALUES({','.join('?' * len(cols))})", [r[k] for k in cols])
    status["last"] = r


def wear_hours(machine):
    """running hours since the last repair of this machine (AI4I 'tool wear' equivalent)"""
    now = time.time()
    if wear_cache["m"] == machine and now - wear_cache["t"] < 60:
        return wear_cache["h"]
    with db() as c:
        last = c.execute("SELECT MAX(ts) FROM repairs WHERE machine=?", (machine,)).fetchone()[0] or 0
        n = c.execute("SELECT COUNT(*) FROM readings WHERE machine=? AND relay=1 AND ts>?", (machine, last)).fetchone()[0]
    wear_cache.update(t=now, m=machine, h=n * POLL_S / 3600)
    return wear_cache["h"]


def pretrained_predict(d, machine):
    out = {"bear_label": None, "bear_p": None, "proc_label": None, "proc_p": None}
    try:
        if pre["bearing"] is not None:
            f = pretrain.bearing_features(d)
            if f:
                p = pre["bearing"].predict_proba(np.array([f]))[0]
                k = list(pre["bearing"].classes_).index("bearing_fault")
                out["bear_p"] = float(p[k]); out["bear_label"] = "bearing_fault" if p[k] >= 0.5 else "normal"
        if pre["process"] is not None:
            f = pretrain.process_features(d, wear_hours(machine))
            if f:
                p = pre["process"].predict_proba(np.array([f]))[0]
                i = int(np.argmax(p)); out["proc_label"] = pre["process"].classes_[i]; out["proc_p"] = float(p[i])
    except Exception as ex:
        status["pre_error"] = str(ex)[:120]
    return out


def store_events(d):
    now, up = time.time(), d.get("up", 0)
    with db() as c:
        for e in d.get("ev", []):
            ts = round(now - (up - e["t"]) / 1000.0)       # device ms -> wall clock (rounded so repeats dedupe)
            c.execute("INSERT OR IGNORE INTO events(ts, machine, msg) VALUES(?,?,?)", (ts, d.get("active", 0), e["m"]))


def parse_esp(text):
    """Tolerant JSON: the ESP32 can print nan/inf, which is not valid JSON."""
    import json, re
    text = re.sub(r'(?<![A-Za-z"])-?(nan|inf|ovf)(?![A-Za-z"])', 'null', text)
    return json.loads(text)


def poller():
    sess = requests.Session()
    sess.trust_env = False            # ignore Windows/VPN proxy settings: 192.168.4.1 must be reached directly
    fails = 0
    while True:
        t0 = time.time()
        try:
            try:
                resp = sess.get(ESP + "/data", timeout=3)
            except Exception as ex:
                fails += 1
                if fails >= 3:        # 3 misses in a row before we say "not connected"
                    status.update(online=False, reach=False,
                                  error="Cannot reach " + ESP + " - is this laptop on the MachineMitra Wi-Fi? (" + type(ex).__name__ + ")")
                time.sleep(POLL_S)
                continue
            fails = 0
            try:
                d = parse_esp(resp.text)
            except Exception as ex:
                status.update(online=False, reach=True,
                              error="Machine found, but its data was cut off or broken (" + str(ex)[:60] + "). Re-upload the latest firmware.")
                print("[poller] bad JSON from ESP32:", str(ex)[:80], "| tail:", resp.text[-120:])
                time.sleep(POLL_S)
                continue
            r = row_from_esp(d)
            r.update(pretrained_predict(d, r["machine"]))
            store(r)
            store_events(d)
            status.update(online=True, reach=True, error="", raw=d)
        except Exception as ex:                              # our own processing failed; still connected
            status.update(online=True, reach=True, error="backend: " + str(ex)[:100])
            print("[poller] processing error:", ex)
        time.sleep(max(0.05, POLL_S - (time.time() - t0)))


# ---------------------------------------------------------------- simulator (testing only)
def simulator():
    """Generates clearly-marked SIMULATED data so the dashboard/ML pipeline can be tested
    without hardware. Never mixed with real data (separate database)."""
    t, mode = 0, "normal"
    while True:
        t += 1
        with lock:
            mode = label_session["label"] or ("normal" if (t // 120) % 5 else random.choice(LABELS[1:]))
        base = {"normal": (0.30, 0.95, 98, 0.30, 0.2, 0), "imbalance": (0.75, 0.85, 98, 0.32, 0.4, 0),
                "bearing": (0.65, 0.70, 240, 0.33, 0.9, 0), "looseness": (0.60, 0.72, 196, 0.31, 0.4, 0),
                "overload": (0.45, 0.88, 88, 0.62, 1.2, 0), "overheating": (0.33, 0.93, 98, 0.31, 2.5, 0),
                "burning": (0.34, 0.92, 98, 0.45, 2.0, 1)}[mode]
        vib, match, f, amps, slope, burn = base
        temp = 32 + slope * (t % 300) / 60 + random.gauss(0, 0.3)
        r = {"ts": time.time(), "machine": 0, "name": "Lathe (SIM)", "state": "RUNNING", "manual": 0, "relay": 1,
             "temp": temp, "amb": 29.0, "hum": 55, "vib": max(0.01, random.gauss(vib, vib * 0.12)),
             "exp_rms": 0.30, "amps": max(0, random.gauss(amps, 0.02)),
             "gas": random.gauss(900 if burn else 420, 30), "gas_ref": 420.0,
             "dom_f": f + random.choice([-4, 0, 0, 4]), "match": min(1, max(0, random.gauss(match, 0.03))),
             "score": 0, "slope": slope + random.gauss(0, 0.2), "health": 100, "anomaly": 0, "smell": burn,
             "smoke": burn, "source": "sim"}
        store(r)
        up = t * POLL_S * 1000
        status.update(online=True, error="", raw={"active": 0, "on": True, "state": "RUNNING", "hasINA": True, "hasTemp": True,
                      "m": [{"n": "Lathe (SIM)", "t": 45, "v": 2, "a": 1.5}, {"n": "Drill", "t": 45, "v": 2, "a": 1.5},
                            {"n": "Grinder", "t": 45, "v": 2, "a": 1.5}, {"n": "Mixer", "t": 45, "v": 2, "a": 1.5}],
                      "run": up * 0.8, "idle": up * 0.15, "alarm": up * 0.05, "off": 0, "up": up,
                      "parts": int(t / 20), "wh": t * 0.02, "idleWh": t * 0.003, "smart": {}})
        time.sleep(POLL_S)


# ---------------------------------------------------------------- ML training
def train():
    if not HAVE_SK:
        return {"ok": False, "error": "Install scikit-learn: pip install scikit-learn joblib"}
    with db() as c:
        rows = c.execute("SELECT * FROM readings WHERE label IS NOT NULL AND sid IS NOT NULL ORDER BY ts").fetchall()
    by_label = defaultdict(int)
    for r in rows:
        by_label[r["label"]] += 1
    usable = [l for l, n in by_label.items() if n >= 30]
    if len(usable) < 2:
        return {"ok": False, "error": "Need at least 2 labels with 30+ samples each (record ~1 minute per label).",
                "counts": by_label}
    rows = [r for r in rows if r["label"] in usable]
    # honest split: inside every recording session, first 70% -> train, last 30% -> test
    # (a random split would leak near-identical neighbouring samples and inflate accuracy)
    sess = defaultdict(list)
    for r in rows:
        sess[r["sid"]].append(r)
    tr, te = [], []
    for lst in sess.values():
        k = max(1, int(len(lst) * 0.7))
        tr += lst[:k]; te += lst[k:]
    if not te:
        return {"ok": False, "error": "Not enough data for a test set."}
    Xtr = np.array([feats(r) for r in tr]); ytr = np.array([r["label"] for r in tr])
    Xte = np.array([feats(r) for r in te]); yte = np.array([r["label"] for r in te])
    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced", random_state=1)
    rf.fit(Xtr, ytr)
    pred = rf.predict(Xte)
    acc = float((pred == yte).mean())
    classes = sorted(set(ytr) | set(yte))
    p, rc, f1, sup = precision_recall_fscore_support(yte, pred, labels=classes, zero_division=0)
    cm = confusion_matrix(yte, pred, labels=classes).tolist()
    # anomaly detector trained on NORMAL data only (works for faults it has never seen)
    iso, iso_m = None, None
    normal_tr = Xtr[ytr == "normal"]
    if len(normal_tr) >= 30:
        iso = IsolationForest(n_estimators=200, contamination=0.02, random_state=1).fit(normal_tr)
        flag = iso.predict(Xte) == -1
        is_fault = yte != "normal"
        iso_m = {"detect_rate": float(flag[is_fault].mean()) if is_fault.any() else None,
                 "false_alarm_rate": float(flag[~is_fault].mean()) if (~is_fault).any() else None}
    # baseline: the on-device rule engine (anomaly / smell flags) as a fault detector
    rule_flag = np.array([bool(r["anomaly"] or r["smell"] or r["smoke"]) for r in te])
    is_fault = yte != "normal"
    rule_acc = float((rule_flag == is_fault).mean())
    ml_fault = pred != "normal"
    ml_bin_acc = float((ml_fault == is_fault).mean())
    importances = sorted(zip(FEATURES, rf.feature_importances_.tolist()), key=lambda x: -x[1])
    metrics = {
        "ok": True, "trained_at": time.time(), "n_train": len(tr), "n_test": len(te), "accuracy": acc,
        "classes": classes, "per_class": [{"label": c, "precision": float(a), "recall": float(b), "f1": float(f), "n": int(n)}
                                          for c, a, b, f, n in zip(classes, p, rc, f1, sup)],
        "confusion": cm, "fault_vs_normal": {"ml_accuracy": ml_bin_acc, "rule_engine_accuracy": rule_acc},
        "isolation_forest": iso_m, "feature_importance": importances, "counts": by_label,
        "split": "per-session time split (first 70% train, last 30% test)", "simulated": SIM,
    }
    joblib.dump({"rf": rf, "iso": iso, "metrics": metrics}, MODEL)
    model_bundle.update(rf=rf, iso=iso, metrics=metrics)
    return metrics


def load_model():
    if HAVE_SK and os.path.exists(MODEL):
        try:
            b = joblib.load(MODEL)
            model_bundle.update(rf=b["rf"], iso=b["iso"], metrics=b["metrics"])
        except Exception:
            pass


# ---------------------------------------------------------------- maintenance analytics
def insights():
    with db() as c:
        reps = [dict(r) for r in c.execute("SELECT * FROM repairs ORDER BY ts").fetchall()]
        manual_n = c.execute("SELECT COUNT(*) FROM readings WHERE manual=1").fetchone()[0]
        would = [dict(r) for r in c.execute(
            "SELECT ts, msg FROM events WHERE msg LIKE 'MANUAL%would%' ORDER BY ts DESC LIMIT 50").fetchall()]
    out = {"components": [], "technicians": [], "prefailure": [], "tips": [],
           "manual_hours": manual_n * POLL_S / 3600, "manual_would_stop": would}
    # repeat failures per machine + component (mean time between failures)
    groups = defaultdict(list)
    for r in reps:
        groups[(r["machine"], (r["component"] or "").strip().lower())].append(r)
    tech = defaultdict(lambda: {"repairs": 0, "repeat30": 0})
    for (m, comp), lst in groups.items():
        gaps = [(b["ts"] - a["ts"]) / 86400 for a, b in zip(lst, lst[1:])]
        out["components"].append({"machine": m, "component": comp, "count": len(lst),
                                  "mtbf_days": round(sum(gaps) / len(gaps), 1) if gaps else None,
                                  "last": lst[-1]["ts"], "defects": sorted({x["defect"] for x in lst if x["defect"]})})
        for a, b in zip(lst, lst[1:]):
            if (b["ts"] - a["ts"]) / 86400 <= 30:      # failed again within 30 days of this repair
                tech[a["technician"] or "?"]["repeat30"] += 1
        for x in lst:
            tech[x["technician"] or "?"]["repairs"] += 1
        if len(lst) >= 3 or (gaps and min(gaps) < 15):
            out["tips"].append(f"M{m+1} {comp}: replaced {len(lst)}x"
                               + (f", every ~{sum(gaps)/len(gaps):.0f} days" if gaps else "")
                               + ". Check the root cause (alignment, lubrication, load, fitting procedure) instead of only replacing the part.")
    for name, t in tech.items():
        t["name"] = name
        t["repeat_rate"] = round(t["repeat30"] / t["repairs"], 2) if t["repairs"] else 0
        out["technicians"].append(t)
    out["components"].sort(key=lambda x: -x["count"])
    out["technicians"].sort(key=lambda x: -x["repeat_rate"])
    # what did the sensors show BEFORE each failure? (early-warning signature)
    with db() as c:
        for r in reps[-20:]:
            pre = c.execute("SELECT AVG(vib), AVG(temp), AVG(score), COUNT(*) FROM readings WHERE machine=? AND ts BETWEEN ? AND ?",
                            (r["machine"], r["ts"] - 86400, r["ts"])).fetchone()
            ref = c.execute("SELECT AVG(vib), AVG(temp) FROM readings WHERE machine=? AND ts < ? AND (label='normal' OR anomaly=0)",
                            (r["machine"], r["ts"] - 86400)).fetchone()
            if pre[3]:
                out["prefailure"].append({"repair_id": r["id"], "ts": r["ts"], "machine": r["machine"], "component": r["component"],
                                          "vib_24h": pre[0], "temp_24h": pre[1], "score_24h": pre[2],
                                          "vib_ratio": (pre[0] / ref[0]) if ref[0] else None, "samples": pre[3]})
    return out


# ---------------------------------------------------------------- API
@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/status")
def api_status():
    r = status.get("last")
    return jsonify({"online": status["online"], "reach": status.get("reach", False), "error": status["error"], "sim": SIM, "esp": ESP,
                    "last": r, "raw": status.get("raw"), "label_session": label_session,
                    "model": model_bundle["metrics"]})


@app.route("/api/history")
def api_history():
    minutes = float(request.args.get("minutes", 30))
    machine = request.args.get("machine")
    q = "SELECT ts, machine, temp, vib, exp_rms, amps, gas, health, score, match, anomaly, manual, ai_label, ai_conf, iso_anom, bear_p, proc_label, proc_p FROM readings WHERE ts > ?"
    args = [time.time() - minutes * 60]
    if machine not in (None, ""):
        q += " AND machine=?"; args.append(int(machine))
    with db() as c:
        rows = [dict(r) for r in c.execute(q + " ORDER BY ts", args).fetchall()]
    step = max(1, len(rows) // 600)                        # thin out for the browser
    return jsonify(rows[::step])


@app.route("/api/events")
def api_events():
    with db() as c:
        return jsonify([dict(r) for r in c.execute("SELECT * FROM events ORDER BY ts DESC LIMIT 200").fetchall()])


@app.route("/api/label", methods=["POST"])
def api_label():
    j = request.get_json(force=True)
    with lock, db() as c:
        if label_session["sid"]:
            c.execute("UPDATE sessions SET stop=? WHERE id=?", (time.time(), label_session["sid"]))
        lab = j.get("label")
        if lab:
            m = int(j.get("machine", status["last"]["machine"] if status.get("last") else 0))
            sid = c.execute("INSERT INTO sessions(label, machine, start) VALUES(?,?,?)", (lab, m, time.time())).lastrowid
            label_session.update(label=lab, machine=m, started=time.time(), sid=sid)
        else:
            label_session.update(label=None, machine=None, started=None, sid=None)
    return jsonify(label_session)


@app.route("/api/sessions")
def api_sessions():
    with db() as c:
        rows = c.execute("""SELECT s.*, (SELECT COUNT(*) FROM readings r WHERE r.sid=s.id) AS n
                            FROM sessions s ORDER BY s.id DESC LIMIT 100""").fetchall()
        return jsonify([dict(r) for r in rows])


@app.route("/api/pretrained")
def api_pretrained():
    return jsonify({"metrics": pre["metrics"], "error": pre["error"]})


@app.route("/api/sessions/<int:sid>", methods=["PUT"])
def api_session_edit(sid):
    lab = (request.get_json(force=True).get("label") or "").strip()
    if not lab:
        return jsonify({"ok": False, "error": "label required"}), 400
    with db() as c:
        c.execute("UPDATE sessions SET label=? WHERE id=?", (lab, sid))
        c.execute("UPDATE readings SET label=? WHERE sid=?", (lab, sid))
    return jsonify({"ok": True})


@app.route("/api/sessions/<int:sid>", methods=["DELETE"])
def api_session_delete(sid):
    with db() as c:
        c.execute("UPDATE readings SET label=NULL, sid=NULL WHERE sid=?", (sid,))
        c.execute("DELETE FROM sessions WHERE id=?", (sid,))
    return jsonify({"ok": True})


@app.route("/api/train", methods=["POST"])
def api_train():
    return jsonify(train())


@app.route("/api/repairs", methods=["GET", "POST"])
def api_repairs():
    if request.method == "POST":
        j = request.get_json(force=True)
        with db() as c:
            c.execute("""INSERT INTO repairs(ts, machine, component, defect, action, technician, parts, downtime_min, cost, notes)
                         VALUES(?,?,?,?,?,?,?,?,?,?)""",
                      (j.get("ts") or time.time(), int(j.get("machine", 0)), j.get("component", ""), j.get("defect", ""),
                       j.get("action", ""), j.get("technician", ""), j.get("parts", ""), float(j.get("downtime_min") or 0),
                       float(j.get("cost") or 0), j.get("notes", "")))
        return jsonify({"ok": True})
    with db() as c:
        return jsonify([dict(r) for r in c.execute("SELECT * FROM repairs ORDER BY ts DESC").fetchall()])


@app.route("/api/repairs/<int:rid>", methods=["PUT"])
def api_repair_edit(rid):
    j = request.get_json(force=True)
    with db() as c:
        c.execute("""UPDATE repairs SET ts=?, machine=?, component=?, defect=?, action=?, technician=?, parts=?,
                     downtime_min=?, cost=?, notes=? WHERE id=?""",
                  (j.get("ts") or time.time(), int(j.get("machine", 0)), j.get("component", ""), j.get("defect", ""),
                   j.get("action", ""), j.get("technician", ""), j.get("parts", ""), float(j.get("downtime_min") or 0),
                   float(j.get("cost") or 0), j.get("notes", ""), rid))
    return jsonify({"ok": True})


@app.route("/api/repairs/<int:rid>", methods=["DELETE"])
def api_repair_delete(rid):
    with db() as c:
        c.execute("DELETE FROM repairs WHERE id=?", (rid,))
    return jsonify({"ok": True})


@app.route("/api/insights")
def api_insights():
    return jsonify(insights())


@app.route("/api/export.csv")
def api_export():
    with db() as c:
        rows = c.execute("SELECT * FROM readings ORDER BY ts").fetchall()
    if not rows:
        return "no data", 200, {"Content-Type": "text/plain"}
    head = rows[0].keys()
    body = ",".join(head) + "\n" + "\n".join(",".join("" if r[k] is None else str(r[k]) for k in head) for r in rows)
    return body, 200, {"Content-Type": "text/csv", "Content-Disposition": "attachment; filename=machinemitra_readings.csv"}


@app.route("/api/esp/<path:cmd>")
def api_esp(cmd):
    """pass-through for ESP32 commands (mode, machine start/stop) from the dashboard"""
    if SIM:
        return "simulated", 200
    try:
        r = requests.get(f"{ESP}/{cmd}", params=request.args, timeout=3, proxies={"http": None, "https": None})
        return r.text, r.status_code
    except Exception as ex:
        return f"ESP32 not reachable: {ex}", 502


# ---------------------------------------------------------------- SafeZone camera
def _machine_running():
    r = status.get("last") or {}
    return bool(r.get("relay")) and time.time() - r.get("ts", 0) < 5


def _vision_event(level, msg, snap):
    m = (status.get("last") or {}).get("machine", 0)
    with db() as c:
        c.execute("INSERT INTO nearmiss(ts, machine, level, msg, snap) VALUES(?,?,?,?,?)", (time.time(), m, level, msg, snap))
        c.execute("INSERT OR IGNORE INTO events(ts, machine, msg) VALUES(?,?,?)", (time.time(), m, "CAMERA " + msg))


safezone = vision.SafeZone(CAM, ESP, _machine_running, _vision_event)


@app.route("/api/vision")
def api_vision():
    return jsonify(safezone.status())


@app.route("/api/vision/frame.jpg")
def api_vision_frame():
    with safezone.lock:
        j = safezone.jpeg
    if not j:
        return "no frame yet", 404
    return j, 200, {"Content-Type": "image/jpeg", "Cache-Control": "no-store"}


@app.route("/api/vision/zones", methods=["POST"])
def api_vision_zones():
    try:
        safezone.set_zones(request.get_json(force=True))
        return jsonify({"ok": True, "zones": safezone.zones})
    except Exception as ex:
        return jsonify({"ok": False, "error": str(ex)}), 400


@app.route("/api/vision/nearmiss")
def api_nearmiss():
    with db() as c:
        rows = [dict(r) for r in c.execute("SELECT * FROM nearmiss ORDER BY ts DESC LIMIT 100").fetchall()]
        byhour = [0] * 24
        for (ts,) in c.execute("SELECT ts FROM nearmiss WHERE level>0"):
            byhour[time.localtime(ts).tm_hour] += 1
    return jsonify({"items": rows, "by_hour": byhour, "heat": safezone.heatmap()})


@app.route("/snapshots/<path:name>")
def api_snap(name):
    return send_from_directory(vision.SNAP_DIR, name)


# ---------------------------------------------------------------- phone access
def lan_ip():
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect((ESP.split("//")[-1].split(":")[0].split("/")[0], 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return None


@app.route("/api/net")
def api_net():
    ip = lan_ip()
    return jsonify({"ip": ip, "phone_url": f"http://{ip}:8000" if ip else None, "esp_url": ESP})


@app.route("/api/qr.svg")
def api_qr():
    ip = lan_ip()
    try:
        import qrcode, qrcode.image.svg, io
        img = qrcode.make(f"http://{ip}:8000", image_factory=qrcode.image.svg.SvgPathImage, box_size=8, border=2)
        b = io.BytesIO(); img.save(b)
        return b.getvalue(), 200, {"Content-Type": "image/svg+xml"}
    except Exception as ex:
        return f"qr unavailable: {ex}", 404


# ---------------------------------------------------------------- shift report: OEE + energy money
@app.route("/api/shift")
def api_shift():
    d, st = status.get("raw") or {}, settings()
    m = d.get("active", 0)
    run, idle, off, alarm = [(d.get(k) or 0) / 3.6e6 for k in ("run", "idle", "off", "alarm")]   # hours
    parts = d.get("parts") or 0
    with db() as c:
        rej = c.execute("SELECT COALESCE(SUM(n),0) FROM rejects WHERE machine=? AND ts > ?",
                        (m, time.time() - (d.get("up") or 0) / 1000)).fetchone()[0]
        nm = c.execute("SELECT COUNT(*) FROM nearmiss WHERE level>0 AND ts > ?", (time.time() - 86400,)).fetchone()[0]
    planned = run + idle + alarm
    avail = run / planned if planned > 0 else None
    ideal = (st["ideal_pph"] + [0, 0, 0, 0])[m] or 0
    perf = min(1.0, parts / (ideal * run)) if ideal and run > 0 else None
    qual = (parts - rej) / parts if parts else None
    parts_known = [x for x in (avail, perf, qual) if x is not None]
    oee = float(np.prod(parts_known)) if parts_known else None
    kwh, idle_kwh = (d.get("wh") or 0) / 1000, (d.get("idleWh") or 0) / 1000
    hrs = max(1e-6, planned + off)
    idle_rs = idle_kwh * st["tariff"]
    return jsonify({"machine": m, "hours": {"run": run, "idle": idle, "off": off, "alarm": alarm},
                    "parts": parts, "rejects": rej, "ideal_pph": ideal,
                    "availability": avail, "performance": perf, "quality": qual, "oee": oee,
                    "kwh": kwh, "idle_kwh": idle_kwh, "cost_rs": kwh * st["tariff"], "idle_rs": idle_rs,
                    "idle_rs_month": idle_rs / hrs * st["shift_hours"] * st["days_month"],
                    "tariff": st["tariff"], "near_miss_24h": nm, "has_current": bool(d.get("hasINA"))})


@app.route("/api/reject", methods=["POST"])
def api_reject():
    m = (status.get("raw") or {}).get("active", 0)
    n = int((request.get_json(silent=True) or {}).get("n", 1))
    with db() as c:
        c.execute("INSERT INTO rejects(ts, machine, n) VALUES(?,?,?)", (time.time(), m, n))
    return jsonify({"ok": True})


@app.route("/api/settings", methods=["GET", "POST"])
def api_settings():
    if request.method == "POST":
        s = settings()
        b = request.get_json(force=True)
        if "tariff" in b: s["tariff"] = max(0.0, float(b["tariff"]))
        if "ideal_pph" in b: s["ideal_pph"] = [max(0.0, float(x or 0)) for x in b["ideal_pph"]][:4]
        with open(SETTINGS, "w") as f:
            json.dump(s, f)
    return jsonify(settings())


if __name__ == "__main__":
    init_db()
    load_model()

    def _pre():
        res = pretrain.train_all()
        pre.update(res)
        print("Pre-trained models:", "ready" if not res["error"] else res["error"])
    threading.Thread(target=_pre, daemon=True).start()
    threading.Thread(target=simulator if SIM else poller, daemon=True).start()
    threading.Thread(target=safezone.run, daemon=True).start()
    print(f"MachineMitra backend: {'SIMULATED DATA' if SIM else 'polling ' + ESP} -> {DB}")
    print("Dashboard: http://localhost:8000")
    print("Safety camera:", CAM)
    ip = lan_ip()
    if ip:
        print(f"On your PHONE (same Wi-Fi): http://{ip}:8000")
    app.run(host="0.0.0.0", port=8000, debug=False, threaded=True)
