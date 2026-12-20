"""
Pre-trained models from public datasets (trained on start-up, takes a few seconds).

1. Bearing model  : CWRU Bearing Data Center (Case Western Reserve University), 12 kHz drive-end
                    accelerometer, normal + inner-race / ball / outer-race faults, 4 motor loads.
                    Converted with tools/cwru_features.py into the SAME pattern features the
                    MachineMitra ESP32 computes (260 Hz low-pass, 1 kHz, 256-sample FFT windows),
                    all relative to the machine's own learned normal.
                    Tested leave-one-load-out (train 3 loads, test the unseen 4th).
2. Process model  : AI4I 2020 Predictive Maintenance Dataset (UCI, 10,000 records):
                    heat-dissipation, power, overstrain, tool-wear failures, mapped to
                    temp rise / speed ratio / load ratio / power ratio / hours since repair.

Both are honest about their limits; metrics are computed on held-out data every start-up.
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

BEAR_F = ["match", "f_ratio", "crest_ratio", "d_lo", "d_mid", "d_hi", "log_harm"]
PROC_F = ["temp_rise", "speed_ratio", "load_ratio", "power_ratio", "wear_hours"]


def _read_csv(path):
    import csv
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def train_bearing():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import balanced_accuracy_score
    rows = _read_csv(os.path.join(DATA, "cwru_features.csv"))
    X = np.array([[float(r["match"]), float(r["f_ratio"]), float(r["crest_ratio"]), float(r["d_lo"]),
                   float(r["d_mid"]), float(r["d_hi"]), np.log10(float(r["harm"]) + 1e-3)] for r in rows])
    loads = np.array([int(r["load"]) for r in rows])
    y_bin = np.array(["normal" if r["label"] == "normal" else "bearing_fault" for r in rows])
    y_loc = np.array([r["label"] for r in rows])
    res = {}
    for name, y in [("fault_vs_normal", y_bin), ("fault_location", y_loc)]:
        per = []
        for L in range(4):
            tr, te = loads != L, loads == L
            m = RandomForestClassifier(200, min_samples_leaf=2, class_weight="balanced", random_state=1).fit(X[tr], y[tr])
            p = m.predict(X[te])
            per.append({"test_load_hp": L, "accuracy": float((p == y[te]).mean()),
                        "balanced_accuracy": float(balanced_accuracy_score(y[te], p)), "n": int(te.sum())})
        res[name] = {"per_load": per, "mean_accuracy": float(np.mean([q["accuracy"] for q in per]))}
    model = RandomForestClassifier(300, min_samples_leaf=2, class_weight="balanced", random_state=1).fit(X, y_bin)
    metrics = {
        "dataset": "CWRU Bearing Data Center, 12 kHz drive end, loads 0-3 hp",
        "samples": len(rows), "classes": {c: int((y_loc == c).sum()) for c in sorted(set(y_loc))},
        "test": "leave-one-load-out (train on 3 motor loads, test on the unseen 4th)",
        "results": res,
        "notes": ["Converted to the ESP32's own 1 kHz features, relative to each machine's normal.",
                  "Raw vibration level is NOT used: CWRU normal files were recorded separately and are louder, which would teach a false rule.",
                  "At 1 kHz the model reliably separates healthy vs bearing fault, but NOT the fault location (inner/outer/ball needs kHz data), so only fault yes/no is reported."],
    }
    return model, metrics


def train_process():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import balanced_accuracy_score, precision_recall_fscore_support
    rows = _read_csv(os.path.join(DATA, "ai4i2020.csv"))
    rpm = np.array([float(r["Rotational speed [rpm]"]) for r in rows]); tq = np.array([float(r["Torque [Nm]"]) for r in rows])
    X = np.column_stack([
        np.array([float(r["Process temperature [K]"]) - float(r["Air temperature [K]"]) for r in rows]),
        rpm / np.median(rpm), tq / np.median(tq), (rpm / np.median(rpm)) * (tq / np.median(tq)),
        np.array([float(r["Tool wear [min]"]) / 60 for r in rows])])

    def mode(r):
        for k, n in [("HDF", "heat_dissipation"), ("PWF", "power"), ("OSF", "overstrain"), ("TWF", "tool_wear")]:
            if r[k] == "1":
                return n
        return "none"
    y = np.array([mode(r) for r in rows])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=1)
    m = RandomForestClassifier(300, min_samples_leaf=2, class_weight="balanced_subsample", random_state=1).fit(Xtr, ytr)
    p = m.predict(Xte)
    cls = sorted(set(y))
    pr, rc, f1, sup = precision_recall_fscore_support(yte, p, labels=cls, zero_division=0)
    metrics = {
        "dataset": "AI4I 2020 Predictive Maintenance (UCI), 10,000 records",
        "test": "stratified 70/30 split", "accuracy": float((p == yte).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(yte, p)),
        "per_class": [{"label": c, "precision": float(a), "recall": float(b), "f1": float(f), "n": int(n)}
                      for c, a, b, f, n in zip(cls, pr, rc, f1, sup)],
        "mapping": {"temp_rise": "motor temp - room temp", "speed_ratio": "main vibration freq / learned",
                    "load_ratio": "current / learned current (INA219)", "power_ratio": "speed x load",
                    "wear_hours": "running hours since last repair (maintenance log)"},
        "notes": ["Overall accuracy is high because 97% of records are 'no failure'; balanced accuracy is the honest number.",
                  "Tool-wear failures occur randomly in this dataset and are not predictable from these signals.",
                  "AI4I is a synthetic dataset modelled on a real milling process; use as prior knowledge, then fine-tune with your own labels."],
    }
    model = RandomForestClassifier(300, min_samples_leaf=2, class_weight="balanced_subsample", random_state=1).fit(X, y)
    return model, metrics


def train_all():
    out = {"bearing": None, "process": None, "metrics": {}, "error": None}
    try:
        out["bearing"], out["metrics"]["bearing"] = train_bearing()
        out["process"], out["metrics"]["process"] = train_process()
    except Exception as ex:   # missing data files or scikit-learn
        out["error"] = str(ex)
    return out


def bearing_features(d):
    """ESP32 /data JSON -> bearing-model features (None if the machine is not learned/running)."""
    s = d.get("smart") or {}
    if not s.get("learned") or not s.get("run") or "crest" not in s:
        return None
    bb, b = s.get("bBand") or [0, 0, 0], s.get("band") or [0, 0, 0]
    bdf, bcr = s.get("bDomF") or 0, s.get("bCrest") or 0
    return [s.get("match", 1), (s.get("domF", 0) / bdf) if bdf else 1, (s.get("crest", 0) / bcr) if bcr else 1,
            b[0] - bb[0], b[1] - bb[1], b[2] - bb[2], float(np.log10(max(s.get("harm", 0), 0) + 1e-3))]


def process_features(d, wear_hours):
    s = d.get("smart") or {}
    if not d.get("hasTemp") or not s.get("learned"):
        return None
    temp, amb = d.get("temp") or 0, d.get("amb") or temp
    bdf, bamp = s.get("bDomF") or 0, s.get("bAmp") or 0
    sp = (s.get("domF", 0) / bdf) if bdf else 1.0
    ld = (s.get("amps", 0) / bamp) if (bamp and d.get("hasINA")) else 1.0
    return [temp - amb, sp, ld, sp * ld, wear_hours]
