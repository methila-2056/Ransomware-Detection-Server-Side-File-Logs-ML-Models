"""
AI-Based Ransomware Detection and Real-Time File Encryption Alert System
=======================================================================

Main application.

Based on: Aranyi, G., Miseta, T. & Szucs, V. (2026).
"Ransomware detection based on server-side file operation logs using machine learning."
Journal on Information Security, 2026, 8. https://doi.org/10.1186/s13635-026-00229-7

Features: create, rename, delete file operations per 1-second window
Models: Decision Tree, Random Forest, SVM, AdaBoost, XGBoost
Cost Matrix: C_TP=0, C_TN=0, C_FP=1, C_FN=10
"""

import os
import sys
import json
import time
import random
import string
import shutil
import sqlite3
import threading
import traceback
from datetime import datetime
from pathlib import Path
from collections import deque

import joblib
import numpy as np
from flask import Flask, Response, render_template, jsonify, request

from ml import compat  # noqa: F401  installs xgboost/sklearn tag shim if needed
from alerting import AlertManager, LogSink
from monitoring.agent import AbstainingClassifier, CanaryMonitor, HysteresisState

try:
    from watchdog.observers import Observer
    from watchdog.events import FileSystemEventHandler
    HAS_WATCHDOG = True
except ImportError:
    HAS_WATCHDOG = False

BASE_DIR = Path(__file__).resolve().parent
DEMO_DIR = BASE_DIR / "demo_server"
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
RESULTS_DIR = BASE_DIR / "results"

for d in [DEMO_DIR, DATA_DIR, MODELS_DIR, REPORTS_DIR, RESULTS_DIR]:
    d.mkdir(exist_ok=True)

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False

# --- Access control ---------------------------------------------------------
#
# The four POST routes change server state: they start and stop monitoring and
# spawn simulated activity. They were previously unauthenticated while the app
# bound 0.0.0.0, which meant any host on the network could stop detection or
# flood the monitored directory.
#
# A token is required only when one is configured. With no token the endpoints
# stay open, which preserves the zero-setup local demo, but the binding defaults
# to 127.0.0.1 so the open endpoints are not reachable from the network. Setting
# RANSOMWARE_API_TOKEN makes the endpoints require the header.
API_TOKEN = os.environ.get("RANSOMWARE_API_TOKEN", "").strip()
PROTECTED_METHODS = ("POST", "PUT", "PATCH", "DELETE")


@app.before_request
def require_token():
    """Reject unauthenticated state-changing requests when a token is set."""
    if not API_TOKEN:
        return None
    if request.method not in PROTECTED_METHODS:
        return None

    supplied = request.headers.get("X-API-Token", "")
    if not supplied:
        auth = request.headers.get("Authorization", "")
        if auth.startswith("Bearer "):
            supplied = auth[7:].strip()

    if supplied != API_TOKEN:
        return jsonify({"error": "unauthorized",
                        "detail": "provide X-API-Token header or Bearer token"}), 401
    return None


lock = threading.Lock()
event_buffer = deque()
monitoring_active = False
observer = None
monitor_thread = None

# Additional shares to monitor alongside the demo directory. Each keeps its own
# event buffer and rolling history so activity on one share cannot populate the
# temporal features of another.
extra_watches = {}
abstainer = None
hysteresis = None
canary = None
alert_manager = None

current_prediction = {
    "label": "NORMAL",
    "confidence": 0.0,
    "timestamp": None,
    "create_count": 0,
    "rename_count": 0,
    "delete_count": 0,
    "three_state": "NORMAL",
    "alarm": "CLEAR",
    "abstention_rate": 0.0,
}

model = None
scaler = None
model_info = None

# Number of trailing windows kept so temporal features can be built identically
# to training. 30 covers the longest trailing window in ml.streaming.
HISTORY_LENGTH = 30
history = deque(maxlen=HISTORY_LENGTH)


def build_feature_row(features, history_frame=None):
    """Build the input vector the deployed model was trained on.

    Reads the expected feature names from the model metadata so the serving path
    cannot silently drift from the training path.
    """
    import pandas as pd

    expected = (model_info or {}).get("feature_columns")

    if history_frame is None:
        with lock:
            history_frame = pd.DataFrame(list(history))

    if expected is None or list(expected) == ["create_count", "rename_count",
                                              "delete_count"]:
        return np.array([features], dtype=float)

    if len(history_frame) == 0:
        # Not enough history yet to build the temporal features the model
        # expects. Feed the raw counts; the surrounding handler reports the
        # resulting failure rather than letting it kill the monitor thread.
        return np.array([features], dtype=float)

    rows = pd.concat([history_frame, pd.DataFrame([{
        "create_count": features[0],
        "rename_count": features[1],
        "delete_count": features[2],
    }])], ignore_index=True)

    feature_set = (model_info or {}).get("feature_set", "sequence")
    if feature_set == "causal":
        from ml.streaming import add_causal_features
        enriched = add_causal_features(rows)
    else:
        from ml.streaming import add_sequence_features
        enriched = add_sequence_features(rows)

    missing = [c for c in expected if c not in enriched.columns]
    if missing:
        raise ValueError(f"features missing at inference time: {missing}")

    return enriched[list(expected)].tail(1).values.astype(float)

DB_PATH = DATA_DIR / "detections.db"


def init_db():
    conn = sqlite3.connect(str(DB_PATH))
    c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT,
        label TEXT,
        confidence REAL,
        create_count INTEGER,
        rename_count INTEGER,
        delete_count INTEGER
    )""")
    c.execute("""CREATE TABLE IF NOT EXISTS events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT,
        operation TEXT,
        filepath TEXT
    )""")
    conn.commit()
    conn.close()


def store_prediction(label, confidence, cc, rc, dc):
    ts = datetime.now().isoformat()
    conn = sqlite3.connect(str(DB_PATH))
    c = conn.cursor()
    c.execute(
        "INSERT INTO predictions (timestamp,label,confidence,create_count,rename_count,delete_count) VALUES (?,?,?,?,?,?)",
        (ts, label, confidence, cc, rc, dc),
    )
    conn.commit()
    conn.close()
    return ts


def load_model():
    global model, scaler, model_info
    info_path = MODELS_DIR / "best_model_info.json"
    best_path = MODELS_DIR / "best_model.pkl"

    if not best_path.exists():
        print("[ML] No trained model found. Training...")
        from ml.train import train_all_models
        train_all_models()

    model = joblib.load(str(best_path))
    if info_path.exists():
        with open(info_path) as f:
            model_info = json.load(f)
        if model_info.get("use_scaled"):
            scaler = joblib.load(str(MODELS_DIR / "scaler.pkl"))
    print(f"[ML] Model loaded: {model_info.get('model_name', 'unknown') if model_info else 'best_model'}")


def predict(features, history_frame=None):
    """Classify one window.

    ``features`` is the current window's [create, rename, delete] counts.
    ``history_frame`` is a DataFrame of previous windows; when the deployed model
    expects temporal features, the same feature construction used in training is
    applied to the concatenation of history and the current window.

    Falls back to the raw three counts when the model expects only those, and
    reports low confidence rather than crashing when the feature count does not
    match, so a stale model artifact cannot take the monitor down.
    """
    global model, scaler, model_info

    if model is None:
        return "NORMAL", 0.0

    try:
        X = build_feature_row(features, history_frame)
        if scaler is not None:
            X = scaler.transform(X)
        pred = model.predict(X)[0]
        proba = model.predict_proba(X)[0]
    except Exception as exc:  # noqa: BLE001
        print(f"[ML] prediction failed: {exc}")
        return "NORMAL", 0.0

    label = "RANSOMWARE" if pred == 1 else "NORMAL"

    # Return the probability of the *predicted* class, so a confident NORMAL
    # window reports a high number alongside a NORMAL label. Returning the attack
    # probability unconditionally would report 0.98 for a perfectly quiet window,
    # which reads as a near-certain detection and would raise an alarm on silence.
    class_index = int(pred)
    if class_index >= len(proba):
        class_index = len(proba) - 1
    confidence = float(proba[class_index])
    return label, confidence


if HAS_WATCHDOG:
    class FileEventHandler(FileSystemEventHandler):
        """Handler for the primary demo share."""

        def _record(self, op, event):
            if event.is_directory:
                return
            with lock:
                event_buffer.append({
                    "t": time.time(),
                    "op": op,
                    "path": event.src_path,
                })

        def on_created(self, event):
            self._record("create", event)

        def on_deleted(self, event):
            self._record("delete", event)

        def on_moved(self, event):
            self._record("rename", event)


    class RoutedEventHandler(FileSystemEventHandler):
        """Handler bound to one additional share.

        Each additional share keeps its own buffer so that activity on one share
        cannot satisfy another share's counts and produce a detection that
        belongs to neither.
        """

        def __init__(self, share):
            super().__init__()
            self.share = share

        def _record(self, op, event):
            if event.is_directory:
                return
            entry = extra_watches.get(self.share)
            if entry is None:
                return
            with lock:
                entry["events"].append({
                    "t": time.time(), "op": op, "path": event.src_path,
                })

        def on_created(self, event):
            self._record("create", event)

        def on_deleted(self, event):
            self._record("delete", event)

        def on_moved(self, event):
            self._record("rename", event)


def monitor_loop():
    global monitoring_active
    print("[Monitor] Monitoring started")
    from ml.streaming import add_sequence_features
    import pandas as pd

    while monitoring_active:
        now = time.time()
        cutoff = now - 1.0

        with lock:
            recent = [e for e in event_buffer if e["t"] >= cutoff]
            event_buffer.clear()
            for e in recent:
                if e["t"] >= cutoff:
                    event_buffer.append(e)

        cc = sum(1 for e in recent if e["op"] == "create")
        rc = sum(1 for e in recent if e["op"] == "rename")
        dc = sum(1 for e in recent if e["op"] == "delete")

        # The deployed model may expect temporal aggregates as well as the raw
        # three counts. A short rolling history is kept so those features can be
        # built exactly as they were during training. Without this the model
        # receives the wrong feature count and every prediction fails.
        with lock:
            history.append({
                "create_count": cc, "rename_count": rc, "delete_count": dc,
            })
            while len(history) > HISTORY_LENGTH:
                history.pop(0)

        label, confidence = predict([cc, rc, dc], history_frame=None)

        # Three-state output and hysteresis. The paper's fixed 0.5 threshold
        # forces a binary decision on every window; the abstention band lets an
        # undecided window be reported as such instead, and the confirmation
        # counts stop the state flickering on a single quiet second.
        three_state = label
        alarm = "CLEAR"
        if abstainer is not None:
            three_state = abstainer.classify(confidence, datetime.now().isoformat())
        if hysteresis is not None:
            alarm = hysteresis.update(confidence >= 0.5,
                                      datetime.now().isoformat())

        abstention = abstainer.summary()["Abstention Rate"] if abstainer else 0.0

        current_prediction.update({
            "label": label,
            "confidence": round(confidence, 4),
            "timestamp": datetime.now().isoformat(),
            "create_count": cc,
            "rename_count": rc,
            "delete_count": dc,
            "three_state": three_state,
            "alarm": alarm,
            "abstention_rate": abstention,
        })

        store_prediction(label, confidence, cc, rc, dc)

        # Alert dispatch, deduplicated so one attack episode raises one alert.
        if alert_manager is not None and (three_state == "RANSOMWARE"
                                          or alarm == "ALARMING"):
            alert_manager.notify(
                three_state,
                f"Ransomware activity detected ({cc}C/{rc}R/{dc}D per second)",
                {"create": cc, "rename": rc, "delete": dc,
                 "confidence": round(confidence, 4),
                 "alarm": alarm},
                key="demo_server",
                timestamp=time.time(),
            )

        time.sleep(1.0)

    print("[Monitor] Monitoring stopped")


def _rand_name(prefix, ext=".txt"):
    return f"{prefix}_{''.join(random.choices(string.ascii_lowercase, k=6))}{ext}"


def simulate_normal_activity():
    print("[Sim] Normal activity started")
    created_files = []
    try:
        for cycle in range(15):
            n_create = random.randint(2, 5)
            for _ in range(n_create):
                name = _rand_name("doc")
                path = DEMO_DIR / name
                with open(path, "w") as f:
                    f.write(f"Document content iteration {cycle}\n")
                created_files.append(name)

            if created_files and random.random() > 0.3:
                old_name = random.choice(created_files)
                new_name = _rand_name("renamed")
                old_path = DEMO_DIR / old_name
                new_path = DEMO_DIR / new_name
                if old_path.exists():
                    old_path.rename(new_path)
                    created_files.remove(old_name)
                    created_files.append(new_name)

            if created_files and random.random() > 0.6:
                rm_name = random.choice(created_files)
                rm_path = DEMO_DIR / rm_name
                if rm_path.exists():
                    rm_path.unlink()
                    created_files.remove(rm_name)

            time.sleep(0.2)
    except Exception as e:
        print(f"[Sim] Normal error: {e}")
    finally:
        for name in created_files:
            try:
                p = DEMO_DIR / name
                if p.exists():
                    p.unlink()
            except Exception:
                pass
    print("[Sim] Normal activity finished")


def simulate_ransomware_activity():
    print("[Sim] Ransomware-like activity started")
    tag = f"rw_{''.join(random.choices(string.ascii_lowercase, k=4))}"
    created = []
    try:
        for i in range(40):
            name = f"{tag}_{i:04d}.dat"
            path = DEMO_DIR / name
            with open(path, "w") as f:
                f.write("X" * 50)
            created.append(name)

        time.sleep(0.1)

        for name in list(created):
            old_path = DEMO_DIR / name
            new_name = name + ".locked"
            new_path = DEMO_DIR / new_name
            if old_path.exists():
                try:
                    old_path.rename(new_path)
                    created.remove(name)
                    created.append(new_name)
                except Exception:
                    pass

        time.sleep(0.1)

        for name in list(created):
            path = DEMO_DIR / name
            if path.exists():
                try:
                    path.unlink()
                    created.remove(name)
                except Exception:
                    pass
    except Exception as e:
        print(f"[Sim] Ransomware error: {e}")
    finally:
        for name in created:
            try:
                p = DEMO_DIR / name
                if p.exists():
                    p.unlink()
            except Exception:
                pass
    print("[Sim] Ransomware-like activity finished")


@app.route("/")
def dashboard():
    return render_template("index.html")


@app.route("/api/status")
def api_status():
    model_loaded = model is not None
    model_name = model_info.get("model_name", "unknown") if model_info else "none"
    return jsonify({
        "monitoring": monitoring_active,
        "model_loaded": model_loaded,
        "model_name": model_name,
        "demo_dir": str(DEMO_DIR),
        "watchdog": HAS_WATCHDOG,
        "feature_set": model_info.get("feature_set") if model_info else None,
        "feature_count": len(model_info.get("feature_columns", [])) if model_info else 0,
        "decision_threshold": model_info.get("decision_threshold") if model_info else None,
        "auth_required": bool(API_TOKEN),
        "shares": sorted(extra_watches),
        "abstention_rate": abstainer.summary()["Abstention Rate"] if abstainer else 0.0,
        "alerts": alert_manager.stats() if alert_manager else None,
        "canary": canary.status() if canary else None,
    })


@app.route("/api/current-prediction")
def api_current_prediction():
    return jsonify(current_prediction)


@app.route("/api/live-events")
def api_live_events():
    with lock:
        items = list(event_buffer)[-50:]
    events = []
    for e in items:
        events.append({
            "timestamp": datetime.fromtimestamp(e["t"]).isoformat(),
            "operation": e["op"],
            "filepath": os.path.basename(e["path"]),
        })
    return jsonify(events)


@app.route("/api/model-results")
def api_model_results():
    # results/ is the tracked evidence directory and is regenerated by the
    # training pipeline. data/model_results.json was a legacy copy from an early
    # 80-sample run whose scores were all 1.0 at cost 0; serving it showed the
    # dashboard numbers that contradicted the README and the manuscript.
    for candidate in (RESULTS_DIR / "model_results.json",
                      DATA_DIR / "model_results.json"):
        if candidate.exists():
            with open(candidate) as f:
                return jsonify(json.load(f))
    return jsonify([])


@app.route("/api/charts")
def api_charts():
    """Plot-ready series: ROC, precision-recall and the threshold sweep.

    ``results/model_results.json`` already carries the full curves, but they were
    computed and then never displayed, so the evaluation was invisible in the one
    place an operator would look at it. This endpoint extracts the series and
    returns them in the flat form a charting library expects.
    """
    results = None
    for candidate in (RESULTS_DIR / "model_results.json",
                      DATA_DIR / "model_results.json"):
        if candidate.exists():
            with open(candidate) as f:
                results = json.load(f)
            break
    if not results:
        return jsonify({"error": "no results recorded"}), 404

    def series(model, key, xkey, ykey, limit=120):
        """Downsample a curve, keeping both endpoints.

        ROC and PR curves are hundreds of points long; sending every one to a
        browser that then anti-aliases them costs more than it shows. The first
        and last points are always kept because they anchor the axes.

        ``precision_recall_curve`` returns one more precision value than recall
        values, so x and y can differ in length by one. The two are zipped to the
        shorter length rather than sampled independently, which would pair a
        recall value with the wrong precision.
        """
        data = model.get(key)
        if not data:
            return {"x": [], "y": []}
        xs = list(data.get(xkey, []) or [])
        ys = list(data.get(ykey, []) or [])

        n = min(len(xs), len(ys))
        if n == 0:
            return {"x": [], "y": []}
        xs, ys = xs[:n], ys[:n]

        if n <= limit:
            return {"x": xs, "y": ys}

        # Round the stride up. Floor division under-strides: with n=414 and
        # limit=120 a step of 3 yields 138 points, overshooting the cap, whereas
        # ceil(414/120)=4 yields 104 and stays within budget.
        step = max(1, -(-n // limit))
        picked_x = list(xs[::step])
        picked_y = list(ys[::step])
        if picked_x[-1] != xs[-1]:
            picked_x.append(xs[-1])
            picked_y.append(ys[-1])
        return {"x": picked_x, "y": picked_y}

    models = []
    for m in results:
        sweep = m.get("Threshold Sweep") or []
        models.append({
            "Model": m.get("Model"),
            "AUC": m.get("ROC AUC"),
            "AveragePrecision": m.get("Average Precision"),
            "Accuracy": m.get("Accuracy"),
            "Sensitivity": m.get("Sensitivity"),
            "Specificity": m.get("Specificity"),
            "F1": m.get("F1 Score"),
            "TotalCost": m.get("Total Cost"),
            "SelectedThreshold": m.get("Selected Threshold"),
            "LatencyMs": m.get("Avg Latency (ms)"),
            "ROC": series(m, "ROC Data", "FPR", "TPR"),
            "PR": series(m, "PR Data", "Recall", "Precision"),
            "Sweep": [
                {"threshold": r.get("Threshold"),
                 "sensitivity": r.get("Sensitivity"),
                 "specificity": r.get("Specificity"),
                 "cost": r.get("Total Cost")}
                for r in sweep
            ],
            "Confusion": m.get("Confusion Matrix"),
            "PerEpisode": m.get("Per Episode Detection"),
        })

    scale = None
    scale_path = RESULTS_DIR / "scale_curve.json"
    if scale_path.exists():
        try:
            with open(scale_path) as f:
                raw = json.load(f)
            if raw.get("Curves"):
                scale = {"Models": raw["Curves"],
                         "Sizes": raw.get("Sizes"),
                         "BasePaper": raw.get("Base Paper")}
        except (OSError, ValueError):
            scale = None

    return jsonify({"models": models, "scale": scale})


@app.route("/api/detection-history")
def api_detection_history():
    limit = request.args.get("limit", 100, type=int)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,))
    rows = [dict(row) for row in c.fetchall()]
    conn.close()
    return jsonify(rows)


@app.route("/api/start-monitoring", methods=["POST"])
def api_start_monitoring():
    global monitoring_active, observer, monitor_thread
    if monitoring_active:
        return jsonify({"status": "already_running"})

    # A fresh history per run. Reusing the previous run's windows would seed the
    # temporal features with stale counts and make the first detections of the new
    # run depend on what happened before it started.
    with lock:
        history.clear()

    monitoring_active = True
    if HAS_WATCHDOG:
        handler = FileEventHandler()
        observer = Observer()
        observer.schedule(handler, str(DEMO_DIR), recursive=True)
        observer.start()

        # Attach observers for any shares registered while monitoring was off.
        for name, info in extra_watches.items():
            if info.get("observer") is None:
                obs = Observer()
                obs.schedule(RoutedEventHandler(name), info["path"], recursive=True)
                obs.start()
                info["observer"] = obs

    monitor_thread = threading.Thread(target=monitor_loop, daemon=True)
    monitor_thread.start()
    return jsonify({"status": "started", "shares": sorted(extra_watches)})


@app.route("/api/stop-monitoring", methods=["POST"])
def api_stop_monitoring():
    global monitoring_active, observer
    monitoring_active = False
    if observer:
        observer.stop()
        observer.join(timeout=3)
        observer = None
    for info in extra_watches.values():
        obs = info.get("observer")
        if obs is not None:
            obs.stop()
            obs.join(timeout=3)
            info["observer"] = None
    return jsonify({"status": "stopped"})


@app.route("/api/simulate/normal", methods=["POST"])
def api_simulate_normal():
    t = threading.Thread(target=simulate_normal_activity, daemon=True)
    t.start()
    return jsonify({"status": "started", "type": "normal"})


@app.route("/api/simulate/ransomware", methods=["POST"])
def api_simulate_ransomware():
    t = threading.Thread(target=simulate_ransomware_activity, daemon=True)
    t.start()
    return jsonify({"status": "started", "type": "ransomware_like"})


# --- Additional shares ------------------------------------------------------

@app.route("/api/shares", methods=["GET"])
def api_shares():
    """List the shares currently being watched."""
    return jsonify({
        "demo": {"path": str(DEMO_DIR), "buffered_events": len(event_buffer)},
        "additional": {
            name: {
                "path": info["path"],
                "buffered_events": len(info["events"]),
                "observer_running": bool(info.get("observer")),
            }
            for name, info in extra_watches.items()
        },
    })


@app.route("/api/shares", methods=["POST"])
def api_add_share():
    """Begin watching an additional directory.

    Each share gets an independent observer and event buffer so that activity on
    one share cannot contribute to another's detection.
    """
    payload = request.get_json(silent=True) or {}
    name = payload.get("name")
    path = payload.get("path")

    if not name or not path:
        return jsonify({"error": "name and path are required"}), 400
    if name in extra_watches:
        return jsonify({"error": f"share {name!r} already watched"}), 409

    target = Path(path).expanduser()
    try:
        resolved = target.resolve()
    except OSError as exc:
        return jsonify({"error": f"cannot resolve path: {exc}"}), 400

    if not resolved.is_dir():
        return jsonify({"error": "path is not an existing directory"}), 400

    extra_watches[name] = {
        "path": str(resolved),
        "events": deque(),
        "observer": None,
    }

    if monitoring_active and HAS_WATCHDOG:
        handler = RoutedEventHandler(name)
        obs = Observer()
        obs.schedule(handler, str(resolved), recursive=True)
        obs.start()
        extra_watches[name]["observer"] = obs

    return jsonify({"status": "watching", "name": name, "path": str(resolved)})


@app.route("/api/shares/<name>", methods=["DELETE"])
def api_remove_share(name):
    """Stop watching a share and release its observer."""
    info = extra_watches.pop(name, None)
    if info is None:
        return jsonify({"error": "unknown share"}), 404

    obs = info.get("observer")
    if obs is not None:
        obs.stop()
        obs.join(timeout=3)
    return jsonify({"status": "stopped watching", "name": name})


# --- Export -----------------------------------------------------------------

def _rows_to_csv(rows, columns):
    import csv
    import io

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buffer.getvalue()


@app.route("/api/export/history.csv")
def api_export_history_csv():
    """Detection history as CSV."""
    limit = request.args.get("limit", 1000, type=int)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute(
        "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,))]
    conn.close()

    columns = ["id", "timestamp", "label", "confidence",
               "create_count", "rename_count", "delete_count"]
    csv_text = _rows_to_csv(rows, columns)
    return Response(csv_text, mimetype="text/csv", headers={
        "Content-Disposition": "attachment; filename=detection_history.csv"})


@app.route("/api/export/model_results.json")
def api_export_model_results():
    """Recorded model results, preferring the tracked results directory."""
    for candidate in (RESULTS_DIR / "model_results.json",
                      DATA_DIR / "model_results.json"):
        if candidate.exists():
            with open(candidate) as f:
                payload = json.load(f)
            return Response(json.dumps(payload, indent=2),
                            mimetype="application/json", headers={
                "Content-Disposition":
                    "attachment; filename=model_results.json"})
    return jsonify({"error": "no results recorded"}), 404


@app.route("/api/export/report.csv")
def api_export_report_csv():
    """One row per model with the headline metrics."""
    results = None
    for candidate in (RESULTS_DIR / "model_results.json",
                      DATA_DIR / "model_results.json"):
        if candidate.exists():
            with open(candidate) as f:
                results = json.load(f)
            break
    if results is None:
        return jsonify({"error": "no results recorded"}), 404

    columns = ["Model", "Accuracy", "Sensitivity", "Specificity", "F1 Score",
               "ROC AUC", "Average Precision", "Avg Latency (ms)",
               "Total Cost", "TP", "TN", "FP", "FN"]
    flat = [{k: r.get(k) for k in columns} for r in results]
    return Response(_rows_to_csv(flat, columns), mimetype="text/csv", headers={
        "Content-Disposition": "attachment; filename=model_report.csv"})


# --- Explainability ---------------------------------------------------------

@app.route("/api/explain/current")
def api_explain_current():
    """Attribute the current prediction to its input features."""
    if model is None:
        return jsonify({"error": "no model loaded"}), 503

    from ml.explain import explain_prediction

    row = build_feature_row(
        [current_prediction["create_count"],
         current_prediction["rename_count"],
         current_prediction["delete_count"]])

    columns = model_info.get("feature_columns") if model_info else None
    if columns is None:
        return jsonify({"error": "model metadata has no feature_columns"}), 503

    expected = len(columns)
    if expected > 3 and len(history) == 0:
        # The temporal features need a rolling history. Until enough windows have
        # elapsed there is nothing to attribute, and saying so is more useful
        # than the shape mismatch sklearn would raise.
        return jsonify({
            "error": "insufficient history for temporal features",
            "detail": f"model expects {expected} features; "
                      f"{len(history)} of 30 windows collected so far",
            "required_windows": HISTORY_LENGTH,
        }), 425

    try:
        with lock:
            background = _history_matrix(columns)
        explanation = explain_prediction(model, row, feature_names=columns,
                                        background=background, repeats=8)
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": str(exc)}), 500

    return jsonify({
        "prediction": current_prediction,
        "explanation": explanation,
        "note": "path importance uses the first tree of an ensemble and is an "
                "approximation of the ensemble decision",
    })


def _history_matrix(columns):
    """Recent window history as a background sample for permutation."""
    import pandas as pd
    from ml.streaming import add_causal_features, add_sequence_features

    rows = list(history)
    if not rows:
        return None

    frame = pd.DataFrame(rows)
    feature_set = (model_info or {}).get("feature_set", "sequence")
    enriched = (add_causal_features(frame) if feature_set == "causal"
                else add_sequence_features(frame))
    missing = [c for c in columns if c not in enriched.columns]
    if missing:
        return None
    return enriched[columns].values.astype(float)


def ensure_demo_files():
    placeholder = DEMO_DIR / ".monitor_target"
    if not placeholder.exists():
        placeholder.write_text("monitor target")


def init_services():
    """Wire up the operational layer: hysteresis, abstention, canary, alerting.

    Called once the model is loaded so the decision threshold and abstention band
    can be derived from the model's own configuration.
    """
    global abstainer, hysteresis, canary, alert_manager

    threshold = (model_info or {}).get("decision_threshold", 0.5) or 0.5
    hysteresis = HysteresisState(raise_after=2, clear_after=3)
    abstainer = AbstainingClassifier(threshold=threshold, margin=0.10)
    canary = CanaryMonitor(DEMO_DIR)
    canary.ensure_canary()

    if alert_manager is None:
        alert_manager = AlertManager(sinks=[LogSink()])


if __name__ == "__main__":
    print("=" * 70)
    print("  AI-BASED RANSOMWARE DETECTION")
    print("  AND REAL-TIME FILE ENCRYPTION ALERT SYSTEM")
    print("  Based on Aranyi, G., Miseta, T. & Szucs, V. (2026)")
    print("  Journal on Information Security, 2026, 8")
    print("  DOI: 10.1186/s13635-026-00229-7")
    print("=" * 70)

    init_db()
    ensure_demo_files()
    load_model()
    init_services()

    # Loopback by default. The POST routes change server state and are only
    # token-protected when RANSOMWARE_API_TOKEN is set, so binding to every
    # interface would expose them to the network in that configuration.
    host = os.environ.get("RANSOMWARE_HOST", "127.0.0.1")
    port = int(os.environ.get("RANSOMWARE_PORT", "5000"))

    print(f"\nDashboard: http://{host}:{port}")
    if API_TOKEN:
        print("API: token required for state-changing routes")
    else:
        print("API: no token set (RANSOMWARE_API_TOKEN); "
              "state-changing routes are open on loopback only")
    print("=" * 70)

    app.run(host=host, port=port, debug=False, threaded=True, use_reloader=False)
