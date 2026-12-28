"""Live inference wrapper for the 29-feature research model bundle."""

import json
import sys
from collections import deque
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "prototype"))

from assrd import compat
from assrd.features import add_temporal_features

compat.apply()

BUNDLE_PATH = ROOT / "models" / "research_bundle.joblib"
METRICS_PATH = ROOT / "models" / "research_metrics.json"
WARMUP_WINDOWS = 30
MODEL_LABELS = {"xgboost": "research_xgb", "logistic_regression": "research_lr"}


class ResearchEngine:
    def __init__(self, bundle_path=BUNDLE_PATH, metrics_path=METRICS_PATH):
        self.bundle_path = Path(bundle_path)
        self.metrics_path = Path(metrics_path)
        self.bundle = None
        self.metrics = {}
        self.buffer = deque(maxlen=120)
        if self.bundle_path.exists():
            self.bundle = joblib.load(str(self.bundle_path))
        if self.metrics_path.exists():
            self.metrics = json.loads(self.metrics_path.read_text())

    @property
    def is_loaded(self):
        return self.bundle is not None

    @property
    def feature_count(self):
        return len(self.bundle["features"]) if self.bundle else 0

    def reset(self):
        self.buffer.clear()

    def update(self, create_count, rename_count, delete_count):
        if not self.is_loaded:
            return {}
        self.buffer.append({
            "create_count": int(create_count),
            "rename_count": int(rename_count),
            "delete_count": int(delete_count),
        })
        if len(self.buffer) < WARMUP_WINDOWS:
            return {
                "warmup_remaining": WARMUP_WINDOWS - len(self.buffer),
                "features_used": self.feature_count,
                "predictions": {},
            }

        frame = add_temporal_features(pd.DataFrame(list(self.buffer)))
        row = frame[self.bundle["features"]].iloc[[-1]].to_numpy(dtype=float)
        predictions = {}
        for key, estimator in self.bundle["models"].items():
            threshold = float(self.bundle["thresholds"][key])
            classes = list(getattr(estimator, "classes_", [0, 1]))
            proba = float(estimator.predict_proba(row)[0, classes.index(1)])
            predictions[MODEL_LABELS.get(key, f"research_{key}")] = {
                "prediction": int(proba >= threshold),
                "probability": round(proba, 4),
                "threshold": round(threshold, 4),
                "confidence": round(max(proba, 1 - proba), 4),
                "features_used": self.feature_count,
            }
        return {
            "warmup_remaining": 0,
            "features_used": self.feature_count,
            "predictions": predictions,
        }

    def display_rows(self):
        rows = []
        for key, values in self.metrics.get("models", {}).items():
            rows.append({
                "name": MODEL_LABELS.get(key, f"research_{key}"),
                "accuracy": float(values.get("accuracy", 0.0)),
                "sensitivity": float(values.get("sensitivity", 0.0)),
                "f1_score": float(values.get("f1", 0.0)),
                "prediction_latency_ms": 0.0,
                "test_cost": float(values.get("total_cost", 0.0)),
                "threshold": float(values.get("threshold", 0.5)),
                "roc_auc": float(values.get("roc_auc", 0.0)),
            })
        return rows


research_engine = ResearchEngine()
