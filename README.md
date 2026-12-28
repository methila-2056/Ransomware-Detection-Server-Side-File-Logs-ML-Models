# Ransomware Detection System

[![License: Academic Research](https://img.shields.io/badge/License-Academic%20Research-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.1.1-green.svg)](https://flask.palletsprojects.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.1.3-red.svg)](https://xgboost.readthedocs.io/)
[![Tests: 174 passing](https://img.shields.io/badge/Tests-174%20passing-brightgreen.svg)](#testing)

> **Real-time ransomware detection from server-side file operation telemetry using cost-sensitive machine learning.**

An end-to-end research and deployment platform that detects ransomware by observing *how* files are operated on at the server — not by inspecting file contents. Per-second operation counters feed a live six-model ensemble and a 29-feature temporal research engine, with results streamed to an interactive WebSocket dashboard and persisted to SQLite.

Grounded in **Aranyi, G., Miseta, T., & Szucs, V. (2026)**, *"Ransomware detection based on server-side file operation logs using machine learning"*, Journal on Information Security, 2026:8, DOI `10.1186/s13635-026-00229-7`.

---

## Table of Contents

- [Why Server-Side Operation Logs](#why-server-side-operation-logs)
- [Highlights](#highlights)
- [Achievements](#achievements)
- [Dashboard Preview](#dashboard-preview)
- [System Architecture](#system-architecture)
- [Dual Inference Design](#dual-inference-design)
- [Experimental Results](#experimental-results)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [REST & WebSocket API](#rest--websocket-api)
- [Testing](#testing)
- [Limitations & Responsible Use](#limitations--responsible-use)
- [Documentation](#documentation)
- [Citation & License](#citation--license)

---

## Why Server-Side Operation Logs

Ransomware encrypts files by issuing bursts of create, write, rename and delete operations. Content-based scanners and endpoint agents can be bypassed or run only on the client; server-side operation logs remain observable at the file server, where a bulk encryption spree produces a distinctive statistical footprint.

This project turns that observation into a measurable detection pipeline:

1. Aggregate filesystem activity into **1-second windows**.
2. Extract operation counts and, in the research pipeline, **26 trailing temporal features** over 3/5/10/30-second horizons.
3. Score each window with **cost-sensitive models** (`C_FP = 1`, `C_FN = 10`) so a missed attack is penalised ten times more than a false alarm.
4. Apply **validation-selected thresholds** and raise real-time alerts over Socket.IO.

## Highlights

| Capability | Implementation |
|---|---|
| Live detection | 6-model ensemble (`XGBoost` primary) over 5 counters: `nc` create, `nw` write, `nr` read, `nm` rename/move, `nu` delete/unlink |
| Research detection | 29-feature pipeline (3 raw counts + 26 temporal features) integrated live via `research_engine.py` after a 30-second warmup |
| Cost sensitivity | `C_FP = 1`, `C_FN = 10`, GridSearchCV with recall scoring, validation-selected decision thresholds |
| Evaluation | Episode-aware splits, 5-fold CV, cost curves, 6-model comparison, feature ablation, zero-day leave-one-family-out, mimicry, rate-limit and scale stress tests |
| Monitoring modes | `simulation.py` (4 benign profiles, 5 ransomware families) and `real_monitor.py` (Watchdog-based real folder monitoring) |
| Persistence & UI | SQLite telemetry, alerts and attack sessions; Flask + Socket.IO dashboard with live metrics, per-model verdicts, confusion matrix and charts |
| Verification | 174 automated tests passing across `tests/` and `prototype/tests/` |

## Achievements

**Repository** — 107 commits, 215 tracked files on `main`, 174 passing tests.

**System engineering**
- Built a complete Flask + Socket.IO real-time detection platform with SQLite persistence, dual simulation/Watchdog monitoring modes, live per-model verdicts, alerts and confusion-matrix tracking.
- Trained and shipped 6 production ML models plus a live 29-feature research engine (`research_engine.py`, `models/research_bundle.joblib`) with 30-second rolling temporal features integrated into the dashboard and REST API.
- Added one-click Windows startup and training batch scripts, REST/WebSocket API, and a 10-document technical documentation suite.

**Research & measured results (emulated traces, episode-aware split)**
- Implemented the full ASSRD research pipeline in `prototype/assrd/` (phases 1–3, cost-sensitive thresholds, PSI drift, tree-path/permutation attribution, ablation, zero-day, mimicry, rate-limit and 2.5M-window scale tests).
- Tuned XGBoost reached **99.25% sensitivity at cost 62** — an **89% cost reduction** from its untuned 568 — with AdaBoost at **98.87% / cost 98**; best ROC-AUC **99.85%** (Random Forest).
- Temporal features lifted AUROC from **95.64% → 99.97%** and cut ablation cost from **2504 → 113**; zero-day mean sensitivity **84.99%**; throughput **515,323 windows/s** at 2.5M-window scale.

**Presentation & research integrity**
- Produced three presentation decks: original, factually corrected (107 verified fixes removing unsupported deep-learning/SHAP claims and fabricated numbers), and an 18-slide professional deck with verified charts.
- Corrected the cost-reporting inconsistency by publishing both default 0.5 and cost-tuned operating points across README, charts and slides, with explicit cross-dataset caveats.
- Archived superseded 100%-accuracy toy artifacts under `legacy/` while keeping full provenance.

## Dashboard Preview

![Live Web Dashboard](docs/assets/dashboard.png)

*Dashboard running locally: live operation counters, per-model predictions, runtime metrics and alert feed (dark theme, real-time Socket.IO updates).*

## System Architecture

![System Architecture](docs/assets/architecture.png)

```mermaid
flowchart LR
    A["Simulation Source<br/>simulation.py"] --> C["1-Second Windowing<br/>nc, nw, nr, nm, nu"]
    B["Real Filesystem<br/>real_monitor.py (Watchdog)"] --> C
    C --> D["Live 5-Feature Ensemble<br/>ml_engine.py<br/>RF / SVM / DT / AdaBoost / XGB / LR"]
    C --> E["Research 29-Feature Engine<br/>research_engine.py<br/>3 counts + 26 temporal features"]
    D --> F["Flask + Socket.IO Core<br/>app.py : process_tick()"]
    E --> F
    F --> G["Web Dashboard<br/>templates/ + static/"]
    F --> H["SQLite Store & Alerts<br/>database.py"]
```

**Data flow:** file operations (simulated or watched on disk) are bucketed into one-second windows. `app.py:process_tick` dispatches each window to both inference engines, updates runtime metrics and confusion counts, logs telemetry periodically to SQLite, and broadcasts a `tick_update` event with all model verdicts and alerts to every connected browser client.

## Dual Inference Design

| Engine | Features | Models | Role |
|---|---|---|---|
| Live production ensemble | 5 (`nc, nw, nr, nm, nu`) | Random Forest, SVM, Decision Tree, AdaBoost, XGBoost, Logistic Regression | Immediate low-latency detection; XGBoost drives primary alerts |
| Research engine (`research_engine.py`) | 29 (3 counts + 26 trailing temporal features from `prototype/assrd/features.py`) | XGBoost, Logistic Regression from `models/research_bundle.joblib` | Temporal/ablation-driven detection, shown live in the model comparison table after 30 seconds of rolling history |

Both engines share the same cost model (`C_FP = 1`, `C_FN = 10`) and emit `prediction`, `probability`, `confidence` and `threshold` in each tick. Switching monitoring modes or resetting metrics clears the rolling buffer.

## Experimental Results

All numbers below are measured on **emulated behavioural traces** (`ml/traces.py`, `prototype/assrd/data.py`) with episode-aware train/validation/test splits, not on real malware samples. This distinction is stated explicitly in `results/run_manifest.json` and `conference/base_paper_analysis.md`.

### Six-Model Comparison (26-sequence features, `results/model_results.csv` + `results/model_results.json`)

Every model is evaluated twice: at the **default 0.5 probability threshold** and at its **validation-selected, cost-minimising threshold** (`C_FP = 1`, `C_FN = 10`). A default threshold is *not* cost-optimised — which is why all six default costs exceed the base paper's tuned cost of 175.

| Model | Accuracy (@0.5) | Sensitivity (@0.5) | Cost (@0.5) | Tuned Threshold | Sensitivity (tuned) | Cost (tuned) |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost | 96.69% | 89.45% | 568 | 0.06 | **99.25%** | **62** |
| AdaBoost | 98.29% | 95.29% | 258 | 0.44 | 98.87% | **98** |
| Random Forest | 97.57% | 92.28% | 416 | 0.38 | 96.42% | 201 |
| Logistic Regression | 98.03% | 96.61% | 200 | 0.46 | 96.61% | 204 |
| SVM | 96.43% | 88.70% | 609 | 0.32 | 90.21% | 531 |
| Decision Tree | 96.27% | 87.95% | 648 | 0.84 | 87.95% | 648 |

Best ROC-AUC: Random Forest **99.85%**; best default accuracy: AdaBoost **98.29%**.

![Model Metrics](docs/assets/model_metrics.png)

### Cost-Sensitive Ranking vs. Base Paper

The base paper's tuned XGBoost achieved **91.87% sensitivity** (192/209 attack seconds) at **cost 175** on real malware. At the default 0.5 threshold, every model in our benchmark costs more than 175 (200–648) simply because 0.5 is not cost-optimised for `C_FN = 10 C_FP`. After validation-selected threshold tuning, our XGBoost operating point reaches **99.25% sensitivity at cost 62** — an **89% cost reduction from its own untuned 568** — and AdaBoost reaches **98.87% at cost 98**; both tuned operating points fall below 175.

Because the paper's 175 is measured over 209 real attack seconds and our 62 over 1,932 emulated test windows, the absolute costs are **not directly comparable**. The defensible claim is methodological: cost-sensitive threshold tuning cuts cost sharply while maintaining high sensitivity on our benchmark, not superior real-world performance.

![Cost Comparison](docs/assets/cost_bars.png)

![Sensitivity Comparison](docs/assets/sensitivity_bars.png)

### Robustness & Ablation

- **Feature ablation:** raw 3 counts only → AUROC 95.64%, Sensitivity@0.5 58.08%, Cost 2504; adding the 26 temporal features → AUROC **99.97%**, Sensitivity@0.4 **100%**, Cost **113**.
- **Zero-day (leave-one-family-out):** mean sensitivity **84.99%**, specificity **99.78%**.
- **Mimicry attack:** sensitivity **79.72%**.
- **Rate-limited low-and-slow (`<15 ops/s`):** sensitivity collapses to **0%** — documented as an open limitation.
- **Scale test (2.5M windows):** XGBoost sensitivity 96.70%, specificity 99.88%, AUROC 99.96%; throughput 73,342 events/s, 515,323 windows/s.

![Feature Ablation](docs/assets/ablation.png)

## Quick Start

### Prerequisites

- Python 3.12+
- `pip`

### Installation & Run

```bash
git clone https://github.com/methila-2056/Ransomware-Detection-Server-Side-File-Logs-ML-Models.git
cd Ransomware-Detection-Server-Side-File-Logs-ML-Models
pip install -r requirements.txt
python app.py
```

Open **http://localhost:5000**. Use the dashboard controls to start simulation or select real folders, force an attack, adjust speed, or reset metrics.

### Retrain Models

Pre-trained artifacts are committed in `models/` (including `research_bundle.joblib`). To retrain:

```bash
python ml_engine.py            # 5-feature production ensemble
python prototype/assrd/phase2.py --help   # 29-feature research pipeline
```

## Project Structure

| Path | Description |
|---|---|
| `app.py` | Flask application, WebSocket handlers, `process_tick()` inference loop and REST API |
| `ml_engine.py`, `config.py`, `database.py`, `utils.py` | Production ML engine, settings, SQLite persistence and helpers |
| `simulation.py`, `real_monitor.py`, `monitoring/`, `alerting/` | Simulated attack generator, Watchdog monitor, monitoring and alerting modules |
| `research_engine.py` | Live 29-feature rolling inference wrapper for `models/research_bundle.joblib` |
| `ml/` | Research pipeline: traces, attack simulation, streaming features, training, scaling, zero-day eval, statistics |
| `prototype/assrd/` | ASSRD research experiments: `data.py`, `features.py`, `splits.py`, `models.py`, `metrics.py`, `phase2.py`, `phase3.py`, `ablation.py`, `rebaseline.py` |
| `models/` | Serialized production models, scalers, `best_model_info.json`, `research_bundle.joblib`, `research_metrics.json` |
| `results/`, `reports/` | Verified model results, ablation and robustness outputs, run manifests |
| `templates/`, `static/` | Dashboard HTML, CSS and JavaScript client |
| `tests/`, `prototype/tests/` | Unit, integration, security and research-pipeline test suites |
| `conference/` | Base-paper analysis, technical audits and manuscript support material |
| `benchmarks/`, `scripts/`, `tools/` | Ingestion benchmarks, helper scripts and documentation generators |
| `docs/assets/` | Architecture diagram, dashboard screenshot and verified evaluation charts |
| `legacy/` | Superseded early 100%-accuracy toy artifacts, retained for provenance only |
| `*.pptx` | Original, factually corrected, and professionally redesigned presentation decks |
| `*.md` (root) | `TECHNICAL.md`, `PAPER.md`, `STRUCTURE.md`, `TRAINING.md`, `ROADMAP.md`, `API_REFERENCE.md`, `DEPLOYMENT.md`, `CONTRIBUTING.md`, `SECURITY.md`, `CHANGELOG.md` |

## REST & WebSocket API

| REST Endpoint | Purpose |
|---|---|
| `GET /api/status` | Mode, model status, `research_loaded`, `research_features`, runtime metrics |
| `GET /api/history` | Tick history and recent alerts |
| `GET /api/models` | Model comparison table and `research_metrics` |
| `GET /api/folders` | Available monitoring folders |
| `GET /api/monitor_events` | Recent real-monitor file events |
| `GET /api/stats` | Database statistics, alerts and attack sessions (API key protected when configured) |

**Client → Server WebSocket:** `start_simulation`, `stop_simulation`, `start_monitoring`, `stop_monitoring`, `force_attack`, `set_speed`, `reset_metrics`.
**Server → Client WebSocket:** `initial_data`, `tick_update`, `mode_status`, `attack_forced`, `speed_updated`, `metrics_reset`.

Full payload schema: see [API_REFERENCE.md](API_REFERENCE.md).

## Testing

```bash
pytest tests -q             # 61 tests: unit, integration, security
pytest prototype/tests -q   # 113 passed, 1 skipped (symlinks unavailable on this platform)
```

Total: **174 passing tests**, 1 platform-dependent skip.

## Limitations & Responsible Use

- **Emulated evaluation only:** training and test traces are synthetically generated from behavioural profiles. No real malware was executed, and no external malware dataset was used. Reported figures demonstrate the method and pipeline, not real-world deployable accuracy.
- **Low-and-slow attacks:** rate-limited activity below 15 operations/second falls below the detector's signal floor (0% sensitivity in the stress test).
- **Real monitoring has no ground-truth labels:** live Watchdog mode displays detections without labelled validation.
- **Defensive research only:** this code is intended for academic study and defensive detection research; it does not implement encryption or offensive capability.

## Documentation

- [API Reference](API_REFERENCE.md) — REST endpoints and WebSocket events
- [Technical Documentation](TECHNICAL.md) — architecture and implementation details
- [Paper Notes](PAPER.md) — research narrative aligned with the base paper
- [Base Paper Analysis](conference/base_paper_analysis.md) — verified author numbers and cost interpretation
- [Training Guide](TRAINING.md) — dataset generation and model training
- [Deployment Guide](DEPLOYMENT.md) — deployment considerations
- [Roadmap](ROADMAP.md) — planned enhancements
- [Contributing](CONTRIBUTING.md) & [Security](SECURITY.md)

## Citation & License

If you build on this work, please cite the original paper:

```bibtex
@article{aranyi2026ransomware,
  title={Ransomware detection based on server-side file operation logs using machine learning},
  author={Aranyi, Gabor and Miseta, Tamas and Szucs, Viktor},
  journal={Journal on Information Security},
  year={2026},
  volume={2026},
  number={8},
  doi={10.1186/s13635-026-00229-7}
}
```

Released for **academic research use only** — see [LICENSE](LICENSE).
