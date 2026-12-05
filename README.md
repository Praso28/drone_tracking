# GPS-Denied Visual Navigation for UAVs

[![Tests](https://github.com/Praso28/drone_tracking/actions/workflows/test.yml/badge.svg)](https://github.com/Praso28/drone_tracking/actions/workflows/test.yml) ![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white) ![TensorRT](https://img.shields.io/badge/TensorRT-FP16-76B900?logo=nvidia&logoColor=white) ![Jetson](https://img.shields.io/badge/Edge-Jetson_Orin_Nano-76B900?logo=nvidia&logoColor=white) ![License](https://img.shields.io/badge/License-MIT-blue)

Estimates a drone's position without GPS by matching what its downward camera sees against a pre-built database of georeferenced satellite map patches. The pipeline runs on a Jetson Orin Nano edge node and sends position fixes to the flight controller over MAVLink.

**Project page:** https://praso28.github.io/drone_tracking/ (overview and results; the system itself needs a Jetson, camera and flight controller, so there is no hosted app).

**Pipeline:** SuperPoint keypoints (ONNX / TensorRT FP16) → FAISS IVFPQ map-patch retrieval within an EKF-based spatial prior → LightGlue matching + RANSAC → pixel-to-lat/lon pose → Extended Kalman Filter fused with IMU → MAVLink `VISION_POSITION_ESTIMATE`.

```mermaid
flowchart LR
    A[Downward camera / UAV-VisLoc stream] -->|ZMQ| B[SuperPoint TRT FP16]
    B --> C[FAISS IVFPQ retrieval<br/>spatial prior radius]
    C --> D[LightGlue + RANSAC]
    D --> E[Pixel to lat/lon]
    E --> F[EKF + IMU fusion]
    F --> G[MAVLink to flight controller]
    H[(Satellite map DB<br/>SQLite + FAISS)] --> C
```

### Highlights

- **Multi-phase state machine**: unanchored acquisition, high-confidence visual tracking, IMU dead reckoning, and global re-fix when tracking is lost.
- **Split architecture**: a PC ground station compiles maps and streams data; the Jetson runs the real-time navigation loop.
- **Evaluated on the public UAV-VisLoc dataset**, with CEP-50 / CEP-95 / RMSE tooling and a pytest suite (unit + end-to-end).

### Status

Proof of concept. Accuracy is currently limited by a small 100-patch map database; see [technical_report.md](technical_report.md) for the measured errors, limitations, and next steps.

### How this was built

Developed with heavy use of an AI coding agent (Google Antigravity), which authored many of the commits. The maintainer directed the design, integration, and on-device testing.

---

## Quick start (no hardware needed)

```bash
git clone https://github.com/Praso28/drone_tracking
cd drone_tracking
pip install -e ".[dev]"
python -m pytest tests/ -v
```

The integration test runs the whole pipeline (frame, SuperPoint fallback extractor, FAISS retrieval, matching, EKF, MAVLink bridge) against a tiny synthetic map it builds on the fly, so it needs no dataset, GPU or flight controller. It checks the wiring, not accuracy.

On a Jetson, install the edge extras instead: `pip install -e ".[jetson]"`, then follow [docs/OPERATIONS.md](docs/OPERATIONS.md).

---

## Architecture & Directory Structure

```
drone_tracking/
├── config/                   # System configuration specs
│   ├── jetson.yaml           # Edge node runtime configuration (Jetson Orin Nano)
│   ├── sim.yaml              # Simulation configuration
│   └── uav_visloc.yaml       # UAV-VisLoc dataset spec
│
├── docs/                     # Operations & Hardware Documentation
│   ├── OPERATIONS.md         # Operational runbook & data sync procedures
│   └── HARDWARE.md           # Jetson hardware specs & MAVLink setup
│
├── src/                      # Production Edge Navigation Engine
│   ├── camera/               # Video frame ingestion (ZMQ Receiver, Sim Camera)
│   ├── inference/            # Feature extraction (SuperPoint ONNX, TensorRT)
│   ├── retrieval/            # Vector map retrieval (FAISS IVFPQ, SQLite Georef)
│   ├── fusion/               # EKF state estimation & health monitoring
│   ├── comms/                # MAVLink telemetry bridge (VISION_POSITION_ESTIMATE)
│   └── main.py               # Edge state machine control loop
│
├── shared/                   # Shared Protocol & Geospatial Utilities
│   ├── geo/                  # WGS84 tile math, GSD scaling, pose homography
│   ├── protocol/             # Binary ZMQ telemetry packet definitions
│   └── logging_cfg.py        # Structured logging configuration
│
├── offline_tools/            # PC Ground Station Pipeline Tools
│   ├── dataset/              # UAV-VisLoc compiler & telemetry streamer
│   ├── indexer/              # FAISS IVFPQ vector index trainer
│   └── map/                  # Satellite patch compiler
│
├── scripts/                  # Operational Utility Scripts
│   ├── build_map.sh          # Two-step satellite map compiler script
│   ├── sync_to_jetson.sh     # Codebase & map database synchronization script
│   ├── setup_jetson.sh       # Edge node environment bootstrapper
│   └── export_trt_engines.sh # TensorRT FP16 model exporter
│
├── site/                     # Project page (deployed to GitHub Pages)
│
├── tests/                    # Automated Test Suite (Pytest)
│   ├── unit/                 # Unit tests for geometry, fusion, camera, map tools
│   └── integration/          # End-to-end multi-phase state machine test
└── README.md
```

---

## Operational Workflow

### 1. Build Satellite Map Database (PC Ground Station)

Compile the satellite map database and train the compressed FAISS index for a target flight sequence:

```bash
bash scripts/build_map.sh 01 /path/to/UAV_VisLoc_dataset
```

This generates `data/map_db.sqlite` and `data/map_index.faiss`.

### 2. Synchronize Map Data to Jetson Orin Nano

Transfer the codebase and compiled map database to the Jetson edge node:

```bash
JETSON_IP="10.1.1.75" bash scripts/sync_to_jetson.sh
```

### 3. Start Telemetry Streamer (PC Ground Station)

Stream real drone video frames and authentic flight telemetry over ZMQ:

```bash
python3 offline_tools/dataset/uav_visloc_streamer.py --sequence 01 --fps 30
```

### 4. Execute Edge Engine (Jetson Orin Nano)

Run real-time edge navigation on the Jetson Orin Nano:

```bash
python3 -m src.main --config config/jetson.yaml --mode zmq --pc-host 10.1.1.13 --steps 50
```

---

## Verification & Automated Test Suite

Run the automated test suite:

```bash
python3 -m pytest tests/ -v
```

Evaluate horizontal positioning error metrics (CEP-50, CEP-95, RMSE):

```bash
python3 tools/evaluate_cep_metrics.py
```

---

## Dataset

Evaluation uses the public UAV-VisLoc dataset: Xu et al., *UAV-VisLoc: A Large-scale Dataset for UAV Visual Localization*, 2024 ([arXiv:2405.11936](https://arxiv.org/abs/2405.11936)). The dataset is not included in this repository.

---

## Documentation Links

* [Technical Report](technical_report.md)
* [Operational Runbook](docs/OPERATIONS.md)
* [Hardware & MAVLink Specifications](docs/HARDWARE.md)
* [Contributor Guidelines](CONTRIBUTING.md)
* [Software License](LICENSE)
