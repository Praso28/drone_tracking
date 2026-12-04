"""
End-to-end integration test for the full GPS-Denied Visual Navigation Pipeline.

The real pipeline needs a satellite texture, a FAISS index and a SQLite patch
database that are built offline and are too large to keep in git. This test
builds tiny synthetic stand-ins in a temporary directory so it runs anywhere,
including CI. It checks that the pipeline wiring works end to end; it does not
measure localisation accuracy.
"""

import sqlite3

import numpy as np
import pytest
import yaml
from PIL import Image

cv2 = pytest.importorskip("cv2")
faiss = pytest.importorskip("faiss")

from src.main import GPSDeniedPipeline  # noqa: E402

BBOX = [29.702283, 115.970635, 29.774065, 115.996851]
DESCRIPTOR_DIM = 256


def _make_texture(path, size=1024, seed=0):
    """Writes a textured synthetic 'satellite' image with plenty of corners."""
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (size // 16, size // 16), dtype=np.uint8)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_NEAREST)
    noise = rng.integers(0, 40, (size, size), dtype=np.uint8)
    img = cv2.add(img, noise)
    Image.fromarray(np.stack([img] * 3, axis=-1)).save(path)


def _make_index_and_db(index_path, db_path, n_patches=32, seed=0):
    """Builds a small flat FAISS index and matching SQLite patch table."""
    rng = np.random.default_rng(seed)
    vecs = rng.standard_normal((n_patches, DESCRIPTOR_DIM)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    index = faiss.IndexFlatL2(DESCRIPTOR_DIM)
    index.add(vecs)
    faiss.write_index(index, str(index_path))

    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE patches (
            patch_id INTEGER PRIMARY KEY AUTOINCREMENT,
            tile_x INTEGER, tile_y INTEGER, zoom INTEGER,
            rotation_deg INTEGER, center_lat REAL, center_lon REAL,
            gsd_m_per_px REAL, descriptor_index INTEGER
        )
    """)
    lats = np.linspace(BBOX[0], BBOX[2], n_patches)
    lons = np.linspace(BBOX[1], BBOX[3], n_patches)
    for i in range(n_patches):
        conn.execute(
            "INSERT INTO patches (tile_x, tile_y, zoom, rotation_deg, center_lat, center_lon, "
            "gsd_m_per_px, descriptor_index) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (i, i, 18, 0, float(lats[i]), float(lons[i]), 0.2781, i),
        )
    conn.commit()
    conn.close()


@pytest.fixture
def synthetic_config(tmp_path, monkeypatch):
    texture = tmp_path / "satellite.png"
    index_path = tmp_path / "map_index.faiss"
    db_path = tmp_path / "map_db.sqlite"
    _make_texture(texture)
    _make_index_and_db(index_path, db_path)

    with open("config/jetson.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["map"]["satellite_texture_path"] = str(texture)
    cfg["map"]["bbox"] = BBOX
    cfg["retrieval"]["index_path"] = str(index_path)
    cfg["retrieval"]["db_path"] = str(db_path)

    config_path = tmp_path / "test_config.yaml"
    config_path.write_text(yaml.safe_dump(cfg))

    # The pipeline writes data/flight_log.csv relative to the working directory.
    monkeypatch.chdir(tmp_path)
    return str(config_path)


def test_full_pipeline_e2e_integration(synthetic_config):
    pipeline = GPSDeniedPipeline(synthetic_config, mode="sim")
    assert pipeline.retriever.index is not None
    assert pipeline.retriever.conn is not None

    results = []
    try:
        for _ in range(3):
            results.append(pipeline.run_step())
    finally:
        pipeline.close()

    assert len(results) == 3
    for r in results:
        assert r["status"] == "success", r
        assert r["state"] in [
            "HIGH_CONFIDENCE_TRACKING",
            "UNANCHORED_ACQUISITION",
            "IMU_DEAD_RECKONING",
            "GLOBAL_REFIX",
            "EMERGENCY_HOLD",
        ]
        assert np.isfinite(r["pose"]["latitude"])
        assert np.isfinite(r["pose"]["longitude"])
        assert r["gt_pose"] is not None
