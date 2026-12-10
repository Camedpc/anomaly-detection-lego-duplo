"""Smoke tests. The fast ones need numpy, scipy and opencv only.

The end-to-end test runs the deployed chain on one scan; it needs openvino, the dataset and the models:
    DUPLO_DATA=path/to/dataset DUPLO_MODELS=path/to/models pytest -k end_to_end
"""
import os, subprocess, sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "duplo_anomaly"))


def test_camera_pose_is_a_rigid_transform():
    import geometry as G
    T = G.cam_pose({j: 0.1 for j in G.JOINTS})
    assert T.shape == (4, 4) and np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-6) and np.allclose(T[3], [0, 0, 0, 1])


def test_fusion_flags_a_mark_and_not_a_reflection():
    import verdict as V
    rng = np.random.default_rng(0); views = 40
    heat = rng.normal(1.0, 0.02, (views, V.T)).astype(np.float32)
    c = int(np.nonzero(V.FACE == 0)[0][len(np.nonzero(V.FACE == 0)[0]) // 2])
    spot = (V.FACE == 0) & (np.abs(V.IY - V.IY[c]) <= 2) & (np.abs(V.IX - V.IX[c]) <= 2)     # a 2.5 mm patch of the stud face
    mark = heat.copy(); mark[:, spot] *= 1.5                   # seen hot in every view: stays after the 25th percentile
    glare = heat.copy(); glare[: views // 10, spot] *= 1.5     # hot in 10 % of the views only (a moving reflection): fades
    mu, sd = np.ones(V.T, np.float32), 0.05
    s_mark, s_glare = V.fuse(mark, mu, sd)[1], V.fuse(glare, mu, sd)[1]
    assert s_mark > 5.93 > s_glare


def test_published_numbers():
    sys.path.insert(0, str(ROOT / "scripts")); import importlib; ev = importlib.import_module("evaluate")
    r = ev.published()
    assert (r["false_alarms"], r["goods"], r["detected_all5"], r["defective"], r["items"]) == (0, 61, 36, 38, 184)


@pytest.mark.skipif(not (os.environ.get("DUPLO_DATA") and os.environ.get("DUPLO_MODELS")), reason="set DUPLO_DATA and DUPLO_MODELS")
def test_end_to_end(tmp_path):
    pytest.importorskip("openvino")
    import verdict as V
    scan = Path(os.environ["DUPLO_DATA"]) / "scans" / "cap_20261206_072323"     # blue, studs up, black ring between the studs
    r = V.run(scan, os.environ["DUPLO_MODELS"], out=tmp_path, log=lambda *a: None)
    assert r["verdict"] == "defect" and r["colour"] == "blue" and r["lie"] == "studs_up"
