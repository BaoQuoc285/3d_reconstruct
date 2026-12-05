import json

import numpy as np

from artrec.stage import load_config, set_seed, write_run_meta


def test_seed_reproducible():
    set_seed(7)
    a = np.random.rand(5)
    set_seed(7)
    b = np.random.rand(5)
    assert np.array_equal(a, b)


def test_run_meta_roundtrip(tmp_path):
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text("tau: 0.02\nseed: 3\n", encoding="utf-8")
    cfg = load_config(cfg_path, {"extra": 1})
    assert cfg == {"tau": 0.02, "seed": 3, "extra": 1}
    p = write_run_meta(tmp_path / "out", "test", cfg, seed=3, inputs={"scene": "x"})
    meta = json.loads(p.read_text(encoding="utf-8"))
    assert meta["stage"] == "test" and meta["seed"] == 3
    assert meta["config"]["tau"] == 0.02
    assert meta["inputs"] == {"scene": "x"}
