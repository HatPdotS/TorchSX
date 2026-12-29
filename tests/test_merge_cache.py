"""Tests for MergePredictionCache: parity, call counts, RAM vs disk spill, tether and anchor modes."""
from __future__ import annotations

import torch

from tests.test_cli_pipeline import _stack, _synthetic


def _count_predict(tr):
    orig = tr.scale.predict
    calls = {"n": 0}

    def wrapped(*a, **kw):
        calls["n"] += 1
        return orig(*a, **kw)

    tr.scale.predict = wrapped
    return calls, orig


def test_merge_cache_matches_uncached_and_runs_encoder_once(tmp_path):
    prep, params, *_ = _synthetic(n_hkl=32, n_xtal=40, per=25)
    scale, obj, tr = _stack(prep, params, tmp_path)
    # Force multiple batches so multi-batch caching and replay are exercised
    tr.cfg.max_obs_per_batch = 350
    tr.cfg.locate_windows = (8.0, 1.0, 0.125)
    scale.eval()

    # Uncached reference
    tr.cfg.cache_merge_predictions = False
    c_uncached, orig = _count_predict(tr)
    ref = tr.merge(estimator="posterior", tether_readout=True)
    tr.scale.predict = orig

    # Cached (RAM)
    tr.cfg.cache_merge_predictions = True
    c_cached, orig = _count_predict(tr)
    got = tr.merge(estimator="posterior", tether_readout=True)
    tr.scale.predict = orig

    # 4 passes (3 locate + 1 final) -> 4x fewer encoder calls
    assert c_uncached["n"] == 4 * c_cached["n"]
    assert c_cached["n"] >= 2
    for key in ("F", "F_sd", "I0", "I0_sd", "edge_mass", "n_meas", "seen"):
        torch.testing.assert_close(got[key], ref[key], rtol=1e-5, atol=1e-5, equal_nan=True)
    assert got["tether"]["n_obs"] == ref["tether"]["n_obs"]
    for k, v in ref["tether"]["gauge"].items():
        if isinstance(v, (int, float)):
            assert abs(got["tether"]["gauge"][k] - v) < 1e-5, k


def test_shared_cached_merge_reuses_predictions_across_halves(tmp_path):
    prep, params, *_ = _synthetic(n_hkl=32, n_xtal=40, per=25)
    scale, obj, tr = _stack(prep, params, tmp_path)
    tr.cfg.max_obs_per_batch = 400
    tr.cfg.locate_windows = (8.0, 1.0, 0.125)
    scale.eval()

    all_c = torch.arange(tr.index.n_crystals)
    h1, h2 = all_c[::2], all_c[1::2]

    tr.cfg.cache_merge_predictions = False
    ref_full = tr.merge(crystals=all_c, estimator="posterior")
    ref_h1 = tr.merge(crystals=h1, estimator="posterior")
    ref_h2 = tr.merge(crystals=h2, estimator="posterior")

    tr.cfg.cache_merge_predictions = True
    calls, orig = _count_predict(tr)
    with tr.cached_merge():
        got_full = tr.merge(crystals=all_c, estimator="posterior")
        calls_after_full = calls["n"]
        got_h1 = tr.merge(crystals=h1, estimator="posterior")
        got_h2 = tr.merge(crystals=h2, estimator="posterior")
    tr.scale.predict = orig

    # Half 1 and Half 2 must invoke the encoder ZERO times
    assert calls_after_full > 0
    assert calls["n"] == calls_after_full
    assert tr._merge_cache is None

    for got, ref in ((got_full, ref_full), (got_h1, ref_h1), (got_h2, ref_h2)):
        for key in ("F", "F_sd", "I0", "I0_sd", "n_meas", "seen"):
            torch.testing.assert_close(got[key], ref[key], rtol=1e-4, atol=1e-4, equal_nan=True)


def test_merge_cache_disk_spill_matches_ram_exactly(tmp_path, monkeypatch):
    prep, params, *_ = _synthetic(n_hkl=30, n_xtal=36, per=24)
    scale, obj, tr = _stack(prep, params, tmp_path)
    tr.cfg.max_obs_per_batch = 300
    tr.cfg.locate_windows = (8.0, 1.0, 0.125)
    scale.eval()

    all_c = torch.arange(tr.index.n_crystals)
    h1, h2 = all_c[::2], all_c[1::2]

    monkeypatch.setenv("TORCHSX_MERGE_CACHE_RAM_MB", "1024")
    with tr.cached_merge():
        ram_full = tr.merge(crystals=all_c, estimator="posterior")
        assert tr._merge_cache.backend == "ram"
        ram_h1 = tr.merge(crystals=h1, estimator="posterior")
        ram_h2 = tr.merge(crystals=h2, estimator="posterior")

    monkeypatch.setenv("TORCHSX_MERGE_CACHE_RAM_MB", "0")
    with tr.cached_merge():
        disk_full = tr.merge(crystals=all_c, estimator="posterior")
        assert tr._merge_cache.backend == "disk"
        disk_h1 = tr.merge(crystals=h1, estimator="posterior")
        disk_h2 = tr.merge(crystals=h2, estimator="posterior")

    for a, b in ((ram_full, disk_full), (ram_h1, disk_h1), (ram_h2, disk_h2)):
        for key in ("F", "F_sd", "I0", "I0_sd", "n_meas", "seen"):
            assert torch.equal(a[key], b[key]), key


def test_merge_cache_with_basis_anchor(tmp_path):
    prep, params, *_ = _synthetic(n_hkl=32, n_xtal=40, per=25)
    scale, obj, tr = _stack(prep, params, tmp_path)
    scale.anchor_stat = "basis"
    scale.set_gauge_basis(tr._tether_phi)
    tr.cfg.max_obs_per_batch = 400
    scale.eval()

    tr.cfg.cache_merge_predictions = False
    ref = tr.merge(estimator="posterior")
    tr.cfg.cache_merge_predictions = True
    got = tr.merge(estimator="posterior")

    for key in ("F", "F_sd", "I0", "I0_sd"):
        torch.testing.assert_close(got[key], ref[key], rtol=1e-5, atol=1e-5, equal_nan=True)
