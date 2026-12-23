"""Tests for DIALS still-shot (.expt/.refl) ingest and per-observation bg_var_coef."""
from __future__ import annotations

import json
import math
from pathlib import Path

import msgpack
import numpy as np
import pytest
import torch

from torchsx.io._dials import (
    DEFAULT_EXCLUDE,
    FLAGS,
    HC_EV_A,
    beam_to_plus_z,
    load_dials,
    pair_dials_path,
    read_experiments,
    read_measurement,
    read_table,
)
from torchsx.io.sources import SourceInput, inspect_source, source_input
from torchsx.measurement import per_reflection_counts, resolve_measurement, validate_measurement
from torchsx.merging.config import MergeConfig
from torchsx.merging.hkl.background_gain import fit_background_gain_table
from torchsx.merging.hkl.noise import PoissonNoiseModel
from torchsx.merging.likelihood.poisson import Poisson
from torchsx.merging.observations import ObsInfo, _ewald_offset, prepare_observations
from torchsx.merging.prepare_store import StoreBuilder
from torchsx.merging.quadrature.split_log_grid import SplitLogGrid
from torchsx.merging.scatter.gengauss import GenGaussLogScatter
from torchsx.stream import SFXStream


def _write_refl(path: Path, columns: dict[str, tuple[str, np.ndarray]], identifiers=None) -> None:
    nrows = len(next(iter(columns.values()))[1])
    data = {}
    for name, (dtype_name, arr) in columns.items():
        data[name] = [dtype_name, [nrows, np.ascontiguousarray(arr).tobytes()]]
    payload = [
        "dials::af::reflection_table",
        1,
        {"identifiers": identifiers or {}, "nrows": nrows, "data": data},
    ]
    path.write_bytes(msgpack.packb(payload, use_bin_type=True))


def _make_stills_pair(
    tmp_path: Path,
    stem: str = "chunk000",
    *,
    mode: str = "stills_process",
    n_expt: int = 3,
    wavelengths=(1.270, 1.272, 1.274),
    hall: str = " P 61 2 (x,y,z+5/12)",
    panel_type: str = "",
) -> tuple[Path, Path]:
    expt_p = tmp_path / f"{stem}.expt"
    refl_p = tmp_path / f"{stem}.refl"

    # Orthorhombic/hexagonal cell (~93, 93, 130 A) rotated slightly per crystal
    expts, beams, crystals, detectors, imagesets, scans = [], [], [], [], [], []
    base_a = np.array([93.0, 0.0, 0.0])
    base_b = np.array([-46.5, 93.0 * math.sqrt(3) / 2.0, 0.0])
    base_c = np.array([0.0, 0.0, 130.0])

    if mode == "xia2_ssx":
        imagesets.append({
            "__id__": "ImageSequence",
            "template": "/tmp/lyso_25keV.nxs",
            "single_file_indices": list(range(10, 10 + n_expt)),
        })
        detectors.append({"panels": [{"name": "Panel", "type": panel_type or "SENSOR_PAD", "gain": 1.0}]})
    else:
        detectors.append({"panels": [
            {"name": "P0", "type": panel_type, "gain": 1.0},
            {"name": "P1", "type": panel_type, "gain": 1.0},
        ]})

    for i in range(n_expt):
        th = 0.2 * i
        Rz = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]])
        beams.append({"__id__": "monochromatic", "direction": [0.0, 0.0, 1.0],
                      "wavelength": float(wavelengths[i % len(wavelengths)])})
        crystals.append({
            "real_space_a": (Rz @ base_a).tolist(),
            "real_space_b": (Rz @ base_b).tolist(),
            "real_space_c": (Rz @ base_c).tolist(),
            "space_group_hall_symbol": hall,
            "ML_half_mosaicity_deg": 0.01 + 0.005 * i,
            "ML_domain_size_ang": 5000.0,
        })
        if mode == "xia2_ssx":
            scans.append({
                "image_range": [10 + i, 10 + i],
                "properties": {"oscillation": [0.0], "oscillation_width": [0.0]},
            })
            # Also test unshared detectors when i > 0
            if i > 0:
                detectors.append({"panels": [{"name": "Panel", "type": panel_type or "SENSOR_PAD", "gain": 1.0}]})
            expts.append({
                "identifier": f"uuid-{i}",
                "beam": i, "detector": i, "crystal": i, "imageset": 0, "scan": i,
            })
        else:
            # Make crystals 0 and 1 share image 0 (multi-lattice)
            img_idx = 0 if i < 2 else i - 1
            if i == 0 or i >= 2:
                imagesets.append({"__id__": "ImageSet", "images": [f"/tmp/img_{img_idx}.cbf"]})
            expts.append({
                "identifier": "",
                "beam": 0 if i < 2 else i,
                "detector": 0, "crystal": i, "imageset": img_idx,
            })

    doc = {
        "__id__": "ExperimentList",
        "experiment": expts, "beam": beams, "detector": detectors,
        "crystal": crystals, "imageset": imagesets, "scan": scans,
    }
    expt_p.write_text(json.dumps(doc))

    # Build reflections: 6 per crystal + 1 bad background row on crystal 0
    rows_id, rows_flags, rows_hkl, rows_panel = [], [], [], []
    rows_I, rows_var, rows_bg_sum, rows_bg_mean, rows_bg_var = [], [], [], [], []
    rows_nfg, rows_nbg, rows_nbg_all, rows_mse, rows_xy = [], [], [], [], []
    hkls = [(1, 0, 2), (2, 1, 3), (3, 1, 4), (4, 2, 5), (2, 2, 6), (5, 1, 2)]
    for i in range(n_expt):
        for j, h in enumerate(hkls):
            rows_id.append(i)
            rows_flags.append(FLAGS["integrated_sum"])
            rows_hkl.append(h)
            rows_panel.append(0 if mode == "xia2_ssx" else (j % 2))
            nfg = 30 + 10 * j
            nbg = 120 + 20 * j
            bg_mean = 2.0 + 0.5 * j
            bg_sum = bg_mean * nfg
            c_val = nfg / nbg
            I_val = 50.0 + 20.0 * j - 10.0 * (j == 0)
            rows_I.append(I_val)
            rows_bg_sum.append(bg_sum)
            rows_bg_mean.append(bg_mean)
            rows_bg_var.append(bg_sum * (1.0 + c_val))
            rows_var.append(max(I_val, 0.0) + bg_sum * (1.0 + c_val))
            rows_nfg.append(nfg)
            rows_nbg.append(nbg)
            rows_nbg_all.append(nbg + 8)
            rows_mse.append(bg_mean * 4.0)
            rows_xy.append((10.0 + j, 20.0 + i, 0.0))

    # Add one failed_during_background_modelling row that must be excluded by default
    rows_id.append(0)
    rows_flags.append(FLAGS["integrated_sum"] | FLAGS["failed_during_background_modelling"])
    rows_hkl.append((1, 1, 1))
    rows_panel.append(0)
    rows_I.append(-999.0)
    rows_bg_sum.append(-50.0)
    rows_bg_mean.append(-1.0)
    rows_bg_var.append(0.0)
    rows_var.append(1.0)
    rows_nfg.append(50)
    rows_nbg.append(0)
    rows_nbg_all.append(100)
    rows_mse.append(0.0)
    rows_xy.append((1.0, 1.0, 0.0))

    cols = {
        "id": ("int", np.array(rows_id, dtype="<i4")),
        "flags": ("std::size_t", np.array(rows_flags, dtype="<u8")),
        "miller_index": ("cctbx::miller::index<>", np.array(rows_hkl, dtype="<i4")),
        "panel": ("std::size_t", np.array(rows_panel, dtype="<u8")),
        "intensity.sum.value": ("double", np.array(rows_I, dtype="<f8")),
        "intensity.sum.variance": ("double", np.array(rows_var, dtype="<f8")),
        "background.sum.value": ("double", np.array(rows_bg_sum, dtype="<f8")),
        "background.mean": ("double", np.array(rows_bg_mean, dtype="<f8")),
        "xyzcal.px": ("vec3<double>", np.array(rows_xy, dtype="<f8")),
    }
    if mode == "xia2_ssx":
        cols["background.sum.variance"] = ("double", np.array(rows_bg_var, dtype="<f8"))
        idents = {i: f"uuid-{i}" for i in range(n_expt)}
    else:
        cols["num_pixels.foreground"] = ("int", np.array(rows_nfg, dtype="<i4"))
        cols["num_pixels.background_used"] = ("int", np.array(rows_nbg, dtype="<i4"))
        cols["num_pixels.background"] = ("int", np.array(rows_nbg_all, dtype="<i4"))
        cols["background.mse"] = ("double", np.array(rows_mse, dtype="<f8"))
        idents = {}
    _write_refl(refl_p, cols, identifiers=idents)
    return expt_p, refl_p


def test_load_dials_stills_process_and_ewald_offset(tmp_path):
    expt_p, refl_p = _make_stills_pair(tmp_path, mode="stills_process")
    assert pair_dials_path(expt_p) == (expt_p, refl_p)
    assert pair_dials_path(refl_p) == (expt_p, refl_p)
    assert source_input(expt_p).kind == "dials"

    with pytest.warns(UserWarning, match="failed_during_background_modelling"):
        stream = SFXStream.read(expt_p)
    core = stream._core
    assert core.n_crystals == 3
    assert core.n_images == 2  # crystals 0 and 1 share image 0
    assert core.n_observations == 18  # failed bg row excluded
    assert core.spacegroup == "P 61 2 2"
    assert torch.isnan(core.resolution).all()

    # Check exact Ewald offset matches DIALS frame |s0 + A*h| - 1/lambda
    expts = read_experiments(expt_p)
    off = _ewald_offset(core, per_image_k0=True)
    obs_hkl = core.levels["obs"]["observed_hkl"].double().numpy()
    cid = core.crystal_id.long().numpy()
    # Map sorted crystal back to expt_index
    expt_idx = core.metadata["crystal"]["expt_index"]
    dials_off = []
    for k in range(len(obs_hkl)):
        ei = expt_idx[cid[k]]
        A = np.linalg.inv(expts.real_space[ei]).T  # rows = a*, b*, c*
        q = obs_hkl[k] @ A
        k0 = 1.0 / expts.wavelength[ei]
        s0 = expts.s0_unit[ei] * k0
        dials_off.append(np.linalg.norm(q + s0) - k0)
    np.testing.assert_allclose(off.numpy(), dials_off, atol=1e-5)

    # Check background * n_pixels == background.sum.value and bg_var_coef == n_fg / n_bg
    obs = core.levels["obs"]
    assert torch.allclose(obs["bg_var_coef"], obs["n_pixels"] / obs["n_bg_px"].float(), atol=1e-5)

    # Check .sfx round-trip preserves measurement spec & bg_var_coef
    sfx_p = tmp_path / "out.sfx"
    stream.save(sfx_p)
    reloaded = SFXStream.load(sfx_p)
    assert reloaded.measurement == inspect_source(expt_p)
    assert torch.allclose(reloaded._core.levels["obs"]["bg_var_coef"], obs["bg_var_coef"])


def test_load_dials_xia2_ssx_without_num_pixels(tmp_path):
    expt_p, refl_p = _make_stills_pair(
        tmp_path, stem="integrated", mode="xia2_ssx", hall=" P 4nw 2abw", panel_type="SENSOR_PAD"
    )
    spec = inspect_source(expt_p)
    assert spec.producer == "dials"
    assert per_reflection_counts(spec)
    assert spec.intensity_unit == "photon"
    assert spec.unresolved == ()
    validate_measurement(spec, explicit_rings=False)
    with pytest.raises(ValueError, match="--int-radius does not apply"):
        validate_measurement(spec, explicit_rings=True)

    with pytest.warns(UserWarning, match="failed_during_background_modelling"):
        stream = SFXStream.from_dials(expt_p, refl_p)
    core = stream._core
    assert core.n_crystals == 3
    assert core.n_images == 3
    assert core.spacegroup == "P 43 21 2"
    obs = core.levels["obs"]
    # Verify inferred n_pixels and bg_var_coef match the synthetic ground truth
    assert sorted(obs["n_pixels"].unique().tolist()) == [30.0, 40.0, 50.0, 60.0, 70.0, 80.0]
    expected_c = sorted([30 / 120, 40 / 140, 50 / 160, 60 / 180, 70 / 200, 80 / 220])
    got_c = sorted(obs["bg_var_coef"].unique().tolist())
    np.testing.assert_allclose(got_c, expected_c, rtol=1e-5)


def test_rotation_scan_refused(tmp_path):
    expt_p, _ = _make_stills_pair(tmp_path, mode="xia2_ssx")
    doc = json.loads(expt_p.read_text())
    doc["scan"][0]["image_range"] = [10, 20]
    expt_p.write_text(json.dumps(doc))
    with pytest.raises(NotImplementedError, match="rotation scan"):
        read_experiments(expt_p)


def test_poisson_per_obs_bg_var_matches_scalar():
    torch.manual_seed(0)
    M = 64
    c_val = 0.25
    n_ph = torch.randint(0, 120, (M,)).float()
    bg = torch.rand(M) * 25.0 + 0.5
    log_mean = torch.randn(M) * 0.8 + 2.0
    coef = torch.full((M,), c_val)

    lik_scalar = Poisson(bg_var_factor=c_val, bg_mean_offset=c_val)
    lik_per_obs = Poisson(bg_var_factor=c_val, bg_var_per_obs=True, bg_mean_per_obs=True)

    S = torch.linspace(0.1, 20.0, 16)[None, :].expand(M, -1)
    lp_s = lik_scalar.log_prob_given_signal(n_ph, S, bg)
    lp_p = lik_per_obs.log_prob_given_signal(n_ph, S, bg, coef)
    torch.testing.assert_close(lp_p, lp_s, atol=1e-5, rtol=1e-5)

    class _ConstScatter(GenGaussLogScatter):
        def log_alpha_beta_obs(self, params, meta):
            n = meta.hkl_idx.numel()
            return torch.full((n,), -0.5), torch.full((n,), 0.7)

    quad = SplitLogGrid(n_points=64)
    scatter = _ConstScatter()
    meta = ObsInfo(
        crystal_id=torch.zeros(M, dtype=torch.long),
        s_sq=torch.full((M,), 0.05),
        hkl_idx=torch.arange(M, dtype=torch.long),
        n_crystals=1,
        bg_var_coef=coef,
    )
    m_s = quad.marginalize_signal(scatter, lik_scalar, log_mean, n_ph, bg, None, meta)
    quad.clear_cache()
    m_p = quad.marginalize_signal(scatter, lik_per_obs, log_mean, n_ph, bg, None, meta)
    torch.testing.assert_close(m_p, m_s, atol=1e-5, rtol=1e-5)


def test_prepare_observations_and_store_builder_dials_parity(tmp_path):
    expt_p, _ = _make_stills_pair(tmp_path, mode="xia2_ssx", hall=" P 4nw 2abw")
    with pytest.warns(UserWarning):
        stream = SFXStream.read(expt_p)
    cfg = MergeConfig(min_obs=0, gain=1.0, disk_size="recorded", per_image_k0=True)
    prep = prepare_observations(stream, cfg)
    assert prep.obs_info.bg_var_coef is not None
    assert prep.obs_info.n_pix is not None

    builder = StoreBuilder(tmp_path / "stage", spacegroup=None, merge_friedel=True,
                           disk_size="recorded", verbose=False)
    with pytest.warns(UserWarning):
        builder.add("", expt_p)
    builder.filter_resolution(1.0, 999.0)
    builder.set_layout()
    store = builder.finish(
        tmp_path / "store",
        config=cfg,
        noise=PoissonNoiseModel(gain=1.0),
        resolved_measurement=resolve_measurement(inspect_source(expt_p), gain=1.0),
    )
    assert store.obs_info.has_bg_var_coef
    mat = store.materialize()
    assert mat.obs_info.bg_var_coef is not None
    # Compare sorted by (crystal_id, hkl_idx)
    o1 = (prep.obs_info.crystal_id * 1000 + prep.hkl_id).argsort()
    o2 = (mat.obs_info.crystal_id * 1000 + mat.hkl_id).argsort()
    torch.testing.assert_close(mat.I_obs[o2], prep.I_obs[o1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(mat.bg[o2], prep.bg[o1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(mat.obs_info.bg_var_coef[o2], prep.obs_info.bg_var_coef[o1], atol=1e-5, rtol=1e-5)
    store.close()


def test_merge_prediction_cache_preserves_bg_var_coef():
    import torch
    from torchsx.merging.observations import ObsInfo
    from torchsx.nn._merge_cache import MergePredictionCache
    from torchsx.nn.heads import ScalePrediction

    for ram_mb in (1024, 0):  # test both RAM and disk spill backends
        cache = MergePredictionCache(
            n_crystals_total=2,
            n_obs_capacity=5,
            n_components=1,
            fixed_gaussian=True,
            has_panel=True,
            has_bg_var_coef=True,
            ram_budget_bytes=ram_mb * (1 << 20),
        )
        try:
            bvc = torch.tensor([1.15, 2.30, 0.85, 3.10, 1.40], dtype=torch.float32)
            meta = ObsInfo(
                crystal_id=torch.tensor([0, 0, 0, 1, 1]),
                s_sq=torch.zeros(5),
                hkl_idx=torch.tensor([10, 11, 12, 10, 13]),
                n_crystals=2,
                panel_id=torch.tensor([0, 1, 2, 1, 0]),
                bg_var_coef=bvc,
            )
            pred = ScalePrediction(
                log_K=torch.zeros(5),
                log_w=torch.empty(0),
                log_e_s=torch.zeros(5),
                mix=torch.zeros(5, 5),
            )
            cache.append_batch(
                torch.tensor([0, 1]),
                torch.tensor([3, 2]),
                pred,
                torch.ones(5),
                torch.ones(5) * 5.0,
                meta,
            )
            batches = list(cache.iter_batches(torch.tensor([1, 0]), max_obs=10, device=torch.device("cpu")))
            assert len(batches) == 1
            meta_out, _, _, _ = batches[0]
            assert meta_out.bg_var_coef is not None
            expected = torch.tensor([3.10, 1.40, 1.15, 2.30, 0.85], dtype=torch.float32)
            assert torch.allclose(meta_out.bg_var_coef, expected)
            assert torch.equal(meta_out.panel_id, torch.tensor([1, 0, 0, 1, 2]))
        finally:
            cache.close()
