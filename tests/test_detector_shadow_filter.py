"""Tests for detector-space shadow and dead-patch precleaning."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from torchsx import SFXStream
from torchsx._core import SFXStreamCore
from torchsx.cli import _pipeline as P
from torchsx.io import _native
from torchsx.io._metadata import StreamMetadata
from torchsx.merging import prepare_store as PS
from torchsx.merging.config import MergeConfig
from torchsx.merging.hkl.detector_mask import (
    DetectorShadowAccumulator,
    detect_detector_shadows,
    shell_edges_from_hkl,
)
from torchsx.merging.hkl.filter import filter_resolution
from torchsx.merging.hkl.noise import PoissonNoiseModel
from torchsx.merging.observations import OBSERVATION_FILTER_VERSION, prepare_observations
from tests import python_parser


def _make_detector_obs(
    *,
    n_obs: int = 80_000,
    n_panels: int = 4,
    panel_size: int = 128,
    seed: int = 0,
    weak_shell: bool = False,
    anisotropic: bool = False,
    shadow_box: tuple[int, int, int, int, int] | None = None,
    shadow_d_range: tuple[float, float] | None = None,
    shadow_bias: float = -2.0,
):
    """Synthetic detector observations in (panel, fs, ss, d, I)."""
    rng = np.random.default_rng(seed)
    pid = rng.integers(0, n_panels, size=n_obs, dtype=np.int64)
    fs = rng.uniform(0.0, float(panel_size), size=n_obs)
    ss = rng.uniform(0.0, float(panel_size), size=n_obs)

    # Radial d-spacing from panel corner (0, 0) so each tile spans a narrow d range
    # and all panels cover the same resolution shells.
    r = np.hypot(fs, ss)
    d = 12.0 / (1.0 + r / 20.0)  # ~12 A near (0,0) down to ~1.3 A at corner

    if weak_shell:
        # Pure noise everywhere: P(I <= 0) ~ 0.50 in every shell.
        I = rng.normal(0.0, 10.0, size=n_obs)
    else:
        # Strong signal at low res (P(I <= 0) ~ 0.16), weakening at high res (~0.45).
        snr = np.where(d > 4.0, 1.4, np.where(d > 2.2, 0.7, 0.12))
        if anisotropic:
            # Smooth 2.5x polarization/anisotropy gradient across panels/azimuth.
            az = np.arctan2(ss + 1e-3, fs + 1e-3)
            factor = 0.6 + 0.8 * np.sin(az) ** 2  # varies smoothly 0.6..1.4
            factor = np.where(pid == 0, factor * 0.75, factor)
            snr = snr * factor
        I = rng.normal(snr * 20.0, 20.0, size=n_obs)

    in_shadow = np.zeros(n_obs, dtype=bool)
    if shadow_box is not None:
        sp, f0, f1, s0, s1 = shadow_box
        in_shadow = (pid == sp) & (fs >= f0) & (fs < f1) & (ss >= s0) & (ss < s1)
        if shadow_d_range is not None:
            in_shadow &= (d >= shadow_d_range[0]) & (d <= shadow_d_range[1])
        I[in_shadow] = rng.normal(shadow_bias, 15.0, size=int(in_shadow.sum()))

    return I, d, pid, fs, ss, in_shadow


# ── Clean / no-op scenarios ────────────────────────────────────────────


def test_clean_detector_flags_nothing():
    I, d, pid, fs, ss, _ = _make_detector_obs(n_obs=120_000, seed=1)
    mask = detect_detector_shadows(I, d, pid, fs, ss)
    assert mask.is_empty
    assert mask.n_obs_flagged == 0
    assert mask.n_tiles_evaluated > 100
    assert bool(mask.keep(pid, fs, ss).all())


def test_weak_noise_only_detector_flags_nothing():
    I, d, pid, fs, ss, _ = _make_detector_obs(n_obs=120_000, seed=2, weak_shell=True)
    mask = detect_detector_shadows(I, d, pid, fs, ss)
    assert mask.is_empty
    assert mask.n_obs_flagged == 0


def test_anisotropic_or_polarized_clean_detector_flags_nothing():
    I, d, pid, fs, ss, _ = _make_detector_obs(n_obs=150_000, seed=3, anisotropic=True)
    mask = detect_detector_shadows(I, d, pid, fs, ss)
    assert mask.is_empty
    assert mask.n_obs_flagged == 0


def test_small_sparse_dataset_flags_nothing():
    I, d, pid, fs, ss, _ = _make_detector_obs(n_obs=3_000, seed=4)
    mask = detect_detector_shadows(I, d, pid, fs, ss)
    assert mask.is_empty


def test_missing_or_constant_coordinates_flags_nothing():
    I, d, pid, fs, ss, _ = _make_detector_obs(n_obs=20_000, seed=5)
    assert detect_detector_shadows(I, d, pid, None, None).is_empty
    assert detect_detector_shadows(I, d, pid, np.zeros_like(fs), np.zeros_like(ss)).is_empty
    nan_fs = np.full_like(fs, np.nan)
    assert detect_detector_shadows(I, d, pid, nan_fs, ss).is_empty


def test_single_panel_clean_vs_shadowed():
    I, d, _, fs, ss, _ = _make_detector_obs(n_obs=80_000, n_panels=1, seed=6)
    assert detect_detector_shadows(I, d, None, fs, ss).is_empty

    I2, d2, _, fs2, ss2, in_sh = _make_detector_obs(
        n_obs=100_000, n_panels=1, seed=7, shadow_box=(0, 8, 24, 8, 24),
    )
    mask = detect_detector_shadows(I2, d2, None, fs2, ss2)
    assert not mask.is_empty
    keep = mask.keep(None, fs2, ss2).numpy()
    # Every shadowed observation inside the 16x16 aligned box is removed; clean ones stay.
    assert (~keep[in_sh]).mean() > 0.99
    assert keep[~in_sh].mean() == 1.0


# ── Real defect detection & streaming invariance ───────────────────────


def test_beamstop_shadow_box_detected_cleanly():
    I, d, pid, fs, ss, in_sh = _make_detector_obs(
        n_obs=160_000, n_panels=4, seed=10, shadow_box=(2, 8, 24, 16, 40),
    )
    mask = detect_detector_shadows(I, d, pid, fs, ss)
    assert not mask.is_empty
    assert mask.panels_flagged == (2,)
    keep = mask.keep(pid, fs, ss).numpy()
    assert (~keep[in_sh]).mean() == 1.0
    assert keep[~in_sh].mean() == 1.0
    assert "detector shadow filter:" in mask.summary()


def test_narrow_8px_dead_stripe_at_medium_res_detected():
    # An 8-pixel-wide dead line at medium resolution (r ~ 40..80 -> d ~ 2.4..4 A).
    I, d, pid, fs, ss, in_sh = _make_detector_obs(
        n_obs=250_000, n_panels=4, seed=11, shadow_box=(1, 40, 48, 24, 56),
    )
    mask = detect_detector_shadows(I, d, pid, fs, ss)
    assert not mask.is_empty
    assert mask.panels_flagged == (1,)
    keep = mask.keep(pid, fs, ss).numpy()
    assert (~keep[in_sh]).mean() == 1.0
    assert keep[~in_sh].mean() == 1.0


def test_streaming_accumulator_matches_one_shot_across_block_sizes():
    I, d, pid, fs, ss, _ = _make_detector_obs(
        n_obs=120_000, n_panels=4, seed=12, shadow_box=(3, 8, 24, 8, 32),
    )
    edges = shell_edges_from_hkl(d, np.ones_like(d), n_shells=30)
    ref = detect_detector_shadows(I, d, pid, fs, ss, shell_edges=edges)
    assert not ref.is_empty

    for chunk in (1_000, 17_333, 60_000):
        acc = DetectorShadowAccumulator(edges)
        for s in range(0, len(I), chunk):
            acc.add(I[s:s + chunk], d[s:s + chunk], pid[s:s + chunk],
                    fs[s:s + chunk], ss[s:s + chunk])
        got = acc.finalize()
        assert got.bad_tiles == ref.bad_tiles
        assert got.n_obs_flagged == ref.n_obs_flagged
        assert got.n_obs_total == ref.n_obs_total


# ── End-to-end prepare_observations & StoreBuilder parity ──────────────


def _stream_with_shadow(geometry, *, include_shadow: bool, seed: int = 0):
    """Build a synthetic SFXStreamCore with enough observations per 8x8 tile
    to exercise the shadow filter in both prepare_observations and StoreBuilder."""
    rng = np.random.default_rng(seed)
    n_crystals = 120
    obs_per_crys = 240
    n_obs = n_crystals * obs_per_crys

    # 30 HKLs at low resolution (strong signal, d ~ 5..10 A) so p_shell ~ 0.16
    hkls_pool = np.array(
        [[h, k, l] for h in range(-2, 3) for k in range(0, 3) for l in range(0, 3)
         if (h, k, l) != (0, 0, 0)],
        dtype=np.int16,
    )
    hkl = hkls_pool[rng.integers(0, len(hkls_pool), size=n_obs)]
    pid = rng.integers(0, 2, size=n_obs, dtype=np.int16)
    # Place spots in a 64x64 pixel region on each of the 2 panels of sample_geometry
    # (64 tiles/panel -> ~225 obs/tile).
    # Round to 1 decimal place so CrystFEL .stream text serialization preserves
    # exact tile boundaries.
    fs = np.round(rng.uniform(0.0, 64.0, size=n_obs), 1).astype(np.float32)
    ss = np.round(np.where(pid == 0, rng.uniform(0.0, 64.0, size=n_obs),
                           rng.uniform(520.0, 584.0, size=n_obs)), 1).astype(np.float32)

    I = rng.normal(35.0, 20.0, size=n_obs).astype(np.float32)
    in_shadow = (pid == 1) & (fs >= 8.0) & (fs < 24.0) & (ss >= 528.0) & (ss < 544.0)
    if include_shadow:
        I[in_shadow] = rng.normal(-3.0, 15.0, size=int(in_shadow.sum())).astype(np.float32)

    sigma = rng.uniform(8.0, 12.0, size=n_obs).astype(np.float32)
    background = np.full(n_obs, 5.0, dtype=np.float32)
    peak = np.maximum(I + 50.0, 1.0).astype(np.float32)
    crystal_id = np.repeat(np.arange(n_crystals, dtype=np.int32), obs_per_crys)

    cell = np.tile(np.array([40.0, 45.0, 50.0, 90.0, 90.0, 90.0], dtype=np.float32), (n_crystals, 1))
    astar = np.tile(np.array([1.0 / 40.0, 0.0, 0.0], dtype=np.float32), (n_crystals, 1))
    bstar = np.tile(np.array([0.0, 1.0 / 45.0, 0.0], dtype=np.float32), (n_crystals, 1))
    cstar = np.tile(np.array([0.0, 0.0, 1.0 / 50.0], dtype=np.float32), (n_crystals, 1))

    meta = StreamMetadata(image={
        "filename": [f"/raw/run0.h5" for _ in range(n_crystals)],
        "event": [f"//{i}" for i in range(n_crystals)],
    })
    core = SFXStreamCore(
        hkl=torch.from_numpy(hkl),
        I=torch.from_numpy(I),
        sigma=torch.from_numpy(sigma),
        background=torch.from_numpy(background),
        peak=torch.from_numpy(peak),
        fs=torch.from_numpy(fs),
        ss=torch.from_numpy(ss),
        panel_id=torch.from_numpy(pid),
        crystal_id=torch.from_numpy(crystal_id),
        astar=torch.from_numpy(astar),
        bstar=torch.from_numpy(bstar),
        cstar=torch.from_numpy(cstar),
        cell=torch.from_numpy(cell),
        profile_rad=torch.full((n_crystals,), 0.004),
        resolution=torch.full((n_crystals,), 2.0),
        n_refl=torch.full((n_crystals,), obs_per_crys, dtype=torch.int32),
        image_id=torch.arange(n_crystals, dtype=torch.int32),
        crystal_in_image=torch.zeros(n_crystals, dtype=torch.int32),
        beam_energy=torch.full((n_crystals,), 12000.0),
        det_shift_x=torch.zeros(n_crystals),
        det_shift_y=torch.zeros(n_crystals),
        n_peaks=torch.full((n_crystals,), 30, dtype=torch.int32),
        geometry=geometry,
        metadata=meta,
        spacegroup="P 1",
        source_path="shadow_synth.stream",
    )
    return core, in_shadow


def _write_stream(core, path):
    from torchsx.io._writeback import _write_stream_reconstruct_python
    _write_stream_reconstruct_python(core.replace(friedel_merged=False), path)
    text = path.read_text().replace(
        "Generated by torchsx",
        "Generated by CrystFEL 0.13.0\nindexamajig --integration=rings-cen --int-radius=3,4,7",
    )
    path.write_text(text.replace("adu_per_eV = 1.0", "adu_per_photon = 1.0"))
    return path


def test_prepare_observations_clean_stream_bit_identical(sample_geometry):
    core, _ = _stream_with_shadow(sample_geometry, include_shadow=False, seed=20)
    stream = SFXStream(core)
    noise_on = PoissonNoiseModel(r_peak=3, r_gap=4, r_bg=7, gain=1.0)
    noise_off = PoissonNoiseModel(r_peak=3, r_gap=4, r_bg=7, gain=1.0)
    p_on = prepare_observations(stream, MergeConfig(gain=1.0, detector_shadow_filter=True), poisson_noise=noise_on)
    p_off = prepare_observations(stream, MergeConfig(gain=1.0, detector_shadow_filter=False), poisson_noise=noise_off)
    assert p_on.n_obs_total == p_off.n_obs_total
    assert torch.equal(p_on.I_obs, p_off.I_obs)
    assert torch.equal(p_on.hkl_id, p_off.hkl_id)


def test_prepare_and_store_builder_match_with_shadow(sample_geometry, tmp_path, monkeypatch):
    monkeypatch.setattr(_native, "load", lambda: python_parser)
    core, in_shadow = _stream_with_shadow(sample_geometry, include_shadow=True, seed=21)
    path = _write_stream(core, tmp_path / "shadow.stream")

    # In-memory reference
    s = SFXStream.read(path, spacegroup="P 2 2 2", merge_friedel=True)
    s = SFXStream(filter_resolution(s._core, d_min=2.0, d_max=999.0))
    ref_on = prepare_observations(
        s, MergeConfig(gain=2.0, detector_shadow_filter=True),
        poisson_noise=PoissonNoiseModel(r_peak=3, r_gap=4, r_bg=7, gain=1.0),
    )
    ref_off = prepare_observations(
        s, MergeConfig(gain=2.0, detector_shadow_filter=False),
        poisson_noise=PoissonNoiseModel(r_peak=3, r_gap=4, r_bg=7, gain=1.0),
    )
    # Shadowed box observations removed when enabled, preserved when disabled.
    assert ref_on.n_obs_total == ref_off.n_obs_total - int(in_shadow.sum())

    # Out-of-core StoreBuilder (with small block_obs to force many blocks)
    out = tmp_path / "store"
    b = PS.StoreBuilder(out.with_name("raw"), spacegroup="P 2 2 2", merge_friedel=True, block_obs=1_777)
    b.add("0", path)
    b.filter_resolution(2.0)
    b.set_layout()
    store = b.finish(
        out, config=MergeConfig(gain=2.0, detector_shadow_filter=True),
        noise=PoissonNoiseModel(r_peak=3, r_gap=4, r_bg=7, gain=1.0),
    )
    mat = store.materialize()
    assert mat.n_obs_total == ref_on.n_obs_total
    assert torch.equal(mat.hkl_valid, ref_on.hkl_valid)
    assert torch.equal(mat.obs_counts, ref_on.obs_counts)

    # Row-by-row equality after canonical sort (include ss, fs to break equal-I ties)
    k_ref = np.lexsort((ref_on.obs_info.ss.numpy(), ref_on.obs_info.fs.numpy(),
                        ref_on.I_obs.numpy(), ref_on.obs_info.hkl_idx.numpy(),
                        ref_on.obs_info.crystal_id.numpy()))
    k_mat = np.lexsort((mat.obs_info.ss.numpy(), mat.obs_info.fs.numpy(),
                        mat.I_obs.numpy(), mat.obs_info.hkl_idx.numpy(),
                        mat.obs_info.crystal_id.numpy()))
    assert torch.equal(ref_on.I_obs[k_ref], mat.I_obs[k_mat])
    assert torch.equal(ref_on.obs_info.fs[k_ref], mat.obs_info.fs[k_mat])
    assert torch.equal(ref_on.obs_info.ss[k_ref], mat.obs_info.ss[k_mat])


def test_cli_no_detector_shadow_filter_flag_and_cache_signature(sample_geometry, tmp_path, monkeypatch):
    import argparse
    import json

    monkeypatch.setattr(_native, "load", lambda: python_parser)
    assert OBSERVATION_FILTER_VERSION == 3
    core, in_shadow = _stream_with_shadow(sample_geometry, include_shadow=True, seed=22)
    path = _write_stream(core, tmp_path / "shadow_cli.stream")
    cache = tmp_path / "prep_cache"

    parser = argparse.ArgumentParser()
    P.add_data_args(parser)
    args_on = parser.parse_args([str(path), "--spacegroup", "P 2 2 2", "--dmin", "2.0",
                                 "--gain", "1.0", "--cache", str(cache)])
    res_on = P.load_prep(args_on, verbose=False)
    assert res_on.prep.n_obs_total == core.n_observations - int(in_shadow.sum())
    meta = json.loads((cache / "meta.json").read_text())
    assert meta["signature"]["detector_shadow_filter"] is True
    assert meta["recipe"]["detector_shadow_filter"] is True

    # Reopening the same cache with --no-detector-shadow-filter must be rejected.
    args_off = parser.parse_args([str(path), "--spacegroup", "P 2 2 2", "--dmin", "2.0",
                                  "--gain", "1.0", "--cache", str(cache),
                                  "--no-detector-shadow-filter"])
    with pytest.raises(SystemExit, match="detector_shadow_filter"):
        P.load_prep(args_off, verbose=False)

    # Fresh cache with --no-detector-shadow-filter keeps every observation.
    args_off.cache_prep = tmp_path / "prep_cache_off"
    res_off = P.load_prep(args_off, verbose=False)
    assert res_off.prep.n_obs_total == core.n_observations
    assert res_off.recipe["detector_shadow_filter"] is False

    # Checkpoint recipe disables the filter on CrystFEL unless overridden with --detector-shadow-filter.
    args_inherit = parser.parse_args([str(path), "--spacegroup", "P 2 2 2", "--dmin", "2.0",
                                      "--gain", "1.0", "--cache", str(tmp_path / "prep_inherit")])
    res_inherit = P.load_prep(args_inherit, recipe_defaults={"detector_shadow_filter": False}, verbose=False)
    assert res_inherit.prep.n_obs_total == core.n_observations
    assert res_inherit.recipe["detector_shadow_filter"] is False

    args_force = parser.parse_args([str(path), "--spacegroup", "P 2 2 2", "--dmin", "2.0",
                                    "--gain", "1.0", "--cache", str(tmp_path / "prep_force"),
                                    "--detector-shadow-filter"])
    res_force = P.load_prep(args_force, recipe_defaults={"detector_shadow_filter": False}, verbose=False)
    assert res_force.prep.n_obs_total == core.n_observations - int(in_shadow.sum())
    assert res_force.recipe["detector_shadow_filter"] is True


def test_detector_shadow_filter_tied_to_data_source(sample_geometry):
    from torchsx.io._metadata import StreamMetadata
    from torchsx.measurement import MEASUREMENT_KEY, MeasurementSpec
    from torchsx.merging.hkl.detector_mask import resolve_detector_shadow_filter

    crystfel_spec = MeasurementSpec(
        producer="crystfel",
        integration_method="rings",
        intensity_unit="adu",
        intensity_definition="background_subtracted_sum",
        background_unit="adu/pixel",
        background_definition="local_mean_per_pixel",
        uncertainty_definition="supplied_sigma_of_intensity",
        radii=(3.0, 4.0, 7.0),
    )
    probixi_spec = MeasurementSpec(
        producer="probixi",
        integration_method="rings",
        intensity_unit="adu",
        intensity_definition="background_subtracted_sum",
        background_unit="adu/pixel",
        background_definition="local_mean_per_pixel",
        uncertainty_definition="supplied_sigma_of_intensity",
        radii=(3.0, 4.0, 7.0),
    )

    assert resolve_detector_shadow_filter("auto", crystfel_spec) is True
    assert resolve_detector_shadow_filter("auto", probixi_spec) is False
    assert resolve_detector_shadow_filter("auto", None) is False
    assert resolve_detector_shadow_filter(True, probixi_spec) is True
    assert resolve_detector_shadow_filter(False, crystfel_spec) is False
    with pytest.raises(ValueError, match="detector_shadow_filter"):
        resolve_detector_shadow_filter("always", crystfel_spec)

    # Under default MergeConfig (detector_shadow_filter="auto"), CrystFEL filters
    # the shadow while probixi and untagged streams leave observations untouched.
    core, in_shadow = _stream_with_shadow(sample_geometry, include_shadow=True, seed=23)
    noise = lambda: PoissonNoiseModel(r_peak=3, r_gap=4, r_bg=7, gain=1.0)

    meta_c = StreamMetadata(core.metadata)
    meta_c[MEASUREMENT_KEY] = {"record": crystfel_spec.to_dict()}
    p_crystfel = prepare_observations(
        SFXStream(core.replace(metadata=meta_c)), MergeConfig(gain=1.0), poisson_noise=noise()
    )
    assert p_crystfel.n_obs_total == core.n_observations - int(in_shadow.sum())

    meta_p = StreamMetadata(core.metadata)
    meta_p[MEASUREMENT_KEY] = {"record": probixi_spec.to_dict()}
    p_probixi = prepare_observations(
        SFXStream(core.replace(metadata=meta_p)), MergeConfig(gain=1.0), poisson_noise=noise()
    )
    assert p_probixi.n_obs_total == core.n_observations

    # Explicit opt-in still works on probixi when requested.
    p_probixi_on = prepare_observations(
        SFXStream(core.replace(metadata=meta_p)),
        MergeConfig(gain=1.0, detector_shadow_filter=True),
        poisson_noise=noise(),
    )
    assert p_probixi_on.n_obs_total == core.n_observations - int(in_shadow.sum())

    # Untagged stream (spec=None) defaults to off.
    p_untagged = prepare_observations(SFXStream(core), MergeConfig(gain=1.0), poisson_noise=noise())
    assert p_untagged.n_obs_total == core.n_observations


def test_cli_non_crystfel_source_defaults_shadow_filter_off(sample_geometry, tmp_path, monkeypatch):
    import argparse
    import json
    from dataclasses import replace

    from torchsx.io import sources as S

    monkeypatch.setattr(_native, "load", lambda: python_parser)
    core, in_shadow = _stream_with_shadow(sample_geometry, include_shadow=True, seed=24)
    path = _write_stream(core, tmp_path / "probixi_like.stream")

    orig_inspect = S.inspect_source
    monkeypatch.setattr(
        S, "inspect_source",
        lambda p: replace(orig_inspect(p), producer="probixi"),
    )

    parser = argparse.ArgumentParser()
    P.add_data_args(parser)

    # Default on a probixi source: shadow filter is off.
    cache_default = tmp_path / "cache_probixi_default"
    args_default = parser.parse_args([str(path), "--spacegroup", "P 2 2 2", "--dmin", "2.0",
                                      "--gain", "1.0", "--cache", str(cache_default)])
    res_default = P.load_prep(args_default, verbose=False)
    assert res_default.prep.n_obs_total == core.n_observations
    meta_default = json.loads((cache_default / "meta.json").read_text())
    assert meta_default["signature"]["detector_shadow_filter"] is False
    assert meta_default["recipe"]["detector_shadow_filter"] is False

    # Explicit --detector-shadow-filter opts in on a non-CrystFEL source.
    cache_optin = tmp_path / "cache_probixi_optin"
    args_optin = parser.parse_args([str(path), "--spacegroup", "P 2 2 2", "--dmin", "2.0",
                                    "--gain", "1.0", "--cache", str(cache_optin),
                                    "--detector-shadow-filter"])
    res_optin = P.load_prep(args_optin, verbose=False)
    assert res_optin.prep.n_obs_total == core.n_observations - int(in_shadow.sum())
    meta_optin = json.loads((cache_optin / "meta.json").read_text())
    assert meta_optin["signature"]["detector_shadow_filter"] is True
    assert meta_optin["recipe"]["detector_shadow_filter"] is True
