"""The source's own variance law per observation, V = A + B S (--detector-noise probixi)."""

import math

import duckdb
import pytest
import torch

from tests import test_duckdb_load
from torchsx.merging.likelihood import Poisson
from torchsx.merging.likelihood.detector_noise import (
    ProbixiNoise,
    SourceTerms,
    noise_from_config,
)
from torchsx.merging.quadrature.split_log_grid import (
    HAVE_TRITON,
    SplitLogGrid,
    noise_variance,
)
from torchsx.merging.scatter.mixture import PredictedMixtureScatter
from torchsx.nn.objective import MarginalNLL
from torchsx.nn.pooling import group_sum

GAIN = test_duckdb_load.GAIN
db_path = test_duckdb_load.db_path  # the fixture: a small probixi database

cuda = pytest.mark.skipif(
    not (torch.cuda.is_available() and HAVE_TRITON), reason="needs CUDA and Triton"
)


class Meta:
    def __init__(self, ids, hkl, bg, noise):
        self.obs_id, self.hkl_idx, self.bg, self.obs_noise = ids, hkl, bg, noise

    def slice(self, start, end):
        return Meta(
            self.obs_id[start:end],
            self.hkl_idx[start:end],
            self.bg[start:end],
            self.obs_noise[start:end],
        )


def problem(n=4000, n_hkl=150, K=9, c=4, seed=5, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    rand = lambda *s: torch.rand(*s, generator=g, dtype=torch.float64)
    bg = (rand(n) * math.log(800 / 0.3) + math.log(0.3)).exp()
    signal = (rand(n) * math.log(2e4 / 0.01) + math.log(0.01)).exp() * (rand(n) < 0.8)
    counts = torch.poisson(signal + bg, generator=g)
    counts[:8] = 0
    mu = (signal + 0.5 * bg.sqrt()).log() + (rand(n) - 0.5) * 2
    pi = torch.log_softmax((rand(n, c) - 0.5) * 6, 1)
    offset = (rand(n, c) - 0.5) * 2
    offset[:, 0] = 0
    lo = math.log(0.25) + rand(n, c) * math.log(3 / 0.25)
    hi = lo - rand(n, c)
    mix = torch.cat((pi, offset, lo, hi, torch.full_like(lo, math.log(2))), 1)
    hkl = torch.randint(0, n_hkl, (n,), generator=g)
    v = (rand(n_hkl)[:, None] - 0.5) * 2 + torch.linspace(
        -3, 3, K, dtype=torch.float64
    )[None, :]
    noise = torch.stack(((rand(n) * 3 + 0.5) * bg + 2.0, rand(n) * 1.5 + 0.5), 1)
    f = lambda x: x.to(device, torch.float32)
    return f(counts), f(bg), f(mu), f(mix), hkl.to(device), f(v), f(noise)


def build(noise=None, bvf=0.0, device="cpu"):
    obj = MarginalNLL(
        SplitLogGrid(n_points=192),
        Poisson(bg_var_factor=bvf),
        detector_noise=noise,
    ).to(device)
    return obj, PredictedMixtureScatter(4, fixed_gaussian=True)


def node_loop(obj, scatter, mu, n_ph, bg, meta, v, n_hkl):
    cols = [
        group_sum(
            obj.log_prob(
                scatter,
                None,
                v[:, c].index_select(0, meta.hkl_idx) + mu,
                n_ph,
                bg,
                meta,
            ),
            meta.hkl_idx,
            n_hkl,
        )
        for c in range(v.shape[1])
    ]
    return torch.stack(cols, 1)


def curves(obj, scatter, n_ph, bg, mu, mix, hkl, v, noise):
    meta = Meta(torch.arange(len(mu), device=mu.device), hkl, bg, noise)
    scatter.set_prediction(meta.obs_id, mix)
    return node_loop(obj, scatter, mu, n_ph, bg, meta, v, v.shape[0])


def test_terms_give_A_plus_B_S():
    bg = torch.tensor([3.0, 10.0, 0.5])
    rec = torch.tensor([[7.0, 1.2], [30.0, 2.0], [0.0, 0.0]])
    terms = ProbixiNoise(fallback_bvf=0.25).obs_terms(Meta(None, None, bg, rec))
    assert isinstance(terms, SourceTerms) and len(terms) == 2
    S = torch.tensor([4.0, 4.0, 4.0])
    V = noise_variance(S + bg, 0.0, terms)
    torch.testing.assert_close(V[:2], rec[:2, 0] + rec[:2, 1] * S[:2])
    # no record: the plain model with the factor the run would have used
    torch.testing.assert_close(V[2], S[2] + bg[2] * 1.25)
    # a recorded A that vanishes is raised to the smallest variance a fit may take
    tiny = ProbixiNoise().obs_terms(Meta(None, None, bg[:1], torch.tensor([[1e-9, 1.0]])))
    torch.testing.assert_close(noise_variance(bg[:1], 0.0, tiny), torch.tensor([ProbixiNoise.A_MIN]))


def test_plain_terms_reproduce_the_plain_model():
    """A = bg, B = 1 is the deviance-scaled Poisson without a variance factor."""
    n_ph, bg, mu, mix, hkl, v, _ = problem()
    # a count of 0 on a background of hundreds has log p ~ -500: that far down the two
    # node placements differ by several units, on a level that carries no weight
    keep = n_ph > bg - 8.0 * bg.sqrt()
    n_ph, bg, mu, mix, hkl = (x[keep] for x in (n_ph, bg, mu, mix, hkl))
    rec = torch.stack((bg, torch.ones_like(bg)), 1)
    obj, scatter = build()
    plain = curves(obj, scatter, n_ph, bg, mu, mix, hkl, v, rec)
    obj, scatter = build(ProbixiNoise())
    same = curves(obj, scatter, n_ph, bg, mu, mix, hkl, v, rec)
    # the same integrand; below the background (n < bg) the window centres on S = 0
    # rather than on lam = n, which moves the nodes, not the model
    torch.testing.assert_close(same, plain, rtol=3e-5, atol=3e-3)


def test_rows_without_a_record_keep_the_variance_factor():
    n_ph, bg, mu, mix, hkl, v, _ = problem(seed=7)
    obj, scatter = build(bvf=1.16)
    plain = curves(obj, scatter, n_ph, bg, mu, mix, hkl, v, None)
    obj, scatter = build(ProbixiNoise(fallback_bvf=1.16))
    same = curves(obj, scatter, n_ph, bg, mu, mix, hkl, v, torch.zeros(len(bg), 2))
    torch.testing.assert_close(same, plain, rtol=3e-5, atol=3e-3)


def test_objective_refuses_a_variance_factor_with_the_source_law():
    _n_ph, bg, _mu, _mix, hkl, _v, rec = problem(n=50, n_hkl=5)
    obj, _scatter = build(ProbixiNoise(), bvf=0.5)
    with pytest.raises(ValueError, match="bg_var_factor"):
        obj.noise_terms(Meta(torch.arange(50), hkl, bg, rec))


def test_config_round_trip():
    dn = noise_from_config(ProbixiNoise(0.07).config())
    assert isinstance(dn, ProbixiNoise) and dn.fallback_bvf == pytest.approx(0.07)
    assert dict(dn.state_dict()) == {} and list(dn.parameters()) == []


def _with_law(db_path):
    """err_a = 3 + intensity (ADU^2), err_b = 2 GAIN (ADU) on every reflection."""
    with duckdb.connect(str(db_path)) as conn:
        for c in ("err_a", "err_b"):
            conn.execute(f"ALTER TABLE reflections ADD COLUMN {c} DOUBLE")
        conn.execute(
            f"UPDATE reflections SET err_a = 3.0 + intensity, err_b = {2.0 * GAIN}"
        )


def _args(db_path, out, *flags):
    from torchsx.cli.train import _build_parser

    return _build_parser().parse_args(
        [
            str(db_path),
            "--spacegroup",
            "P 43 21 2",
            "--dmin",
            "1.0",
            "--gain",
            "trust_input",
            "--device",
            "cpu",
            "-o",
            str(out),
            *flags,
        ]
    )


def test_auto_gain_takes_the_gain_of_a_probixi_database_as_it_is(db_path, tmp_path, monkeypatch):
    from torchsx.cli import _pipeline as P
    from torchsx.merging.hkl.noise import PoissonNoiseModel

    def calibrated(*a, **k):
        raise AssertionError("a gain calibration ran on a probixi database")

    monkeypatch.setattr(PoissonNoiseModel, "calibrate_sigma2_of_bg", calibrated)
    monkeypatch.setattr(PoissonNoiseModel, "calibrate_gain_truncnorm", calibrated)
    args = _args(db_path, tmp_path / "run")
    args.gain = "auto"
    selection = P.load_prep(args, verbose=False).recipe["measurement"]["gain_selection"]
    assert selection["mode"] == "auto" and selection["selected_gain"] == pytest.approx(GAIN)
    assert "probixi" in selection["reason"]
    # calibrate still calibrates
    args = _args(db_path, tmp_path / "forced")
    args.gain = "calibrate"
    with pytest.raises(AssertionError, match="gain calibration ran"):
        P.load_prep(args, verbose=False)


def test_store_carries_the_law_in_photons(db_path, tmp_path):
    from torchsx.cli import _pipeline as P

    _with_law(db_path)
    bundle = P.load_prep(_args(db_path, tmp_path / "run"), verbose=False)
    prep = bundle.prep
    assert bundle.recipe["obs_noise_rows"] == prep.n_obs_total == 7
    oi = prep.batch(torch.arange(prep.n_obs_total), "cpu")
    # model background: I_obs G = intensity + n 5 - 40
    intensity = oi.I_obs * GAIN - 5.0 * oi.n_pix + 40.0
    torch.testing.assert_close(oi.obs_noise[:, 0], (3.0 + intensity) / GAIN**2)
    torch.testing.assert_close(oi.obs_noise[:, 1], torch.full_like(oi.bg, 2.0))
    torch.testing.assert_close(
        oi.gather(torch.tensor([4, 1])).obs_noise, oi.obs_noise[[4, 1]]
    )
    prep.close()


def test_store_without_the_law_is_refused_by_the_mode(db_path, tmp_path):
    from torchsx.cli import _pipeline as P

    args = _args(db_path, tmp_path / "run", "--detector-noise", "probixi")
    bundle = P.load_prep(args, verbose=False)
    oi = bundle.prep.batch(torch.arange(bundle.prep.n_obs_total), "cpu")
    assert bundle.recipe["obs_noise_rows"] == 0 and bool((oi.obs_noise == 0).all())
    with pytest.raises(SystemExit, match="records no variance law"):
        P.build_stack(bundle, args, verbose=False)
    bundle.prep.close()


def test_mode_trains_saves_and_merges_with_the_law(db_path, tmp_path):
    """The likelihood drops its variance factor, the checkpoint brings the law back
    for the merge, and the posterior merge reads the law."""
    from tests.test_cli_pipeline import _trainer_from_stack
    from torchsx.cli import _pipeline as P
    from torchsx.cli.merge_nn import _build_parser as merge_parser

    _with_law(db_path)
    args = _args(db_path, tmp_path / "run", "--detector-noise", "probixi")
    bundle = P.load_prep(args, verbose=False)
    host, params, scale, obj, S = P.build_stack(bundle, args, verbose=False)
    assert isinstance(obj.detector_noise, ProbixiNoise)
    assert obj.likelihood.bg_var_factor == 0.0 and S["bg_var_factor"] == 0.0
    assert bundle.bg_var_factor > 0
    assert obj.detector_noise.fallback_bvf == pytest.approx(bundle.bg_var_factor)
    tr = _trainer_from_stack(host, params, scale, obj, S)
    try:
        tr.data_recipe = dict(bundle.recipe)
        ck = torch.load(tr.save_best(tmp_path / "model.pt"), weights_only=False)
        assert ck["detector_noise"]["config"]["kind"] == "probixi"
        assert ck["likelihood"]["bg_var_factor"] == 0.0
        margs = merge_parser().parse_args(
            ["ck.pt", str(db_path), "-o", str(tmp_path / "out"), "--device", "cpu"]
        )
        _p, _q, _r, restored, S2 = P.build_stack(bundle, margs, ckpt=ck, verbose=False)
        assert isinstance(restored.detector_noise, ProbixiNoise)
        assert (
            restored.likelihood.bg_var_factor == 0.0
            and S2["detector_noise"] == "checkpoint"
        )
        scale.eval()
        base = tr.merge()
        # the posterior merge reads the law: other terms, other merged values
        orig = obj.detector_noise.obs_terms

        def wider(meta):
            A, B = orig(meta)
            return SourceTerms((A - 3.0 * meta.bg, B + 3.0))

        obj.detector_noise.obs_terms = wider
        obj._noise_cache = None
        wide = tr.merge()
        seen = base["seen"] & torch.isfinite(base["I0"])
        assert seen.any()
        assert not torch.allclose(
            wide["I0"][seen], base["I0"][seen], rtol=1e-4, atol=0.0
        )
    finally:
        tr.close()
        bundle.prep.close()


@pytest.mark.parametrize("ram_mb", [1024, 0])  # host RAM and disk spill
def test_merge_cache_replays_the_law(ram_mb):
    """The merge's prediction cache returns the terms of the batch it stored."""
    from torchsx.merging.observations import ObsInfo
    from torchsx.nn._merge_cache import MergePredictionCache
    from torchsx.nn.heads import ScalePrediction

    bg = torch.tensor([3.0, 10.0, 0.5, 6.0, 2.0])
    rec = torch.tensor([[7.0, 1.2], [30.0, 2.0], [0.0, 0.0], [9.0, 1.1], [4.0, 0.9]])
    meta = ObsInfo(
        crystal_id=torch.tensor([0, 0, 0, 1, 1]),
        s_sq=torch.zeros(5),
        hkl_idx=torch.tensor([10, 11, 12, 10, 13]),
        n_crystals=2,
        obs_noise=rec,
        bg=bg,
    )
    pred = ScalePrediction(
        log_K=torch.zeros(5), log_w=torch.empty(0), log_e_s=torch.zeros(5), mix=torch.ones(5, 5)
    )
    noise = ProbixiNoise(fallback_bvf=0.25)
    with MergePredictionCache(
        n_crystals_total=2,
        n_obs_capacity=5,
        n_components=1,
        fixed_gaussian=True,
        has_panel=True,
        has_obs_noise=True,
        ram_budget_bytes=ram_mb * (1 << 20),
    ) as cache:
        cache.append_batch(torch.tensor([0, 1]), torch.tensor([3, 2]), pred, torch.ones(5), bg, meta)
        [(got, pred_out, _n, _bg)] = cache.iter_batches(torch.tensor([1, 0]), 10, torch.device("cpu"))
    order = torch.tensor([3, 4, 0, 1, 2])
    assert torch.equal(got.obs_noise, rec[order])
    assert torch.equal(pred_out.mix[:, :4], torch.ones(5, 4))
    for a, b in zip(noise.obs_terms(got), noise.obs_terms(meta)):
        assert torch.equal(a, b[order])


@cuda
def test_kernel_matches_the_node_loop():
    """The fused all-nodes kernel with A' and B per observation against the eager
    node-by-node marginal: values and the gradients in mu and the mixture."""
    import torchsx.nn.posterior_target as pt  # noqa: F401
    from torchsx.merging.quadrature._posterior_nodes_triton import posterior_node_sums

    n_ph, bg, mu0, mix0, hkl, v, rec = problem(n=20000, n_hkl=700, K=31, device="cuda")
    n_hkl = v.shape[0]
    out = {}
    for name in ("loop", "fused"):
        obj, scatter = build(ProbixiNoise(), device="cuda")
        meta = Meta(torch.arange(len(mu0), device="cuda"), hkl, bg, rec)
        mu = mu0.clone().requires_grad_()
        mix = mix0.clone().requires_grad_()
        scatter.set_prediction(meta.obs_id, mix)
        if name == "loop":
            S = node_loop(obj, scatter, mu, n_ph, bg, meta, v, n_hkl)
        else:
            q, lik = obj.quadrature, obj.likelihood
            noise = obj.noise_terms(meta)
            p = q.grid_params(
                n_ph, bg, q._sig_b2(lik, bg), q._bg_mean_offset(lik), noise
            )
            S = posterior_node_sums(
                mu,
                scatter.mixture_obs(meta),
                v,
                meta.hkl_idx,
                n_ph,
                p,
                q.n_points,
                sig_b2=None,
                n_hkl=n_hkl,
                noise=noise,
            )
        W = torch.randn(S.shape, generator=torch.Generator().manual_seed(3)).cuda()
        out[name] = (S.detach(), torch.autograd.grad((S * W).sum(), [mu, mix]))
    S_ref, g_ref = out["loop"]
    S_new, g_new = out["fused"]
    torch.testing.assert_close(S_new, S_ref, rtol=1e-5, atol=2e-3)
    # the eager reference frees the GenGauss shape: the log-beta block is not compared
    C = mix0.shape[1] // 5
    g_new = (g_new[0], g_new[1][:, : 4 * C])
    g_ref = (g_ref[0], g_ref[1][:, : 4 * C])
    for a, b in zip(g_new, g_ref):
        torch.testing.assert_close(a, b, rtol=2e-4, atol=2e-4 * float(b.abs().max()))
