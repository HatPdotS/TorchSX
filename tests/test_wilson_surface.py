"""The Wilson surface: solved on the evidence at hand, stored as a function of hkl."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from torchsx.merging.likelihood import Poisson
from torchsx.merging.priors.reciprocal_basis import ReciprocalBasis
from torchsx.merging.scale import AmortizedScale
from torchsx.merging.quadrature.split_log_grid import SplitLogGrid
from torchsx.nn.objective import MarginalNLL
from torchsx.nn.posterior_target import PosteriorMergeTarget
from torchsx.nn.train_amortized import AmortizedTrainer, TrainConfig
from tests.test_amortized_training import _synthetic


def _target(I_true, width=0.02):
    n = I_true.numel()
    t = PosteriorMergeTarget(I_true.clone(), k_coarse=31, m_fine=129, n_sigma=8.0)
    t.set_basis(torch.ones(n, 1))                       # log Sigma = one coefficient
    t.fit_wilson_surface()
    t._loc = (I_true.log(), torch.full((n,), 0.05))
    v = t._loc[0][:, None] + t._loc[1][:, None] * t.u_coarse[None, :]
    S = -0.5 * ((v - I_true.log()[:, None]) / width) ** 2  # sharp likelihood at the true intensity
    return t, S


def _evidence(t, S):
    with torch.no_grad():
        return float(t.integrate(S)[0].double().sum())


def test_the_solve_recovers_the_wilson_mean():
    torch.manual_seed(0)
    I_true = torch.distributions.Exponential(1 / 50.0).sample((4000,)).clamp(min=0.5)
    t, S = _target(I_true)
    mean = float(I_true.mean())
    # with the intensities known, the Wilson maximum likelihood is their mean
    for start in (0.2 * mean, 5.0 * mean):
        t.set_wilson_coef(torch.tensor([math.log(start)]))
        assert 1 <= t.solve_wilson_surface(S) <= 30
        assert t.wilson_fit_iters >= 1
        assert abs(float(t.wilson_sigma[0]) / mean - 1) < 0.03


def test_the_solve_is_the_maximum_of_the_evidence_the_integral_reports():
    torch.manual_seed(1)
    I_true = torch.distributions.Exponential(1 / 50.0).sample((2000,)).clamp(min=0.5)
    t, S = _target(I_true, width=0.5)
    t.solve_wilson_surface(S)
    c, best = t.wilson_coef.clone(), _evidence(t, S)
    for shift in (-0.05, 0.05):
        t.set_wilson_coef(c + shift)
        assert _evidence(t, S) < best


def test_the_solve_does_not_depend_on_where_it_starts():
    torch.manual_seed(2)
    n = 3000
    x = torch.linspace(-1.0, 1.0, n)
    I_true = torch.distributions.Exponential(1.0).sample((n,)).clamp(min=1e-2) * (3.0 - 2.0 * x).exp()
    t, S = _target(I_true, width=0.3)
    t.set_basis(torch.stack([torch.ones(n), x, 2 * x * x - 1], 1))
    t.set_is_centric(torch.arange(n) % 9 == 0)
    t.fit_wilson_surface()
    t.solve_wilson_surface(S)
    ref = t.wilson_coef.clone()
    for start in (ref + torch.tensor([20.0, 0.0, 0.0]), ref + torch.tensor([-20.0, 0.0, 0.0]),
                  ref + torch.tensor([3.0, -8.0, 5.0])):
        t.set_wilson_coef(start)
        for _ in range(3):                              # a far start may take more than one solve
            t.solve_wilson_surface(S)
        torch.testing.assert_close(t.wilson_coef, ref, atol=2e-3, rtol=0)


def test_the_solve_fits_the_smooth_part_under_the_modulation():
    torch.manual_seed(3)
    n = 6000
    g = torch.where(torch.arange(n) % 2 == 0, 0.2, 1.8)
    I_true = (torch.distributions.Exponential(1 / 50.0).sample((n,)) * g).clamp(min=0.05)
    t, S = _target(I_true)
    t.set_modulation(g.log())
    t.set_wilson_coef(torch.tensor([math.log(5.0)]))
    t.solve_wilson_surface(S)
    assert abs(float(t.wilson_coef.exp()) / 50.0 - 1) < 0.05
    torch.testing.assert_close(t.wilson_sigma, (t.wilson_coef.exp() * g).clamp(min=t.floor))


def test_the_solve_leaves_out_rows_that_say_nothing():
    torch.manual_seed(4)
    I_true = torch.distributions.Exponential(1 / 50.0).sample((2000,)).clamp(min=0.5)
    t, S = _target(I_true, width=0.5)
    unseen = torch.arange(2000) % 10 == 0
    t.solve_wilson_surface(S.masked_fill(unseen[:, None], 0.0))
    ref = t.wilson_coef.clone()
    for bad in (float("nan"), float("inf")):
        t.fit_wilson_surface()
        t.solve_wilson_surface(S.masked_fill(unseen[:, None], bad))
        torch.testing.assert_close(t.wilson_coef, ref)
    t.wilson_coef.fill_(float("nan"))                   # nothing to start from
    t.solve_wilson_surface(S.masked_fill(unseen[:, None], 0.0))
    torch.testing.assert_close(t.wilson_coef, ref, atol=1e-3, rtol=0)
    start = t.wilson_coef.clone()
    assert t.solve_wilson_surface(torch.full_like(S, float("nan"))) == 0
    torch.testing.assert_close(t.wilson_coef, start)


def test_too_few_reflections_leave_the_surface_alone():
    I_true = torch.linspace(1.0, 100.0, 49)
    t, S = _target(I_true)
    start = t.wilson_sigma.clone()
    assert t.solve_wilson_surface(S) == 0               # 49 reflections for one coefficient
    torch.testing.assert_close(t.wilson_sigma, start)
    t.surface_min_reflections = 49
    assert t.solve_wilson_surface(S) >= 1


def test_the_solve_needs_the_smooth_basis():
    t = PosteriorMergeTarget(torch.linspace(1.0, 100.0, 80), k_coarse=31, m_fine=129, n_sigma=8.0)
    t._loc = (t.I_start.log(), torch.full((80,), 0.05))
    start = t.wilson_sigma.clone()
    assert t.solve_wilson_surface(torch.randn(80, 31)) == 0
    torch.testing.assert_close(t.wilson_sigma, start)
    assert not list(t.parameters())                     # the surface is not a trained quantity


def test_the_gradient_is_the_one_through_the_curves_alone():
    torch.manual_seed(5)
    I_true = torch.distributions.Exponential(1 / 50.0).sample((500,)).clamp(min=0.5)
    t, S = _target(I_true, width=0.5)
    S = S.clone().requires_grad_(True)
    t.solve_wilson_surface(S.detach())
    (g,) = torch.autograd.grad(t.integrate(S)[0].sum(), S)
    # the envelope: sharpening every curve a little and solving the surface
    # again changes the evidence, to first order, by this gradient
    dS = 1e-2 * S.detach()
    predicted = float((g * dS).double().sum())
    before = _evidence(t, S.detach())
    t.solve_wilson_surface(S.detach() + dS)
    assert abs(_evidence(t, S.detach() + dS) - before - predicted) < 0.02 * abs(predicted)


def _trainer(tmp_path, **cfg_kw):
    prep, params, *_ = _synthetic(n_hkl=40, n_xtal=24, per=8, n_cond=2)
    scale = AmortizedScale.from_prep(prep, d_model=8, context_folds=2)
    return AmortizedTrainer(
        prep, scale, MarginalNLL(SplitLogGrid(n_points=96), Poisson()), params,
        config=TrainConfig(device="cpu", outdir=str(tmp_path), heldout_frac=0.25,
                           posterior_k_coarse=5, posterior_m_fine=17, **cfg_kw),
    )


def _solving(tr):
    """A basis of two coefficients and a bound its 40 reflections meet, so the
    small trainer solves its surfaces."""
    tr.set_reciprocal_basis(ReciprocalBasis.from_hkl(
        tr.prep.hkl_valid.long(), tr.prep.median_cell, "P 1", degree=1, aniso=False))
    for t in tr.targets:
        t.surface_min_reflections = 5
    return tr


def _state0(tr, n=6):
    return tr.train_crystals[tr.condition[tr.train_crystals] == 0][:n]


def test_a_step_solves_the_surface_of_its_state_only(tmp_path):
    tr = _solving(_trainer(tmp_path))
    try:
        t0, t1 = tr.targets
        start = t0.wilson_coef.clone(), t1.wilson_coef.clone()
        assert not tr.step(tr.index.rows(_state0(tr))).get("step_skipped")
        assert t0.wilson_fit_iters >= 1 and not torch.equal(t0.wilson_coef, start[0])
        torch.testing.assert_close(t1.wilson_coef, start[1])         # the other state saw no data
        torch.testing.assert_close(
            t0.wilson_sigma, (t0.wilson_phi @ t0.wilson_coef).exp().clamp(min=t0.floor))
        # nothing of the surface is in the optimiser
        trained = {id(p) for g in tr.opt.param_groups for p in g["params"]}
        assert not any(id(p) in trained for t in tr.targets for p in t.parameters())
        assert all(g.get("name") != "wilson_surface" for g in tr.opt.param_groups)
    finally:
        tr.close()


def test_a_merge_has_the_surface_of_its_own_observations(tmp_path):
    """A merge starts at the Wilson fit to the data, whatever surface the last batch or
    merge left installed: the surface it solves, and the merge with it, depend on the
    network and its observations alone, in train's readout as in torchsx.merge."""
    tr = _solving(_trainer(tmp_path))
    try:
        t = tr.targets[0]
        ref = tr.merge(condition=0)
        coef = t.wilson_coef.clone()
        assert t.wilson_fit_iters >= 1
        for shift in (2.0, -2.0):
            t.set_wilson_coef(coef + torch.tensor([shift, 0.3]))
            again = tr.merge(condition=0)
            assert torch.equal(t.wilson_coef, coef)
            torch.testing.assert_close(again["F"], ref["F"], rtol=0, atol=0, equal_nan=True)
    finally:
        tr.close()


def test_the_surface_is_no_part_of_a_checkpoint(tmp_path):
    """Neither the best evaluation's surface nor any other is kept: restore_best brings
    back the network alone, a checkpoint holds no surface, and one that an earlier
    version stored is not read."""
    from torchsx.cli._pipeline import restore_checkpoint
    tr = _solving(_trainer(tmp_path))
    try:
        tr.step(tr.index.rows(_state0(tr)))
        tr.evaluate(tr.heldout_crystals)
        tr.best_heldout = -math.inf                                  # nothing later wins
        for _ in range(2):
            tr.step(tr.index.rows(_state0(tr)))
        latest = [t.wilson_coef.clone() for t in tr.targets]
        assert tr.restore_best()
        for t, c in zip(tr.targets, latest):
            assert torch.equal(t.wilson_coef, c)
        ck = torch.load(tr.save_best(tmp_path / "best.pt"), weights_only=False)
        assert "wilson_surface" not in ck
        ck["wilson_surface"] = {"basis": tr.reciprocal_basis.definition(), "coef": [c + 1.0 for c in latest]}
        restore_checkpoint(tr, ck)
        for t, c in zip(tr.targets, latest):
            assert torch.equal(t.wilson_coef, c)
    finally:
        tr.close()
