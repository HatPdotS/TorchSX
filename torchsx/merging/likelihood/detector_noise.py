"""Learned detector noise: an additive term and a gain dispersion of the counts, per panel or per resolution bin.

The detection likelihood is a deviance-scaled Poisson in the counts,
``log p = (-D/2) * iphi + 1/2 log iphi + logpeak`` with ``iphi = lam / V`` and
``V = lam + sig_b2`` in photon units (``lam = S + bg``: the expected count of the
peak at signal ``S``; ``sig_b2``: the variance of the background estimate).  To the
order the Poisson saddlepoint holds this is a Gaussian of variance ``V`` in the
counts, with the Poisson's skew at low counts.  Everything a detector does beyond
Poisson at its declared gain is absent from it.  This module replaces ``V`` by::

    V = A_p + B_p (lam + sig_b2)          (p = the observation's panel)

- ``A``  additive variance (read noise, pedestal; photons^2);
- ``B``  dispersion of the counting term: a gain that is off (B = true/declared).

The variance depends on the observation's **count** and **panel** only: nothing
per shot, crystal or geometry.  The count is the expected count ``lam`` at each
node of the signal integral, i.e. the detector's variance given the true count --
never the measured ``n``, whose use in a variance biases the fit the way
count-dependent weights bias a weighted mean.  It is condition-blind by
construction.  ``A = 0, B = 1`` is the plain model; the initial values are that up
to a negligible ``A0``.

There is no term in ``lam^2``: that is the multiplicative scatter's variance law,
and the two cannot be told apart.  :class:`ProbixiNoise` has none either: it takes
``A`` and ``B`` fixed from the source's own record of each observation.

Per panel, A and B are not hardware constants.  Within one panel the observations
span a narrow range of V, so only ``A + B V`` is identified and the two trade; and
a panel's position fixes its count level and resolution, which a per-panel term
therefore absorbs as well.

``--detector-noise auto`` fits **one global B** (``n_groups = 1``, ``terms = "B"``)
when preparation replaced a wrong declared gain by its calibration, whose estimate
is biased: B corrects the gain on the integrated sums.
``V = B (lam + sig_b2)`` is exactly a global gain error.

With ``edges`` the groups are resolution bins instead of panels (``--detector-noise
resolution``): group ``g`` holds the observations with ``edges[g-1] <= s^2 < edges[g]``,
``s^2 = 1 / (4 d^2)``.  A B per bin lets the counting variance scale with resolution,
which one global scale of the background variance cannot.

Parameters are ``log A, log B`` per group, **projected** into bounds after every
optimizer step (:meth:`project`), not squashed by a saturating function: Adam
normalises a small persistent gradient to a full step, and behind a saturating map
the raw value then walks without limit.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor

__all__ = ["DetectorNoise", "ProbixiNoise", "SourceTerms", "noise_from_config"]

#: ``(min, max)`` of each term: A in photons^2, B dimensionless
BOUNDS = {"A": (1e-4, 1e4), "B": (0.02, 100.0)}
INIT = {"A": 1e-2, "B": 1.0}
TERMS = "AB"


class DetectorNoise(nn.Module):
    """``V = A[p] + B[p] (lam + sig_b2)`` per group ``p``: a detector panel or a resolution bin.

    Parameters
    ----------
    n_groups
        Detector panels (observations carry ``panel_id`` in ``[0, n_groups)``), or
        resolution bins when ``edges`` is given.
    terms
        Which of ``"A"``, ``"B"`` are fitted; the other stays at its initial value
        (``"B"`` alone is a gain correction per group).
    edges
        ``n_groups - 1`` ascending bin edges in ``s^2 = 1 / (4 d^2)``.  The groups are
        then resolution bins and ``panel_id`` is not used.
    """

    def __init__(self, n_groups: int = 1, *, terms: str = TERMS, edges=None) -> None:
        super().__init__()
        if n_groups < 1:
            raise ValueError("n_groups must be positive")
        bad = set(terms) - set(TERMS)
        if bad or not terms:
            raise ValueError(f"terms must be a non-empty subset of {TERMS!r}, got {terms!r}")
        self.n_groups, self.terms = int(n_groups), "".join(t for t in TERMS if t in terms)
        for t in TERMS:
            p = nn.Parameter(torch.full((self.n_groups,), math.log(INIT[t])), requires_grad=t in self.terms)
            self.register_parameter(f"log_{t}", p)
        e = None if edges is None else torch.as_tensor(edges, dtype=torch.float32).flatten()
        if e is not None and (e.numel() != self.n_groups - 1 or bool((e[1:] <= e[:-1]).any())):
            raise ValueError(f"edges must be {self.n_groups - 1} ascending values, got {e.tolist()}")
        # configuration, not a fitted value: kept out of the state dict, written by config()
        self.register_buffer("edges", e, persistent=False)

    def config(self) -> dict:
        cfg = {"n_groups": self.n_groups, "terms": self.terms}
        if self.edges is not None:
            cfg["edges"] = self.edges.tolist()
        return cfg

    @classmethod
    def from_config(cls, cfg: dict) -> "DetectorNoise":
        return cls(int(cfg["n_groups"]), terms=str(cfg.get("terms", TERMS)), edges=cfg.get("edges"))

    def groups(self, meta) -> Tensor | None:
        """Group of each observation of ``meta``: its resolution bin, else its panel (``None``: one group)."""
        if self.edges is not None:
            return torch.bucketize(meta.s_sq.to(self.edges.dtype), self.edges, right=True)
        group = getattr(meta, "panel_id", None)
        return None if self.n_groups == 1 else group

    @torch.no_grad()
    def project(self) -> None:
        """Clamp every term into :data:`BOUNDS` (call after each optimizer step)."""
        for t, (lo, hi) in BOUNDS.items():
            getattr(self, f"log_{t}").clamp_(math.log(lo), math.log(hi))

    def obs_terms(self, meta) -> tuple[Tensor, Tensor]:
        """``(A, B)`` per observation of ``meta``."""
        return self.terms_obs(self.groups(meta), meta.hkl_idx.numel(), meta.hkl_idx.device)

    def terms_obs(self, group: Tensor | None, n: int, device=None) -> tuple[Tensor, Tensor]:
        """``(A, B)`` per observation, differentiable in the fitted terms."""
        if group is None:
            group = torch.zeros(n, dtype=torch.long, device=device or self.log_A.device)
        g = group.long()
        return self.log_A[g].exp(), self.log_B[g].exp()

    def values(self) -> dict:
        """Current ``A, B`` per group, for logging."""
        return {t: getattr(self, f"log_{t}").detach().exp().cpu().tolist() for t in TERMS}


class SourceTerms(tuple):
    """``(A', B)`` of :class:`ProbixiNoise`, with ``A' = A - B bg``: the law holds for ``S >= 0`` only."""


class ProbixiNoise(nn.Module):
    """The source's own variance law per observation, ``V = A + B S``: fixed, not fitted.

    probixi records, per reflection, the variance of the model-subtracted count
    ``y = n - bg`` given its true signal ``S`` (``err_a``, ``err_b``; the store holds
    them in photons, :attr:`ObsInfo.obs_noise`).  ``A`` is the variance at zero
    signal (background, read noise, the background estimate, pixel correlations),
    ``B`` the variance per unit signal (1 for a counting detector at its true gain).
    A relative variance (``S^2``) is the multiplicative scatter's, as for
    :class:`DetectorNoise`.

    The quadrature forms ``V = A' + B (lam + sig_b2)`` with ``lam = S + bg``.  ``A``
    holds the background estimate's variance, so the likelihood carries no
    background-variance factor of its own (``sig_b2 = 0``, enforced by
    :class:`~torchsx.nn.objective.MarginalNLL`) and :meth:`obs_terms` returns
    ``A' = A - B bg`` as :class:`SourceTerms`.

    A row without a usable record (``A`` or ``B`` not positive, or not finite) takes
    the plain model, ``V = lam + fallback_bvf * bg`` (the variance factor the run
    would otherwise have used).
    """

    kind = "probixi"

    def __init__(self, fallback_bvf: float = 0.0) -> None:
        super().__init__()
        self.fallback_bvf = float(fallback_bvf)

    def config(self) -> dict:
        return {"kind": self.kind, "fallback_bvf": self.fallback_bvf}

    @classmethod
    def from_config(cls, cfg: dict) -> "ProbixiNoise":
        return cls(float(cfg.get("fallback_bvf", 0.0)))

    def obs_terms(self, meta) -> SourceTerms:
        """``(A', B)`` per observation of ``meta`` (no gradient)."""
        rec, bg = getattr(meta, "obs_noise", None), getattr(meta, "bg", None)
        if rec is None or bg is None:
            raise ValueError("--detector-noise probixi needs the per-observation variance of an "
                             "on-disk prepared store (probixi err_a, err_b)")
        A, B = rec[:, 0], rec[:, 1]
        ok = torch.isfinite(A) & (A > 0) & torch.isfinite(B) & (B > 0)
        lam0 = bg.clamp(min=1e-6)
        A = torch.where(ok, A, lam0 + self.fallback_bvf * bg.clamp(min=0.0))
        B = torch.where(ok, B, torch.ones_like(B))
        return SourceTerms((A - B * bg, B))

    @torch.no_grad()
    def project(self) -> None:
        pass

    def values(self) -> dict:
        return {}


def noise_from_config(cfg: dict) -> nn.Module:
    """The noise module a checkpoint's ``detector_noise.config`` describes."""
    if cfg.get("kind") == ProbixiNoise.kind:
        return ProbixiNoise.from_config(cfg)
    return DetectorNoise.from_config(cfg)
