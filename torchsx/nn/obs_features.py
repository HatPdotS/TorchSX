"""Per-observation features for the amortised scale model, with the tiering
that keeps the design honest.

Two tiers, and the split is load-bearing:

``self`` features
    What the scale head sees for the observation it is scaling.  Smooth
    diffraction geometry only.  An observation's own intensity is **forbidden**
    here — with it, ``K_j = I_j / I0_h`` fits perfectly and means nothing.  So
    are its Miller indices: a scale that depends on the reflection's identity
    is degenerate with ``I0`` (``K(h) I0(h)``), and it is the one channel that
    can manufacture a difference peak.

``context`` features
    What the observation's peers contribute.  May include intensity and σ,
    because the encoder keeps every observation's own measurement out of its
    own embedding.

    The peers are not a fallback for missing geometry — they are a **better
    measurement than ``j``'s own geometry can be**.  Reflection ``j``'s
    excitation error is computed from a refined orientation that is itself in
    error, and it carries no information at all about the pulse spectrum, which
    at SASE jitters shot to shot.  The other reflections *measure the crystal's
    state*: which of them came out strong or weak, given where they nominally
    sat, constrains the orientation error and the spectral content, and those
    are what actually set ``j``'s partiality.  (When integration fixes the
    profile radius, the one geometric partiality parameter is also constant
    across every crystal.)

    That makes the context a **regression problem**: fit the crystal's scale
    function from ``(geometry, observed scale)`` pairs over the peers, then
    evaluate it at ``j``.  Both halves of the pair must therefore be present —
    geometry alone says nothing, and raw intensity alone conflates "this
    reflection is intrinsically strong" (I0) with "this reflection was well
    positioned" (partiality).  ``obs_scale`` separates them: the peer's
    intensity over the plain mean of its own reflection's observations, in
    which that reflection's intrinsic brightness divides out.  Every context
    channel is a fixed function of the observations, so no merge has to be
    kept, refreshed or stored to form them.

Both guards are enforced in ``__init__``, not left to convention.

Condition blindness
-------------------
The scale model must never see ``delay_bin_idx`` or ``unique_timepoints``.
*Any* degree of freedom that can distinguish light from dark will absorb the
difference signal — that is the one failure mode which would produce a
confident, publishable, wrong answer.  Conditions are handled
partialator-style: one shared network, separate merge targets per condition.
Construction raises if a condition field is requested.

This module works from ``PreparedObs`` / ``ObsInfo`` (the merging pipeline's
representation).
"""

from __future__ import annotations

import warnings

import torch
import torch.nn as nn
from torch import Tensor

from torchsx.merging.observations import (
    CRYSTAL_FEAT_COLUMNS, DEFAULT_CRYSTAL_FEATURES, ObsInfo, PreparedObs,
)

__all__ = [
    "SELF_FEATURES",
    "CONTEXT_ONLY_FEATURES",
    "CRYSTAL_FEATURES",
    "FORBIDDEN_IN_SELF",
    "CONDITION_FEATURES",
    "ObsFeatureSpec",
]

#: Geometry the scale head may see for its own observation.
SELF_FEATURES: tuple[str, ...] = (
    "s_sq",            # resolution, (sin θ / λ)²  — a MAGNITUDE
    "ewald_offset",    # signed excitation error (Å⁻¹) → partiality
    # Lab-frame scattering DIRECTION.  Without it an orientation error is not
    # representable at all: a small misorientation ``delta`` shifts the
    # excitation error by ``(delta x q) . s_hat``, which depends on where the
    # reflection sits, not how far out it is.  "Reflections on this side of the
    # pattern run high" needs a direction.  Lab frame, not crystal frame — the
    # crystal-frame direction is just hkl and would be degenerate with I0.
    "qx", "qy", "qz",
    "beam_energy",     # per-shot photon energy — SASE spectrum jitters
    "crystal_res",     # per-crystal diffraction limit (crystal quality)
    "fs", "ss",        # detector position (absorption, geometry)
    "panel",           # detector panel
)

#: Recorded disk pixel count; constant, hence dropped, under nominal disks.
DISK_FEATURE: str = "disk_pix"

#: Measurement channels: context only, never features of the observation being scaled.
CONTEXT_ONLY_FEATURES: tuple[str, ...] = (
    "signed_log_I",    # sign(I)·log1p(|I|) — keeps the negatives
    "log_sigma",
    "i_over_sigma",    # the dimensionless one that actually carries weight
    "log_bg",
    # The peer's *observed scale*: n' over the plain mean of its reflection's
    # observations.  This is the channel that carries partiality -- raw
    # intensity only tells the network how bright the crystal is.  Linear and
    # clipped, not logged: negatives are real.
    "obs_scale",
    # The same ratio with the clips moved: bounded where the reflection's mean
    # is small against the peer's sigma.
    "obs_scale_over_sigma",
    # How bright the peer's reflection is: the log of that plain mean, so the
    # network can tell how informative a peer's ratio is.
    "log_I_mean",
)

FORBIDDEN_IN_SELF: frozenset[str] = frozenset(CONTEXT_ONLY_FEATURES)

#: Per-CRYSTAL metadata, one row per crystal (``ObsInfo.crystal_feat``).  Read
#: by the encoder's crystal-level input head, once per crystal rather than once
#: per observation.  No intensity, so no exclusion is needed.  ``beam_energy``
#: and ``crystal_res`` also remain per-observation self features for now.
CRYSTAL_FEATURES: tuple[str, ...] = DEFAULT_CRYSTAL_FEATURES

#: Never allowed in either tier.  See the module docstring.
CONDITION_FEATURES: frozenset[str] = frozenset(
    {"delay_bin_idx", "unique_timepoints", "timepoint", "delay", "condition"}
)


class ObsFeatureSpec(nn.Module):
    """Builds ``(x_self, x_ctx)`` from an ``ObsInfo`` slice or gather.

    Raw per-observation channels (``I``, ``bg``, ``sigma``) are held as buffers and addressed by ``meta.obs_id``, so this works
    identically under a contiguous ``ObsInfo.slice`` and an arbitrary
    crystal-batched ``ObsInfo.gather``.

    Normalisation statistics are computed once over the full dataset at
    construction and stored as buffers, so a batch is never normalised against
    its own statistics (which would leak batch composition into the features).

    The standardisation is robust (:func:`robust_stats`): a column is centred and
    scaled by its winsorised mean and standard deviation, a missing
    (non-finite) value reads as the centre, and every standardised value is clipped to
    ``±Z_CLIP``.  One absurd value -- a crystal whose diffraction limit is a
    999 Å sentinel, a shot with no recorded photon energy -- can then neither
    stretch the scale of the healthy rows nor reach the network as a
    thousand-sigma input (#49).  ``_mean``/``_std`` (and ``_crys_mean``/
    ``_crys_std``) hold that centre and scale.
    """

    def __init__(
        self,
        prep: PreparedObs,
        *,
        self_features: tuple[str, ...] = SELF_FEATURES,
        context_features: tuple[str, ...] | None = None,
        crystal_features: tuple[str, ...] | None = None,
        phase_classes=None,
    ) -> None:
        super().__init__()
        #: Optional pseudo-translation classes
        #: (:class:`~torchsx.merging.scale.pseudo_translation.PhaseClasses`): each
        #: observation reads its reflection's phase cosines as the self features
        #: ``phase_c0 ..``.  A factor of ``h`` they open between scale and
        #: intensity is held by the tether's ``phase`` term.
        self.phase_classes = phase_classes
        phase_names = (tuple(f"phase_c{j}" for j in range(phase_classes.n_translations))
                       if phase_classes is not None else ())
        self_features = tuple(self_features) + tuple(f for f in phase_names if f not in self_features)
        if context_features is not None:
            context_features = tuple(context_features) + tuple(
                f for f in phase_names if f not in context_features)
        stray = [f for f in tuple(self_features) + tuple(context_features or ())
                 if f.startswith("phase_c") and f not in phase_names]
        if stray:
            raise ValueError(f"{stray} need the pseudo-translation classes they were trained with")

        if context_features is None:
            context_features = tuple(self_features) + CONTEXT_ONLY_FEATURES

        leaks = FORBIDDEN_IN_SELF.intersection(self_features)
        if leaks:
            raise ValueError(
                f"{sorted(leaks)} may not be self features: routing an "
                f"observation's own intensity to the scale head makes "
                f"K_j = I_j / I0_h fit perfectly and mean nothing. "
                f"Put them in context_features, which the encoder hides from "
                f"the observation's own readout."
            )
        crystal_features = (
            tuple(crystal_features) if crystal_features is not None
            else (CRYSTAL_FEATURES if prep.obs_info.crystal_feat is not None else ())
        )
        unknown = set(crystal_features) - set(CRYSTAL_FEAT_COLUMNS)
        if unknown:
            raise KeyError(f"unknown crystal features {sorted(unknown)}")
        if crystal_features and prep.obs_info.crystal_feat is None:
            raise ValueError(
                "crystal_features requested but ObsInfo.crystal_feat is None "
                "(prepare_observations builds it from the stream core)"
            )
        for tier, names in (("self", self_features), ("context", context_features),
                            ("crystal", crystal_features)):
            bad = CONDITION_FEATURES.intersection(names)
            if bad:
                raise ValueError(
                    f"{sorted(bad)} requested as {tier} features. The scale "
                    f"model must be blind to the light/dark condition — any "
                    f"degree of freedom that distinguishes them absorbs the "
                    f"difference signal. Use separate merge targets instead."
                )

        self.self_features = tuple(self_features)
        self.context_features = tuple(context_features)
        self.crystal_features = tuple(crystal_features)

        from torchsx.merging.store import PreparedStore

        oi = prep.obs_info
        #: Observations on disk: every batch carries its own I, bg and sigma,
        #: and the whole-set tables come from the store.
        self._store = prep if isinstance(prep, PreparedStore) else None
        if self._store is None and oi.obs_id is None:
            raise ValueError("ObsInfo.obs_id is required (prepare_observations sets it)")

        if self._store is not None:
            I = bg = sigma = torch.zeros(0)
        else:
            I = prep.I_obs.float()
            bg = prep.bg.float()
            sigma = (
                oi.sigma.float() if oi.sigma is not None
                else (I.abs() + bg.clamp(min=0) + 1.0).sqrt()   # Poisson fallback
            )
        # persistent=False on every buffer that is a COPY OF THE DATA.  They
        # are rebuilt from the prep at construction, so saving them puts the
        # data set in the checkpoint: three per-observation arrays, gigabytes
        # on a large set, rewritten at every epoch's save_best.  Worse, a strict
        # load would then
        # demand that a *different* data set have the same number of rows.  The
        # standardisation statistics below stay persistent: those are fitted,
        # and a merge that recomputed them would be standardising on its own
        # subset.
        self.register_buffer("_I", I, persistent=False)
        self.register_buffer("_bg", bg, persistent=False)
        self.register_buffer("_sigma", sigma.clamp(min=1e-6), persistent=False)
        self.register_buffer(
            "_phase", torch.as_tensor(phase_classes.cosines(prep.hkl_valid.long().cpu().numpy()),
                                      dtype=torch.float32)
            if phase_classes is not None else torch.zeros(prep.hkl_valid.shape[0], 0), persistent=False)
        self.has_supplied_sigma = (oi.has_sigma if self._store is not None
                                   else oi.sigma is not None)
        # The per-reflection context channels are fixed by the data alone and
        # computed once over every observation of the prepared set, all
        # conditions pooled: one table for every condition, so neither can tell
        # the network which condition a crystal belongs to.
        from torchsx.nn.merge_target import plain_mean
        self.register_buffer("_I_mean", prep.plain_mean() if self._store is not None
                             else plain_mean(I, oi.hkl_idx, prep.n_valid),
                             persistent=False)

        # Normalisation stats over the FULL dataset (never per batch — that
        # would leak batch composition into the features).
        self._stat_obs_info = oi
        self._stat_names = tuple(
            sorted(set(self.self_features) | set(self.context_features))
        )
        self.register_buffer("_mean", torch.zeros(len(self._stat_names)))
        self.register_buffer("_std", torch.ones(len(self._stat_names)))
        self.register_buffer(
            "_const", torch.zeros(len(self._stat_names), dtype=torch.bool)
        )
        self._reported_const: list[str] = []

        # Per-crystal table.  Standardised over CRYSTALS (rows of the table),
        # with the same constant-column rule as the per-observation tiers.
        n_cf = len(self.crystal_features)
        if n_cf:
            idx = [CRYSTAL_FEAT_COLUMNS.index(k) for k in self.crystal_features]
            raw = oi.crystal_feat.float()[:, idx]
            if raw.shape[0] != oi.n_crystals:
                raise ValueError(
                    f"crystal_feat has {raw.shape[0]} rows for {oi.n_crystals} crystals"
                )
        else:
            raw = torch.zeros(oi.n_crystals, 0)
        self.register_buffer("_crys_raw", raw, persistent=False)
        self.register_buffer("_crys_mean", torch.zeros(n_cf))
        self.register_buffer("_crys_std", torch.ones(n_cf))
        self.register_buffer("_crys_const", torch.zeros(n_cf, dtype=torch.bool))
        if n_cf:
            # Only crystals that actually have observations define the stats.
            present = (prep.crystal_counts() if self._store is not None else
                       torch.bincount(oi.crystal_id, minlength=oi.n_crystals)) > 0
            rows = raw[present.to(raw.device)]
            centre, scale, const = robust_stats(rows, self.WINSOR_Q, self.CONST_REL_TOL)
            self._crys_mean.copy_(centre)
            self._crys_std.copy_(scale)
            self._crys_const.copy_(const)
            self._report_extremes(
                "per-crystal", self.crystal_features, rows, centre, scale, const,
                ids=torch.nonzero(present, as_tuple=True)[0])
        self._recompute_stats()

    #: A column whose spread is below this fraction of its own scale carries
    #: no information and is treated as constant.
    CONST_REL_TOL: float = 1e-6

    #: Standardised features are clipped to ``±Z_CLIP``.  Far outside any
    #: healthy column (a Gaussian column reaches 10 sigma once in ~1e23 rows),
    #: well inside what the heads and the quadrature kernel stay finite on.
    Z_CLIP: float = 10.0

    #: Each tail fraction winsorised before the spread of a column is taken,
    #: so a few sentinel rows cannot inflate it (see :func:`robust_stats`).
    WINSOR_Q: float = 1e-3

    #: Rows used to estimate the per-feature mean and std.  Full-dataset stats
    #: over ~1e8 observations buy nothing a 2 M sample does not already give.
    STAT_SAMPLE: int = 2_000_000

    @torch.no_grad()
    def _recompute_stats(self) -> None:
        """Normalisation over the full dataset, computed once at construction."""
        # Subsample.  These are per-feature means and standard deviations, and
        # 2 M rows fix them to ~0.1 %; using all of ~1e8 costs a GB-scale
        # host-device transfer every epoch once `prep` is host-resident, because the
        # module's own `_I`/`_sigma` buffers live on the compute device while
        # the cached stat meta does not.  Deterministic, so the normalisation
        # does not jitter between calls.
        if self._store is not None:
            n = self._store.n_obs_total
            meta_s = (self._store.random_rows(self.STAT_SAMPLE, 0) if n > self.STAT_SAMPLE
                      else self._store.gather(torch.arange(n)))
        else:
            meta_s = self._stat_obs_info
            n = int(meta_s.hkl_idx.numel())
            if n > self.STAT_SAMPLE:
                # With replacement: a full randperm(n) to take 2 M rows costs
                # seconds at 1e8 observations and buys nothing for a mean and std.
                g = torch.Generator(device="cpu").manual_seed(0)
                idx = torch.randint(n, (self.STAT_SAMPLE,), generator=g)
                meta_s = meta_s.gather(idx.to(meta_s.hkl_idx.device))
        meta_s = meta_s.to(self._I.device)
        full = self._raw_columns(meta_s, self._stat_names)
        cols = torch.stack([full[k].float() for k in self._stat_names], dim=1)

        # Near-constant columns must be zeroed, not standardised.  Dividing by
        # a std of ~0 amplifies float noise without limit: a ``beam_energy``
        # with essentially no spread, normalised, gives feature values of
        # order 1e6 and a loss to match.  ``profile_rad`` is exactly constant
        # whenever integration fixes the profile radius, so this is not a
        # corner case.  ``robust_stats`` flags them.
        centre, scale, const = robust_stats(cols, self.WINSOR_Q, self.CONST_REL_TOL)
        self._mean.copy_(centre.to(self._mean.device))
        self._std.copy_(scale.to(self._std.device))
        self._const.copy_(const.to(self._const.device))
        self._report_extremes("per-observation", self._stat_names, cols,
                              centre, scale, const)
        dropped = [n for n, c in zip(self._stat_names, const.tolist()) if c]
        if dropped and dropped != self._reported_const:
            self._reported_const = dropped
            warnings.warn(
                f"ObsFeatureSpec: {dropped} are constant to within "
                f"{self.CONST_REL_TOL:g} and carry no information; they are "
                f"emitted as zeros rather than standardised.",
                RuntimeWarning, stacklevel=2,
            )

    def _report_extremes(self, tier: str, names, rows: Tensor, centre: Tensor,
                         scale: Tensor, const: Tensor, ids: Tensor | None = None) -> None:
        """Warn about columns with missing values or values beyond ``±Z_CLIP``.

        ``rows`` are the rows the statistics were taken over (for the
        per-observation tier a sample).  With ``ids`` (the per-crystal table)
        the warning names the first offending crystals.
        """
        z = (rows - centre.to(rows.device)) / scale.to(rows.device)
        notes = []
        for j, name in enumerate(names):
            if bool(const[j]):
                continue
            missing = ~torch.isfinite(rows[:, j])
            far = torch.isfinite(z[:, j]) & (z[:, j].abs() > self.Z_CLIP)
            n_miss, n_far = int(missing.sum()), int(far.sum())
            if not (n_miss or n_far):
                continue
            parts = []
            if n_miss:
                parts.append(f"{n_miss} missing (read as the mean)")
            if n_far:
                worst = float(rows[:, j][far][z[:, j][far].abs().argmax()])
                parts.append(f"{n_far} beyond ±{self.Z_CLIP:g} robust SD, clipped "
                             f"(most extreme raw value {worst:.4g}; "
                             f"mean {float(centre[j]):.4g}, scale {float(scale[j]):.4g})")
            if ids is not None:
                bad = ids.to(rows.device)[missing | far][:5].tolist()
                parts.append(f"crystals {bad}{' ...' if n_miss + n_far > 5 else ''}")
            notes.append(f"{name}: " + ", ".join(parts))
        if notes:
            warnings.warn(f"ObsFeatureSpec ({tier} features" +
                          (", in the statistics sample" if ids is None else "") +
                          "): " + "; ".join(notes), RuntimeWarning, stacklevel=3)

    # ── raw channels ───────────────────────────────────────────────────

    def _raw_columns(self, meta: ObsInfo, names) -> dict[str, Tensor]:
        oid = meta.obs_id
        out: dict[str, Tensor] = {}
        need = set(names)

        I = sig = I_ref = None
        if self._store is not None and meta.I_obs is None:
            raise ValueError("ObsFeatureSpec over a PreparedStore needs batches from "
                             "PreparedStore.batch, which carry I_obs and bg")
        if {"signed_log_I", "i_over_sigma", "obs_scale", "obs_scale_over_sigma"} & need:
            I = (meta.I_obs.float() if meta.I_obs is not None
                 else self._I[oid.to(self._I.device)])
        if {"log_sigma", "i_over_sigma", "obs_scale_over_sigma"} & need:
            if meta.I_obs is None:
                sig = self._sigma[oid.to(self._sigma.device)]
            elif meta.sigma is not None:
                sig = meta.sigma.float().clamp(min=1e-6)
            else:
                sig = (meta.I_obs.float().abs() + meta.bg.float().clamp(min=0) + 1.0).sqrt().clamp(min=1e-6)
        if {"obs_scale", "obs_scale_over_sigma", "log_I_mean"} & need:
            # (n_hkl,) and module-resident; index on the meta's device, which
            # stays the host for the cached statistics sample
            I_ref = self._I_mean.to(meta.hkl_idx.device)[meta.hkl_idx]
            I = I.to(I_ref.device) if I is not None else I
            sig = sig.to(I_ref.device) if sig is not None else sig

        for k in need:
            if k == "s_sq":
                out[k] = meta.s_sq.float()
            elif k == "ewald_offset":
                out[k] = _or_zeros(meta.ewald_offset, meta)
            elif k == "fs":
                out[k] = _or_zeros(meta.fs, meta)
            elif k == "ss":
                out[k] = _or_zeros(meta.ss, meta)
            elif k in ("qx", "qy", "qz"):
                out[k] = (
                    meta.q_dir[:, "xyz".index(k[1])].float()
                    if meta.q_dir is not None else torch.zeros_like(meta.s_sq)
                )
            elif k == "beam_energy":
                out[k] = _or_zeros(meta.beam_energy, meta)
            elif k == "crystal_res":
                out[k] = _or_zeros(meta.crystal_res, meta)
            elif k == DISK_FEATURE:
                out[k] = _or_zeros(meta.n_pix, meta)
            elif k == "panel":
                out[k] = (
                    meta.panel_id.float() if meta.panel_id is not None
                    else torch.zeros_like(meta.s_sq)
                )
            elif k.startswith("phase_c"):
                out[k] = self._phase.to(meta.hkl_idx.device)[meta.hkl_idx, int(k[len("phase_c"):])]
            elif k == "signed_log_I":
                out[k] = torch.sign(I) * torch.log1p(I.abs())
            elif k == "log_sigma":
                out[k] = torch.log(sig)
            elif k == "i_over_sigma":
                out[k] = (I / sig).clamp(-50.0, 50.0)
            elif k == "log_bg":
                bg = meta.bg.float() if meta.I_obs is not None else self._bg[oid]
                out[k] = torch.log1p(bg.clamp(min=0.0))
            elif k == "obs_scale":
                out[k] = (I / I_ref).clamp(-20.0, 20.0)
            elif k == "obs_scale_over_sigma":
                out[k] = (I / sig).clamp(-50.0, 50.0) * (sig / I_ref).clamp(max=50.0)
            elif k == "log_I_mean":
                out[k] = I_ref.log()
            else:
                raise KeyError(f"unknown feature {k!r}")
        return out

    def _matrix(self, meta: ObsInfo, names: tuple[str, ...]) -> Tensor:
        cols = self._raw_columns(meta, names)
        idx = [self._stat_names.index(k) for k in names]
        x = torch.stack([cols[k] for k in names], dim=-1)
        return self._standardise(x, self._mean[idx], self._std[idx], self._const[idx])

    def _standardise(self, x: Tensor, centre: Tensor, scale: Tensor, const: Tensor) -> Tensor:
        """Robust z-score: missing reads as the centre, clipped to ``±Z_CLIP``."""
        z = (x - centre) / scale
        z = torch.nan_to_num(z, nan=0.0, posinf=self.Z_CLIP, neginf=-self.Z_CLIP)
        return z.clamp(-self.Z_CLIP, self.Z_CLIP).masked_fill(const, 0.0)

    # ── public ─────────────────────────────────────────────────────────

    @property
    def n_self(self) -> int:
        return len(self.self_features)

    @property
    def n_context(self) -> int:
        return len(self.context_features)

    @property
    def n_crystal(self) -> int:
        return len(self.crystal_features)

    #: the self features the fold transformer's geometry correction reads, in its order
    GEOMETRY = ("ewald_offset", "qx", "qy", "qz", "s_sq", "beam_energy")

    def geometry_columns(self) -> dict:
        """Columns of ``x_self`` holding the geometry, and their standardisation
        (:class:`~torchsx.nn.fold_transformer.FoldTransformerEncoder`'s ``geometry``)."""
        missing = [f for f in self.GEOMETRY if f not in self.self_features]
        if missing:
            raise ValueError(f"geometry correction needs the self features {missing}")
        stat = [self._stat_names.index(f) for f in self.GEOMETRY]
        return {"cols": [self.self_features.index(f) for f in self.GEOMETRY],
                "mean": self._mean[stat].clone(), "std": self._std[stat].clone()}

    def crystal_matrix(self) -> Tensor:
        """``(n_crystals, n_crystal)`` standardised per-crystal table."""
        return self._standardise(self._crys_raw, self._crys_mean, self._crys_std,
                                 self._crys_const)

    def build(self, meta: ObsInfo) -> tuple[Tensor, Tensor, Tensor]:
        """``meta`` (sliced or gathered) → ``(x_self, x_ctx, x_crys)``, all normalised.

        ``x_crys`` is the full ``(n_crystals, n_crystal)`` per-crystal table --
        indexed by ``crystal_id``, not by row -- so it is the same object for
        every slice, gather or chunk of the dataset.
        """
        if meta.obs_id is None:
            raise ValueError("ObsFeatureSpec.build needs ObsInfo.obs_id")
        x_ctx = self._matrix(meta, self.context_features)
        return self._matrix(meta, self.self_features), x_ctx, self.crystal_matrix()


@torch.no_grad()
def robust_stats(x: Tensor, q: float = 1e-3, rel_tol: float = 1e-6
                 ) -> tuple[Tensor, Tensor, Tensor]:
    """Per column of ``x`` (rows, columns): ``(centre, scale, const)``.

    Mean and standard deviation of the column winsorised at its ``q`` and
    ``1 - q`` quantiles.  On healthy data these are the ordinary mean and
    standard deviation; a handful of sentinel rows (a fraction below ``q``)
    move neither.  Where the column is too short for ``q`` to trim a row, it is
    winsorised at ``median ± 5 * 1.4826 MAD`` instead.  Non-finite entries are
    missing and ignored.  ``const`` marks a column whose spread is at most
    ``rel_tol`` of ``spread + |centre| + 1`` (or which has fewer than two finite
    values); its scale is set to 1.
    """
    x = x.float()
    k = x.shape[1] if x.ndim == 2 else 0
    centre, scale = torch.zeros(k), torch.ones(k)
    const = torch.ones(k, dtype=torch.bool)
    for j in range(k):
        v = x[:, j]
        v = v[torch.isfinite(v)]
        n = int(v.numel())
        if n < 2:
            if n:
                centre[j] = v[0]
            continue
        s = v.sort().values
        cut = int(q * (n - 1))
        lo, hi = s[cut], s[(n - 1) - cut]
        if cut == 0:                    # too few rows for the quantiles to trim any
            med = s[(n - 1) // 2]
            mad = 1.4826 * (v - med).abs().median()
            if mad > 0:
                lo, hi = torch.maximum(lo, med - 5.0 * mad), torch.minimum(hi, med + 5.0 * mad)
        w = v.clamp(lo, hi)
        mean, spread = w.mean(), w.std()
        centre[j] = mean
        if spread > rel_tol * (spread + mean.abs() + 1.0):
            scale[j] = spread.clamp(min=1e-6)
            const[j] = False
    return centre, scale, const


def _or_zeros(t: Tensor | None, meta: ObsInfo) -> Tensor:
    return t.float() if t is not None else torch.zeros_like(meta.s_sq)
