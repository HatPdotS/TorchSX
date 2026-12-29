"""Detector-space shadow and dead-patch precleaning filter.

An unmasked beamstop shadow, beamstop arm, module border, or dead ASIC
produces a localised patch of observations whose true Bragg signal is zero
(or systematically negative where the background annulus sees scatter outside
the shadow).  When a low-resolution reflection lands mostly inside such a
patch and partly on clean panels, its observations become strongly bimodal;
under a heavy-tailed scatter model the posterior can collapse to the
noise-floor mode (``F ~ 1``) with an overconfident uncertainty.

This module detects shadowed/dead ``(panel_id, fs, ss)`` tiles during
observation preparation by comparing each tile's non-positive intensity
fraction ``P(I <= 0)`` against the leave-one-out baseline of the same
resolution shell across the rest of the detector.  Because the detector test
uses only the sign of ``I`` (scale-invariant, gain-independent), the
streaming accumulator produces identical results in memory
(:func:`~torchsx.merging.observations.prepare_observations`) and out of core
(:class:`~torchsx.merging.prepare_store.StoreBuilder`).

False-positive guards for healthy detectors:
* Weak resolution shells (``p_shell > max_shell_neg_frac``) are never tested.
* Sparse tiles (``count < min_tile_obs``) and poorly covered shells
  (``< min_shell_tiles`` populated tiles, or a tile carrying more than
  ``max_tile_shell_frac`` of its shell) are skipped.
* Flagging requires BOTH an extreme effect size (the tile approaches the
  zero-signal coin-flip floor ``p_tile >= min_tile_neg_frac``, jumps at least
  ``min_neg_excess`` above its shell, and loses at least
  ``1 - max_signal_survival`` of the shell's positive-signal excess) AND
  Bonferroni-grade significance (one-sided binomial ``z >= min_z``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

#: Coordinate bias and bit widths for packing ``(panel, tile_fs, tile_ss, shell)``
#: into a single signed int64 key (56 bits total, supporting tile coordinates in
#: ``[-65536, 65535]``, panel IDs in ``[0, 65535]``, and up to 64 shells).
_TILE_BIAS = 1 << 16
_TILE_BITS = 17
_TILE_MASK = (1 << _TILE_BITS) - 1
_SHELL_BITS = 6
_SHELL_MASK = (1 << _SHELL_BITS) - 1
_MAX_PANELS = 1 << 16
_MAX_SHELLS = 1 << _SHELL_BITS


def _pack_tile(pid: np.ndarray, tf: np.ndarray, ts: np.ndarray) -> np.ndarray:
    return (((pid << _TILE_BITS) | (tf + _TILE_BIAS)) << _TILE_BITS) | (ts + _TILE_BIAS)


def _unpack_tile(tile_key: int) -> tuple[int, int, int]:
    ts = int(tile_key & _TILE_MASK) - _TILE_BIAS
    tile_key >>= _TILE_BITS
    tf = int(tile_key & _TILE_MASK) - _TILE_BIAS
    pid = int(tile_key >> _TILE_BITS)
    return pid, tf, ts


def shell_edges_from_hkl(
    d_spacing: Tensor | np.ndarray,
    weights: Tensor | np.ndarray,
    n_shells: int = 30,
) -> np.ndarray:
    """Equal-observation-count ``s^2 = 1 / d^2`` bin edges from per-HKL ``(d, count)``.

    Deterministic and layout-independent: identical for in-memory and
    out-of-core preparation.
    """
    n_shells = max(1, min(int(n_shells), _MAX_SHELLS))
    d = np.asarray(d_spacing.detach().cpu().numpy() if torch.is_tensor(d_spacing) else d_spacing,
                   dtype=np.float64)
    w = np.asarray(weights.detach().cpu().numpy() if torch.is_tensor(weights) else weights,
                   dtype=np.float64)
    ok = np.isfinite(d) & (d > 0) & np.isfinite(w) & (w > 0)
    if not ok.any():
        return np.array([0.0, np.inf], dtype=np.float64)
    s2 = 1.0 / (d[ok] ** 2)
    w = w[ok]
    order = np.argsort(s2, kind="mergesort")
    s2 = s2[order]
    cdf = np.cumsum(w[order])
    total = float(cdf[-1])
    if total <= 0 or s2[0] == s2[-1]:
        return np.array([s2[0] - 1e-12, s2[-1] + 1e-12], dtype=np.float64)
    targets = np.linspace(0.0, total, n_shells + 1)[1:-1]
    idx = np.searchsorted(cdf, targets, side="left").clip(0, len(s2) - 1)
    edges = np.concatenate([[s2[0] - 1e-12], s2[idx], [s2[-1] + 1e-12]])
    # Deduplicate identical edges when many observations share one d-spacing.
    edges = np.unique(edges)
    if len(edges) < 2:
        edges = np.array([s2[0] - 1e-12, s2[-1] + 1e-12], dtype=np.float64)
    return edges


@dataclass(frozen=True)
class DetectorShadowMask:
    """Flagged ``(panel_id, tile_fs, tile_ss)`` tiles to exclude in precleaning."""

    tile_px: int
    bad_tiles: frozenset[tuple[int, int, int]]
    n_obs_total: int
    n_obs_flagged: int
    n_tiles_evaluated: int
    _bad_keys: np.ndarray

    @classmethod
    def empty(cls, tile_px: int = 8, n_obs_total: int = 0) -> "DetectorShadowMask":
        return cls(
            tile_px=int(tile_px),
            bad_tiles=frozenset(),
            n_obs_total=int(n_obs_total),
            n_obs_flagged=0,
            n_tiles_evaluated=0,
            _bad_keys=np.empty(0, dtype=np.int64),
        )

    @property
    def is_empty(self) -> bool:
        return len(self.bad_tiles) == 0

    @property
    def panels_flagged(self) -> tuple[int, ...]:
        return tuple(sorted({p for p, _, _ in self.bad_tiles}))

    def keep(
        self,
        panel_id: Tensor | np.ndarray | None,
        fs: Tensor | np.ndarray | None,
        ss: Tensor | np.ndarray | None,
    ) -> Tensor:
        """Boolean tensor (CPU) of observations that do NOT land in a flagged tile."""
        if fs is None or ss is None:
            raise ValueError("DetectorShadowMask.keep requires fs and ss")
        n = int(fs.numel() if torch.is_tensor(fs) else len(fs))
        if self.is_empty or n == 0:
            return torch.ones(n, dtype=torch.bool)
        fs_np = np.asarray(fs.detach().cpu().numpy() if torch.is_tensor(fs) else fs, dtype=np.float64)
        ss_np = np.asarray(ss.detach().cpu().numpy() if torch.is_tensor(ss) else ss, dtype=np.float64)
        if panel_id is None:
            pid_np = np.zeros(n, dtype=np.int64)
        else:
            pid_np = np.asarray(panel_id.detach().cpu().numpy() if torch.is_tensor(panel_id) else panel_id,
                                dtype=np.int64)
        finite = np.isfinite(fs_np) & np.isfinite(ss_np) & (pid_np >= 0) & (pid_np < _MAX_PANELS)
        keep_np = np.ones(n, dtype=bool)
        if not finite.any():
            return torch.from_numpy(keep_np)
        tf = np.floor(fs_np[finite] / self.tile_px).astype(np.int64)
        ts = np.floor(ss_np[finite] / self.tile_px).astype(np.int64)
        in_bounds = (tf >= -_TILE_BIAS) & (tf < _TILE_BIAS) & (ts >= -_TILE_BIAS) & (ts < _TILE_BIAS)
        if not in_bounds.any():
            return torch.from_numpy(keep_np)
        idx_valid = np.nonzero(finite)[0][in_bounds]
        keys = _pack_tile(pid_np[idx_valid], tf[in_bounds], ts[in_bounds])
        pos = np.searchsorted(self._bad_keys, keys)
        hit = (pos < len(self._bad_keys)) & (self._bad_keys[np.minimum(pos, len(self._bad_keys) - 1)] == keys)
        keep_np[idx_valid[hit]] = False
        return torch.from_numpy(keep_np)

    def summary(self) -> str:
        pct = 100.0 * self.n_obs_flagged / max(self.n_obs_total, 1)
        panels = list(self.panels_flagged)
        return (
            f"detector shadow filter: removed {self.n_obs_flagged:,}/{self.n_obs_total:,} "
            f"observations ({pct:.3f}%) in {len(self.bad_tiles):,} {self.tile_px}x{self.tile_px} px "
            f"tiles on panels {panels}"
        )


class DetectorShadowAccumulator:
    """Streaming per-tile / per-shell counter for :class:`DetectorShadowMask`."""

    def __init__(self, shell_edges: np.ndarray, *, tile_px: int = 8) -> None:
        if tile_px < 1:
            raise ValueError(f"tile_px must be >= 1, got {tile_px}")
        self.tile_px = int(tile_px)
        self.edges = np.asarray(shell_edges, dtype=np.float64)
        self.n_shells = max(1, len(self.edges) - 1)
        if self.n_shells > _MAX_SHELLS:
            raise ValueError(f"at most {_MAX_SHELLS} shells supported, got {self.n_shells}")
        self._keys = np.empty(0, dtype=np.int64)
        self._cnt = np.empty(0, dtype=np.int64)
        self._le0 = np.empty(0, dtype=np.int64)
        self.n_obs_total = 0

    def add(
        self,
        I: Tensor | np.ndarray,
        d_spacing: Tensor | np.ndarray,
        panel_id: Tensor | np.ndarray | None,
        fs: Tensor | np.ndarray | None,
        ss: Tensor | np.ndarray | None,
    ) -> None:
        """Accumulate one block of valid observations."""
        if fs is None or ss is None:
            return
        I_np = np.asarray(I.detach().cpu().numpy() if torch.is_tensor(I) else I, dtype=np.float64)
        n = len(I_np)
        if n == 0:
            return
        self.n_obs_total += n
        d_np = np.asarray(d_spacing.detach().cpu().numpy() if torch.is_tensor(d_spacing) else d_spacing,
                          dtype=np.float64)
        fs_np = np.asarray(fs.detach().cpu().numpy() if torch.is_tensor(fs) else fs, dtype=np.float64)
        ss_np = np.asarray(ss.detach().cpu().numpy() if torch.is_tensor(ss) else ss, dtype=np.float64)
        if panel_id is None:
            pid_np = np.zeros(n, dtype=np.int64)
        else:
            pid_np = np.asarray(panel_id.detach().cpu().numpy() if torch.is_tensor(panel_id) else panel_id,
                                dtype=np.int64)
        ok = (
            np.isfinite(I_np) & np.isfinite(d_np) & (d_np > 0)
            & np.isfinite(fs_np) & np.isfinite(ss_np)
            & (pid_np >= 0) & (pid_np < _MAX_PANELS)
        )
        if not ok.any():
            return
        tf = np.floor(fs_np[ok] / self.tile_px).astype(np.int64)
        ts = np.floor(ss_np[ok] / self.tile_px).astype(np.int64)
        in_bounds = (tf >= -_TILE_BIAS) & (tf < _TILE_BIAS) & (ts >= -_TILE_BIAS) & (ts < _TILE_BIAS)
        if not in_bounds.any():
            return
        I_ok = I_np[ok][in_bounds]
        d_ok = d_np[ok][in_bounds]
        pid_ok = pid_np[ok][in_bounds]
        tf_ok = tf[in_bounds]
        ts_ok = ts[in_bounds]

        s2 = 1.0 / (d_ok ** 2)
        sh = np.clip(np.searchsorted(self.edges, s2, side="right") - 1, 0, self.n_shells - 1).astype(np.int64)
        packed = (_pack_tile(pid_ok, tf_ok, ts_ok) << _SHELL_BITS) | sh

        ukeys, inv = np.unique(packed, return_inverse=True)
        cnt = np.bincount(inv, minlength=len(ukeys)).astype(np.int64)
        le0 = np.bincount(inv, weights=(I_ok <= 0.0), minlength=len(ukeys)).astype(np.int64)
        self._merge(ukeys, cnt, le0)

    def _merge(self, ukeys: np.ndarray, cnt: np.ndarray, le0: np.ndarray) -> None:
        if len(self._keys) == 0:
            self._keys, self._cnt, self._le0 = ukeys, cnt, le0
            return
        merged = np.union1d(self._keys, ukeys)
        new_cnt = np.zeros(len(merged), dtype=np.int64)
        new_le0 = np.zeros(len(merged), dtype=np.int64)
        i_old = np.searchsorted(merged, self._keys)
        new_cnt[i_old] += self._cnt
        new_le0[i_old] += self._le0
        i_new = np.searchsorted(merged, ukeys)
        new_cnt[i_new] += cnt
        new_le0[i_new] += le0
        self._keys, self._cnt, self._le0 = merged, new_cnt, new_le0

    def finalize(
        self,
        *,
        min_tile_obs: int = 50,
        min_shell_tiles: int = 8,
        min_shell_tile_obs: int = 10,
        max_tile_shell_frac: float = 0.25,
        max_shell_neg_frac: float = 0.35,
        min_tile_neg_frac: float = 0.45,
        min_neg_excess: float = 0.15,
        max_signal_survival: float = 0.25,
        min_z: float = 6.0,
    ) -> DetectorShadowMask:
        """Identify shadowed/dead tiles from the accumulated counts."""
        if len(self._keys) == 0:
            return DetectorShadowMask.empty(self.tile_px, self.n_obs_total)

        tile_keys = self._keys >> _SHELL_BITS
        shells = self._keys & _SHELL_MASK

        # Per-shell totals across the detector.
        sh_cnt = np.bincount(shells, weights=self._cnt, minlength=self.n_shells).astype(np.float64)
        sh_le0 = np.bincount(shells, weights=self._le0, minlength=self.n_shells).astype(np.float64)

        # Count distinct populated tiles per shell (tiles with >= min_shell_tile_obs in that shell).
        # Group by unique tile first.
        u_tiles, t_inv = np.unique(tile_keys, return_inverse=True)
        n_tiles = len(u_tiles)
        tile_cnt = np.bincount(t_inv, weights=self._cnt, minlength=n_tiles).astype(np.int64)
        tile_le0 = np.bincount(t_inv, weights=self._le0, minlength=n_tiles).astype(np.int64)

        # Number of distinct populated tiles contributing to each shell.
        sh_n_tiles = np.bincount(
            shells,
            weights=(tile_cnt[t_inv] >= min_shell_tile_obs),
            minlength=self.n_shells,
        )

        # Leave-one-out shell baseline for each (tile, shell) entry.
        other_cnt = np.maximum(sh_cnt[shells] - self._cnt, 0.0)
        other_le0 = np.maximum(sh_le0[shells] - self._le0, 0.0)
        p_other = np.where(other_cnt > 0, other_le0 / np.maximum(other_cnt, 1.0), 0.5)

        # Aggregate expected non-positive count and shell-coverage metrics per tile.
        exp_le0 = np.bincount(t_inv, weights=self._cnt * p_other, minlength=n_tiles)
        well_covered = (sh_n_tiles[shells] >= min_shell_tiles) & (
            self._cnt <= max_tile_shell_frac * np.maximum(sh_cnt[shells], 1.0)
        )
        cov_cnt = np.bincount(t_inv, weights=np.where(well_covered, self._cnt, 0), minlength=n_tiles)

        cnt_f = np.maximum(tile_cnt.astype(np.float64), 1.0)
        p_tile = tile_le0 / cnt_f
        p_exp = exp_le0 / cnt_f
        cov_frac = cov_cnt / cnt_f

        se = np.sqrt(np.maximum(p_exp * (1.0 - p_exp), 1e-9) / cnt_f)
        z = (p_tile - p_exp) / se
        signal_survival = (0.5 - p_tile) / np.maximum(0.5 - p_exp, 1e-6)

        eligible = (
            (tile_cnt >= min_tile_obs)
            & (cov_frac >= 0.5)
            & (p_exp <= max_shell_neg_frac)
        )
        bad = (
            eligible
            & (p_tile >= min_tile_neg_frac)
            & ((p_tile - p_exp) >= min_neg_excess)
            & (signal_survival <= max_signal_survival)
            & (z >= min_z)
        )

        bad_keys = np.sort(u_tiles[bad])
        bad_tiles = frozenset(_unpack_tile(int(k)) for k in bad_keys)
        n_flagged = int(tile_cnt[bad].sum())
        return DetectorShadowMask(
            tile_px=self.tile_px,
            bad_tiles=bad_tiles,
            n_obs_total=self.n_obs_total,
            n_obs_flagged=n_flagged,
            n_tiles_evaluated=int(eligible.sum()),
            _bad_keys=bad_keys,
        )


def resolve_detector_shadow_filter(setting: bool | str, spec) -> bool:
    """Resolve ``MergeConfig.detector_shadow_filter`` against the data source.

    ``"auto"`` enables shadow filtering for CrystFEL inputs
    (``spec.producer == "crystfel"``), where unmasked beamstop shadows and
    module borders are not flagged during ring integration, and leaves it off
    for other sources (such as probixi, which handles detector masking
    natively).  An explicit ``True`` or ``False`` overrides the source default.
    """
    if isinstance(setting, bool):
        return setting
    if setting == "auto":
        return bool(spec is not None and getattr(spec, "producer", None) == "crystfel")
    raise ValueError(
        f"detector_shadow_filter must be 'auto', True, or False, got {setting!r}"
    )


def detect_detector_shadows(
    I: Tensor | np.ndarray,
    d_spacing: Tensor | np.ndarray,
    panel_id: Tensor | np.ndarray | None,
    fs: Tensor | np.ndarray | None,
    ss: Tensor | np.ndarray | None,
    *,
    shell_edges: np.ndarray | None = None,
    n_shells: int = 30,
    tile_px: int = 8,
    **kwargs,
) -> DetectorShadowMask:
    """One-shot in-memory shadow detector matching :class:`DetectorShadowAccumulator`."""
    if fs is None or ss is None:
        n = int(I.numel() if torch.is_tensor(I) else len(I))
        return DetectorShadowMask.empty(tile_px=tile_px, n_obs_total=n)
    if shell_edges is None:
        d_np = np.asarray(d_spacing.detach().cpu().numpy() if torch.is_tensor(d_spacing) else d_spacing,
                          dtype=np.float64)
        shell_edges = shell_edges_from_hkl(d_np, np.ones_like(d_np), n_shells=n_shells)
    acc = DetectorShadowAccumulator(shell_edges, tile_px=tile_px)
    acc.add(I, d_spacing, panel_id, fs, ss)
    return acc.finalize(**kwargs)
