"""Effective detector gain from a clipped least-squares background (DIALS stills).

DIALS fits each shoebox's background with a least-squares plane after one
symmetric cut ``|pixel − plane| > cut·√c`` in raw ADU (``c`` the plane at the
centre, ``cut = 4``), with gain 1.  If a background pixel is ~ N(plane, s²) in
ADU, the cut sits at ``t = cut·√c / s`` and two per-reflection statistics
measure ``s²`` at the reflection's own background level ``c``:

* the rejected fraction ``1 − n_used/n_all ≈ erfc(t/√2)``;
* the plane residual ``mse·N/(N − 3) ≈ s²·v(t)``, where ``v(t)`` is the variance
  ratio of a standard normal truncated to ``[−t, t]``.

Both recover a known gain to 2–3 % on simulated Poisson pixels.  On real data
the pixel variance is not linear in ``c``: flat-field and structure add a term
in ``c²``, and the split of ``s²(c)`` into Poisson gain and structure is not
identifiable from these statistics.  What is identified is ``s²`` itself at the
operating point, so the calibration returns the **effective gain**
``g_eff(c) = s²(c)/c`` per reflection: counts divided by it have a Poisson
variance equal to the measured background variance at that level.  The curve
``s²(c) = r + g·c + κ·c²`` (non-negative least squares on binned estimates, the
geometric mean of the two routes) is fitted per (source file, panel), with the
file's panels pooled, and then all files pooled, as fallbacks.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

N_BINS = 10
MIN_PER_BIN = 200
MIN_LEVEL = 0.5     # ADU/px: the level has to be resolvable from zero
MIN_USED = 10       # DIALS's own minimum of background pixels


def _v_trunc(t: np.ndarray) -> np.ndarray:
    from scipy.stats import norm
    p = 2 * norm.cdf(t) - 1
    return 1 - 2 * t * norm.pdf(t) / p


def _s2_rejection(f: float, c: float, cut: float) -> float:
    from scipy.special import erfcinv
    t = math.sqrt(2) * float(erfcinv(min(max(f, 1e-6), 1 - 1e-6)))
    return (cut * cut * c) / (t * t)


def _s2_mse(m: float, c: float, cut: float) -> float:
    from scipy.optimize import brentq
    T = cut * math.sqrt(c)
    f = lambda s2: s2 * float(_v_trunc(np.array(T / math.sqrt(s2)))) - m  # noqa: E731
    lo, hi = m, max(m, 1.0) * 1e4
    return brentq(f, lo, hi) if f(lo) < 0 < f(hi) else float("nan")


def _fit(c, f, m, cut):
    """Binned s² by both routes, then non-negative ``r + g·c + κ·c²``; None if too few bins."""
    from scipy.optimize import nnls
    edges = np.quantile(c, np.linspace(0, 1, N_BINS + 1))
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (c >= lo) & (c <= hi)
        if sel.sum() < MIN_PER_BIN:
            continue
        cb = float(c[sel].mean())
        a, b = _s2_rejection(float(f[sel].mean()), cb, cut), _s2_mse(float(m[sel].mean()), cb, cut)
        s2 = math.sqrt(a * b) if math.isfinite(b) else a
        rows.append((cb, s2, int(sel.sum())))
    if len(rows) < 4:
        return None
    x, y, w = (np.array(v, dtype=float) for v in zip(*rows))
    A = np.stack([np.ones_like(x), x, x * x], axis=1) * np.sqrt(w)[:, None]
    (r, g, k), _ = nnls(A, y * np.sqrt(w))
    return {"r": float(r), "g": float(g), "k": float(k), "c_lo": float(x.min()),
            "c_hi": float(x.max()), "n": int(w.sum())}


def effective_gain(
    table: dict,
    names: list[str],
    file_idx: np.ndarray,
    panel: np.ndarray,
    c: np.ndarray,
) -> np.ndarray:
    """``g_eff = s²(c)/c`` per reflection from a calibration table.

    ``names[file_idx]`` and ``panel`` pick the curve ``"<file>:<panel>"``, else
    the file's pooled ``"<file>:*"``, else the global ``"*:*"``.  ``c`` is
    clamped to the fitted range of the curve used.
    """
    curves = table["curves"]
    keys = list(curves)
    index = {k: i for i, k in enumerate(keys)}
    params = np.array([[curves[k][x] for x in ("r", "g", "k", "c_lo", "c_hi")] for k in keys])
    group = file_idx.astype(np.int64) * 4096 + panel.astype(np.int64)
    uniq, inv = np.unique(group, return_inverse=True)
    choice = np.empty(uniq.size, dtype=np.int64)
    for j, gkey in enumerate(uniq):
        name, p_ = names[int(gkey // 4096)], int(gkey % 4096)
        choice[j] = index.get(f"{name}:{p_}", index.get(f"{name}:*", index["*:*"]))
    P = params[choice[inv]]
    x = np.clip(c, P[:, 3], P[:, 4])
    return (P[:, 0] + P[:, 1] * x + P[:, 2] * x * x) / x


def fit_background_gain_table(
    c: np.ndarray,
    mse: np.ndarray,
    used: np.ndarray,
    total: np.ndarray,
    names: list[str],
    file_idx: np.ndarray,
    panel: np.ndarray,
    *,
    cut: float = 4.0,
) -> dict:
    """Fit a background-gain calibration table directly from observation arrays.

    Used by both in-memory :func:`calibrate_background_gain` and out-of-core
    :class:`~torchsx.merging.prepare_store.StoreBuilder`.
    """
    c = np.asarray(c, dtype=np.float64)
    mse = np.asarray(mse, dtype=np.float64)
    used = np.asarray(used, dtype=np.float64)
    total = np.asarray(total, dtype=np.float64)
    file_idx = np.asarray(file_idx, dtype=np.int64)
    panel = np.asarray(panel, dtype=np.int64)

    f = 1.0 - used / np.maximum(total, 1.0)
    m = mse * used / np.maximum(used - 3.0, 1.0)
    good = (c > MIN_LEVEL) & (used >= MIN_USED) & np.isfinite(m) & (m > 0) & (total > 0)

    curves, pooled = {}, 0
    group = file_idx * 4096 + panel
    order = np.argsort(group[good], kind="stable")
    rows_good = np.flatnonzero(good)[order]
    g_sorted = group[rows_good]
    starts = np.flatnonzero(np.r_[True, g_sorted[1:] != g_sorted[:-1]])
    for s, e in zip(starts, np.r_[starts[1:], g_sorted.size]):
        rows = rows_good[s:e]
        fit = _fit(c[rows], f[rows], m[rows], cut) if rows.size >= N_BINS * MIN_PER_BIN else None
        if fit is None:
            pooled += 1
            continue
        gkey = int(g_sorted[s])
        curves[f"{names[gkey // 4096]}:{gkey % 4096}"] = fit
    for i, name in enumerate(names):
        rows = np.flatnonzero(good & (file_idx == i))
        fit = _fit(c[rows], f[rows], m[rows], cut) if rows.size >= N_BINS * MIN_PER_BIN else None
        if fit:
            curves[f"{name}:*"] = fit
    fit = _fit(c[good], f[good], m[good], cut) if good.sum() >= N_BINS * MIN_PER_BIN else None
    if fit is None:
        raise ValueError("Background gain calibration unavailable: too few background "
                         f"statistics ({int(good.sum())} usable reflections)")
    curves["*:*"] = fit
    table = {"method": "clipped_plane_background", "cut": cut, "curves": curves}
    sample_n = min(len(c), 1_000_000)
    if sample_n > 0:
        rng = np.random.default_rng(0)
        sel = rng.choice(len(c), size=sample_n, replace=False) if len(c) > sample_n else slice(None)
        g_sample = effective_gain(table, names, file_idx[sel], panel[sel],
                                  np.where(c[sel] > MIN_LEVEL, c[sel], MIN_LEVEL))
        q = [float(x) for x in np.quantile(g_sample, [0.1, 0.5, 0.9])]
    else:
        q = []
    table["summary"] = {
        "groups": sum(1 for k in curves if not k.endswith(":*")),
        "groups_pooled": pooled,
        "g_eff_quantiles": q,
    }
    return table


def _source_groups(core) -> tuple[list[str], np.ndarray, np.ndarray]:
    """``(file names, per-observation file index, per-observation panel)``."""
    img_meta = (core.metadata or {}).get("image") or {}
    src = img_meta.get("source_file") or img_meta.get("filename")
    if src is None:
        names_per_image = ["*"] * core.n_images
    else:
        names_per_image = [Path(p).name for p in src]
    names = sorted(set(names_per_image))
    lookup = {n: i for i, n in enumerate(names)}
    per_image = np.array([lookup[n] for n in names_per_image], dtype=np.int64)
    image = core.broadcast("image_id", "crystal", "obs").long().numpy()
    return names, per_image[image], core.levels["obs"]["panel_id"].long().numpy()


def calibrate_background_gain(core, *, cut: float = 4.0) -> tuple[torch.Tensor, dict]:
    """Per-observation effective gain (ADU per effective photon) and its table."""
    obs = core.levels["obs"]
    c = obs["background"].double().numpy()
    mse = obs["bg_mse_px"].double().numpy()
    used = obs["n_bg_px"].double().numpy()
    total = obs["n_bg_all_px"].double().numpy()
    names, file_idx, panel = _source_groups(core)
    table = fit_background_gain_table(c, mse, used, total, names, file_idx, panel, cut=cut)
    gain = apply_background_gain(table, core)
    return gain, table


def apply_background_gain(table: dict, core) -> torch.Tensor:
    """A calibration table (fitted here or recorded in a checkpoint) applied to ``core``."""
    c = core.levels["obs"]["background"].double().numpy()
    names, file_idx, panel = _source_groups(core)
    return torch.from_numpy(effective_gain(
        table, names, file_idx, panel, np.where(c > MIN_LEVEL, c, MIN_LEVEL)
    )).float()
