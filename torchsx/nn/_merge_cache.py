"""Per-crystal prediction cache for multi-pass and split-half posterior merges.

During ``AmortizedTrainer._merge`` the model weights are frozen, yet the
locating passes (default ``(8.0, 1.0, 0.125)``) plus the final accumulation
pass — and ``merge_products``'s full + two half-datasets — otherwise re-read
the observation store and re-run ``FoldTransformerEncoder`` up to 8 times per
crystal.

Because ``ObsFeatureSpec.build`` uses fixed full-dataset statistics and
``FoldTransformerEncoder`` attends strictly within each crystal, the raw
(unanchored) predictions ``(log_K, log_e_s, mix)`` of each crystal are
independent of which batch or half-dataset the crystal appears in.  This module
stores those raw predictions alongside the minimal observation columns needed
by ``PosteriorMergeTarget.accumulate``, ``AmortizedScale._anchor``,
``DetectorNoise``, ``ProbixiNoise`` and ``Tether.readout``:

    [raw_log_K, log_e_s, n_ph, bg, hkl_idx (i32), (panel_id i32), (bg_var_coef),
     (err_a, err_b), mix_cols...]

Small datasets stay in host RAM (zero disk I/O); large datasets (above
``ram_budget_bytes``, default 1.5 GiB) spill automatically to an unlinked
temporary file on node-local ``/scratch/$USER`` (or ``TMPDIR``), read back in
parallel with ``os.preadv`` so host RAM stays bounded even at 100M+ observations.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import tempfile
import threading

import numpy as np
import torch
from torch import Tensor

from torchsx.merging.observations import ObsInfo
from torchsx.merging.scatter.mixture import PredictedMixtureScatter
from torchsx.nn.heads import ScalePrediction

__all__ = ["MergePredictionCache", "can_cache_merge"]

#: Default host-RAM cap before spilling to a node-local temporary file (1.5 GiB).
DEFAULT_RAM_BUDGET_MB = 1536
#: Parallel range-read threads for disk-backed half-dataset replay.
_READ_THREADS = 8
_POOL: ThreadPoolExecutor | None = None
_POOL_LOCK = threading.Lock()


def _io_pool() -> ThreadPoolExecutor:
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            _POOL = ThreadPoolExecutor(max_workers=_READ_THREADS,
                                       thread_name_prefix="torchsx-mcache")
        return _POOL


def _scratch_dir() -> str | None:
    """Fastest writable directory for spilled merge caches (node-local /scratch first)."""
    user = os.environ.get("USER") or os.environ.get("LOGNAME")
    candidates: list[Path] = []
    if user:
        candidates.append(Path("/scratch") / user)
    tmpdir = os.environ.get("TMPDIR")
    if tmpdir:
        candidates.append(Path(tmpdir))
    for d in candidates:
        try:
            if d.is_dir() and os.access(d, os.W_OK):
                return str(d)
        except OSError:
            continue
    return None


def _pread_into(fd: int, buf: memoryview, offset: int) -> None:
    while len(buf):
        n = os.preadv(fd, [buf], offset)
        if n <= 0:
            raise EOFError(f"merge cache short read at byte {offset}")
        buf = buf[n:]
        offset += n


def _pwrite_all(fd: int, buf: memoryview, offset: int) -> None:
    while len(buf):
        n = os.pwritev(fd, [buf], offset)
        if n <= 0:
            raise OSError(f"merge cache short write at byte {offset}")
        buf = buf[n:]
        offset += n


def can_cache_merge(scale) -> bool:
    """True when ``scale`` is an ``AmortizedScale`` with a ``PredictedMixtureScatter``."""
    from torchsx.merging.scale.amortized import AmortizedScale

    return (
        isinstance(scale, AmortizedScale)
        and isinstance(getattr(scale, "scatter", None), PredictedMixtureScatter)
    )


def _merge_runs(starts: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coalesce adjacent crystal spans ``[starts[i], starts[i] + counts[i])``."""
    keep = counts > 0
    if not np.any(keep):
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    s = starts[keep]
    e = s + counts[keep]
    if s.size == 1:
        return s, e
    brk = np.flatnonzero(s[1:] != e[:-1]) + 1
    run_s = s[np.concatenate([[0], brk])]
    run_e = e[np.concatenate([brk - 1, [e.size - 1]])]
    return run_s, run_e


class MergePredictionCache:
    """Crystal-indexed cache of raw frozen predictions and minimal observation columns."""

    def __init__(
        self,
        n_crystals_total: int,
        n_obs_capacity: int,
        n_components: int,
        *,
        fixed_gaussian: bool,
        has_panel: bool,
        has_bg_var_coef: bool = False,
        has_obs_noise: bool = False,
        ram_budget_bytes: int | None = None,
    ) -> None:
        self.n_crystals_total = int(n_crystals_total)
        self.n_obs_capacity = int(n_obs_capacity)
        self.n_components = int(n_components)
        self.fixed_gaussian = bool(fixed_gaussian)
        self.has_panel = bool(has_panel)
        self.has_bg_var_coef = bool(has_bg_var_coef)
        self.has_obs_noise = bool(has_obs_noise)

        # Layout (all 4-byte columns in a float32/int32 matrix of width W):
        # 0: raw_log_K (f32), 1: log_e_s (f32), 2: n_ph (f32), 3: bg (f32),
        # 4: hkl_idx (i32), [panel_id (i32)], [bg_var_coef (f32)],
        # [obs_noise: err_a, err_b (f32)], mix_start..width: mix (f32)
        col = 5
        if self.has_panel:
            self._col_panel = col
            col += 1
        else:
            self._col_panel = -1
        if self.has_bg_var_coef:
            self._col_bg_var_coef = col
            col += 1
        else:
            self._col_bg_var_coef = -1
        if self.has_obs_noise:
            self._col_obs_noise = col
            col += 2
        else:
            self._col_obs_noise = -1
        self._col_mix = col
        self._mix_stored = 4 * self.n_components if self.fixed_gaussian else 5 * self.n_components
        self.width = self._col_mix + self._mix_stored
        self.row_bytes = 4 * self.width

        if ram_budget_bytes is None:
            mb = int(os.environ.get("TORCHSX_MERGE_CACHE_RAM_MB", str(DEFAULT_RAM_BUDGET_MB)))
            ram_budget_bytes = max(0, mb) * (1 << 20)
        self.total_bytes = self.n_obs_capacity * self.row_bytes
        self.on_disk = self.total_bytes > ram_budget_bytes and self.n_obs_capacity > 0

        self._slot_start = np.full(self.n_crystals_total, -1, dtype=np.int64)
        self._slot_count = np.zeros(self.n_crystals_total, dtype=np.int64)
        self._written = 0
        self._closed = False

        self._ram: np.ndarray | None = None
        self._file = None
        self._fd = -1
        self._read_buf: np.ndarray | None = None

        if self.on_disk:
            self._file = tempfile.TemporaryFile(dir=_scratch_dir(), prefix="torchsx-mcache-")
            self._fd = self._file.fileno()
        else:
            self._ram = np.empty((self.n_obs_capacity, self.width), dtype=np.float32)

    @property
    def backend(self) -> str:
        return "disk" if self.on_disk else "ram"

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._ram = None
        self._read_buf = None
        if self._file is not None:
            try:
                self._file.close()
            finally:
                self._file = None
                self._fd = -1

    def __enter__(self) -> "MergePredictionCache":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def append_batch(
        self,
        crystal_sel: Tensor,
        crystal_counts: Tensor,
        pred_raw: ScalePrediction,
        n_ph: Tensor,
        bg: Tensor,
        meta: ObsInfo,
    ) -> None:
        """Append one crystal-contiguous batch of raw predictions to the cache."""
        n = int(n_ph.numel())
        if n == 0:
            c_np = crystal_sel.detach().cpu().numpy().astype(np.int64, copy=False)
            self._slot_start[c_np] = self._written
            self._slot_count[c_np] = 0
            return
        if self._written + n > self.n_obs_capacity:
            raise ValueError(
                f"MergePredictionCache overflow: {self._written + n} > {self.n_obs_capacity}"
            )

        dev = n_ph.device
        packed = torch.empty((n, self.width), device=dev, dtype=torch.float32)
        packed[:, 0] = pred_raw.log_K.detach().float()
        packed[:, 1] = pred_raw.log_e_s.detach().float()
        packed[:, 2] = n_ph.detach().float()
        packed[:, 3] = bg.detach().float()
        packed_i32 = packed.view(torch.int32)
        packed_i32[:, 4] = meta.hkl_idx.detach().to(torch.int32)
        if self.has_panel:
            pid = (meta.panel_id.detach().to(torch.int32)
                   if meta.panel_id is not None
                   else torch.zeros(n, device=dev, dtype=torch.int32))
            packed_i32[:, self._col_panel] = pid
        if self.has_bg_var_coef:
            if meta.bg_var_coef is None:
                raise ValueError("MergePredictionCache(has_bg_var_coef=True) requires ObsInfo.bg_var_coef")
            packed[:, self._col_bg_var_coef] = meta.bg_var_coef.detach().float()
        if self.has_obs_noise:
            if meta.obs_noise is None:
                raise ValueError("MergePredictionCache(has_obs_noise=True) requires ObsInfo.obs_noise")
            packed[:, self._col_obs_noise:self._col_obs_noise + 2] = meta.obs_noise.detach().float()
        mix = pred_raw.mix.detach().float()
        packed[:, self._col_mix:] = mix[:, :self._mix_stored]

        host = packed.cpu().numpy()
        del packed

        pos = self._written
        if self.on_disk:
            _pwrite_all(self._fd, memoryview(host).cast("B"), pos * self.row_bytes)
        else:
            assert self._ram is not None
            self._ram[pos:pos + n] = host

        c_np = crystal_sel.detach().cpu().numpy().astype(np.int64, copy=False)
        cnt_np = crystal_counts.detach().cpu().numpy().astype(np.int64, copy=False)
        offs = np.cumsum(cnt_np) - cnt_np + pos
        self._slot_start[c_np] = offs
        self._slot_count[c_np] = cnt_np
        self._written = pos + n

    def covers(self, crystals: Tensor) -> bool:
        """True if every crystal in ``crystals`` is already stored in this cache."""
        if self._closed:
            return False
        if crystals.numel() == 0:
            return True
        c_np = crystals.detach().cpu().numpy().astype(np.int64, copy=False)
        return bool((self._slot_start[c_np] >= 0).all())

    def _take_read_buf(self, n: int) -> np.ndarray:
        if self._read_buf is None or self._read_buf.shape[0] < n:
            self._read_buf = np.empty((n, self.width), dtype=np.float32)
        return self._read_buf[:n]

    def _read_spans(self, starts: np.ndarray, counts: np.ndarray) -> np.ndarray:
        """Return a contiguous ``(M, width)`` float32 host array for the given spans."""
        run_s, run_e = _merge_runs(starts, counts)
        if run_s.size == 0:
            return np.empty((0, self.width), dtype=np.float32)
        if not self.on_disk:
            assert self._ram is not None
            if run_s.size == 1:
                return self._ram[int(run_s[0]):int(run_e[0])]
            lengths = run_e - run_s
            total = int(lengths.sum())
            out = self._take_read_buf(total)
            p = 0
            for s, e in zip(run_s, run_e):
                ln = int(e - s)
                out[p:p + ln] = self._ram[int(s):int(e)]
                p += ln
            return out

        lengths = (run_e - run_s) * self.row_bytes
        total_rows = int((run_e - run_s).sum())
        out = self._take_read_buf(total_rows)
        mv = memoryview(out).cast("B")
        dest = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64)
        order = np.argsort(run_s, kind="stable")
        n_groups = max(1, min(_READ_THREADS, len(order), int(lengths.sum()) // (1 << 20) + 1))
        bounds = np.searchsorted(
            np.cumsum(lengths[order]),
            np.linspace(0, lengths.sum(), n_groups + 1)[1:-1],
        )
        groups = np.split(order, bounds)
        fd, rb = self._fd, self.row_bytes

        def work(idx):
            for i in idx:
                ln = int(lengths[i])
                if ln:
                    _pread_into(fd, mv[int(dest[i]):int(dest[i]) + ln], int(run_s[i]) * rb)

        if len(groups) == 1:
            work(groups[0])
        else:
            for f in [_io_pool().submit(work, g) for g in groups if len(g)]:
                f.result()
        return out

    def iter_batches(
        self,
        crystals: Tensor,
        max_obs: int,
        device: torch.device,
    ):
        """Yield ``(meta_lite, pred_raw, n_ph, bg)`` on ``device`` for ``crystals``."""
        c_np = crystals.detach().cpu().numpy().astype(np.int64, copy=False)
        if c_np.size == 0:
            return
        starts_all = self._slot_start[c_np]
        counts_all = self._slot_count[c_np]
        if bool((starts_all < 0).any()):
            raise KeyError("MergePredictionCache does not contain all requested crystals")

        # Group crystals into batches of at most max_obs observations
        n_c = c_np.size
        sels: list[tuple[int, int]] = []
        i0, running = 0, 0
        for i in range(n_c):
            ci = int(counts_all[i])
            if running + ci > max_obs and i > i0:
                sels.append((i0, i))
                i0, running = i, 0
            running += ci
        if i0 < n_c:
            sels.append((i0, n_c))

        dummy_s_sq = torch.empty(0, device=device, dtype=torch.float32)
        log2 = math.log(2.0)

        for a, b in sels:
            sel_c = c_np[a:b]
            sel_s = starts_all[a:b]
            sel_cnt = counts_all[a:b]
            total = int(sel_cnt.sum())
            if total == 0:
                continue

            host = self._read_spans(sel_s, sel_cnt)
            gpu = torch.from_numpy(host).to(device, non_blocking=False)
            gpu_i32 = gpu.view(torch.int32)

            raw_log_K = gpu[:, 0].contiguous()
            log_e_s = gpu[:, 1].contiguous()
            n_ph = gpu[:, 2].contiguous()
            bg = gpu[:, 3].contiguous()
            hkl_idx = gpu_i32[:, 4].to(torch.int64)
            panel_id = (gpu_i32[:, self._col_panel].to(torch.int64)
                        if self.has_panel else None)
            bg_var_coef = (gpu[:, self._col_bg_var_coef].contiguous()
                           if self.has_bg_var_coef else None)
            obs_noise = (gpu[:, self._col_obs_noise:self._col_obs_noise + 2].contiguous()
                         if self.has_obs_noise else None)

            if self.fixed_gaussian:
                mix = torch.empty((total, 5 * self.n_components), device=device, dtype=torch.float32)
                mix[:, :self._mix_stored] = gpu[:, self._col_mix:]
                mix[:, self._mix_stored:] = log2
            else:
                mix = gpu[:, self._col_mix:].contiguous()
            del gpu, gpu_i32

            cid_t = torch.from_numpy(sel_c).to(device)
            cnt_t = torch.from_numpy(sel_cnt).to(device)
            crystal_id = torch.repeat_interleave(cid_t, cnt_t)
            obs_id = torch.arange(total, device=device, dtype=torch.int64)

            meta = ObsInfo(
                crystal_id=crystal_id,
                s_sq=dummy_s_sq,
                hkl_idx=hkl_idx,
                n_crystals=self.n_crystals_total,
                panel_id=panel_id,
                obs_id=obs_id,
                bg_var_coef=bg_var_coef,
                obs_noise=obs_noise,
                bg=bg if self.has_obs_noise else None,   # ProbixiNoise reads both
            )
            pred_raw = ScalePrediction(
                log_K=raw_log_K,
                log_w=raw_log_K.new_empty(0),
                log_e_s=log_e_s,
                mix=mix,
            )
            yield meta, pred_raw, n_ph, bg
