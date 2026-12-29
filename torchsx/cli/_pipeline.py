"""Shared input preparation, checkpoint reconstruction and MTZ export.

Source metadata resolves integration semantics and detector gain. Posterior
products contain F/SIGF; alternate research estimators use the Python API.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


READOUT_MAX_OBS = 1_500_000

# ── data ───────────────────────────────────────────────────────────────


#: Name of the state holding the patterns a split file assigns to no dataset.
#: They train the network; nothing is merged from them.
UNASSIGNED = "(unassigned)"


@dataclass
class PrepBundle:
    """A prepared data set plus everything needed to reproduce it."""

    prep: object                      # PreparedStore (or PreparedObs from an older cache)
    recipe: dict                      # d_min, spacegroup, gain, radii, ...
    split_names: list[str] = field(default_factory=list)
    bg_var_factor: float = 0.0

    @property
    def spacegroup(self) -> str:
        return self.recipe.get("spacegroup") or "P 1"

    @property
    def merge_friedel(self) -> bool:
        """False when ``hkl`` holds signed ASU indices keeping Bijvoet mates apart."""
        return bool(self.recipe.get("merge_friedel", True))


def add_data_args(p: argparse.ArgumentParser) -> None:
    """Stream inputs and the detector recipe.

    A merge reads the recipe off its checkpoint; the flags then act as overrides.
    """
    p.add_argument("stream", type=Path, nargs="*",
                   help=".stream, .sfx, probixi .duckdb, or DIALS .expt/.refl input; "
                        "several form one dataset.  Omit when every input is given as "
                        "--split NAME=PATH.")
    p.add_argument("--split", action="append", default=[], metavar="NAME=PATH",
                   help="a stream of the dataset NAME; repeatable.  Streams given "
                        "the same name form one dataset, and PATH may be a glob "
                        "pattern (quote it).  Datasets are merged separately and "
                        "never pooled in an in-batch merge target.  No physical "
                        "meaning is assumed -- the name is just a label.")
    p.add_argument("--split-file", type=Path, default=None,
                   help="datasets for the frames of the unnamed streams, either a "
                        "CrystFEL custom-split file (three whitespace columns, "
                        "'filename event dataset', the same file partialator "
                        "takes as --custom-split) or a .pt int64 label per "
                        "crystal after the d_min filter (-1: no dataset).  An "
                        "event of * names every frame of the file.  Repeat a "
                        "filename/event with different dataset names to include "
                        "a frame in multiple datasets.")
    p.add_argument("--unassigned", choices=("train", "drop", "error"), default=None,
                   help="patterns --split-file assigns to no dataset: train "
                        "(default) trains the network on them and merges them "
                        "into no dataset, drop neither trains on nor merges "
                        "them, error refuses the input.  A merge inherits the "
                        "checkpoint's choice.")
    p.add_argument("--spacegroup", default=None,
                   help='e.g. "P 1", "P 2 21 21".  Stamped into the MTZ and '
                        "used for centric detection.")
    p.add_argument("--int-radius", default=None, metavar="R_PEAK,R_GAP,R_BG",
                   help="indexamajig integration radii in pixels, e.g. 7,9,11. "
                        "Default: checkpoint recipe, then recorded source metadata. "
                        "Required if neither records a usable ring recipe.")
    p.add_argument("--gain", default=None, type=_gain_arg,
                   help="ADU/photon: auto (default), trust_input, calibrate, or a "
                        "positive number. Auto replaces the input gain when "
                        "calibration differs by more than 50%%.")
    p.add_argument("--dmin", type=float, default=None, help="high-resolution cut (A)")
    p.add_argument("--dmax", type=float, default=None, help="low-resolution cut (A)")
    p.add_argument("--cache", dest="cache_prep", type=Path, default=None,
                   help="prepared-data directory, written on first use and read in "
                        "batches; default RUN/prepared. Input content and "
                        "preparation settings are validated.")
    p.add_argument("--no-merge-friedel", dest="merge_friedel", action="store_const",
                   const=False, default=None,
                   help="keep Friedel mates apart and write (+)/(-) columns. "
                        "Default: the checkpoint recipe, then mates merged "
                        "into a single reflection.")
    p.add_argument("--detector-shadow-filter", action=argparse.BooleanOptionalAction,
                   default=None,
                   help="remove observations in shadowed/dead detector tiles during "
                        "preparation. Default: checkpoint recipe, else enabled for "
                        "CrystFEL streams and off for other sources (e.g. probixi).")


from torchsx.measurement import (parse_gain, parse_radii, GAIN_POLICY_VERSION,
                                 DEFAULT_GAIN_TOLERANCE)

def _gain_arg(value):
    try:
        return parse_gain(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc

def _workers():
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    return max(1, min(8, available, int(os.environ.get("SLURM_CPUS_PER_TASK", available))))



def _comparable_prep_signature(signature: dict | None, recipe: dict) -> dict:
    """Compare effective preparation settings, retaining provenance in storage.

    A checkpoint freezes a previously resolved numeric gain. It can reuse the
    cache that estimated/read that gain, provided all source/settings checks
    still match. A new calibration request is not replaced by a cached number.
    """
    from copy import deepcopy
    result = deepcopy(signature or {})
    measurement = result.get("measurement")
    if measurement is not None:
        if measurement.get("source"):
            measurement["source"].pop("source_files", None)
            measurement["source"].pop("provenance", None)  # informational; settings live elsewhere
        measurement.pop("resolved", None)  # radii/gain already occur at top level
        numeric = (recipe.get("measurement") or {}).get("gain_adu_per_photon")
        if numeric is not None:
            result["gain"] = numeric
            result.pop("gain_policy_version", None)
            result.pop("gain_tolerance", None)
    return result


def _splits_from_args(args) -> list[tuple[str, Path]]:
    """``[(name, path)]``, one entry per input file in the order given.

    Inputs of the same name form one dataset; unnamed streams are one unnamed
    dataset.  A ``--split`` path that names no file is expanded as a glob
    pattern, in sorted order.
    """
    import glob

    out: list[tuple[str, Path]] = []
    for entry in args.split or []:
        if "=" not in entry:
            raise SystemExit(f"--split wants NAME=PATH, got {entry!r}")
        name, _, path = entry.partition("=")
        name, path = name.strip(), path.strip()
        if not name or not path or Path(name).name != name or name in (".", ".."):
            raise SystemExit(f"--split wants a nonempty NAME=PATH with a filename-safe name, got {entry!r}")
        if name == UNASSIGNED:
            raise SystemExit(f"--split: {UNASSIGNED!r} is reserved for the patterns of no dataset")
        paths = [path]
        if not Path(path).exists() and glob.has_magic(path):
            paths = sorted(glob.glob(path))
            if not paths:
                raise SystemExit(f"--split {entry!r} matches no file")
        out.extend((name, Path(q)) for q in paths)
    named = bool(out)
    for path in args.stream or []:
        out.append(("", Path(path)))
    if not out:
        raise SystemExit("no input: give a stream path or --split NAME=PATH")
    if named and any(not n for n, _ in out):
        raise SystemExit("mixing --split with unnamed streams is ambiguous; "
                         "name every input")
    if args.split_file is not None and len({n for n, _ in out}) != 1:
        raise SystemExit("--split-file assigns the frames to datasets itself; give "
                         "its streams unnamed, not as different --split names")
    return out


def _default_cache(args) -> Path:
    """The prepared store of a run without ``--cache``: ``RUN/prepared`` in
    training, the checkpoint's directory in a merge, and in a resumed training
    the checkpoint's directory when it holds a store, so the run it continues
    is not prepared again."""
    if getattr(args, "ckpt", None):
        return args.ckpt.parent / "prepared"
    resume = getattr(args, "resume", None)
    if resume and (resume.parent / "prepared" / "meta.json").is_file():
        return resume.parent / "prepared"
    return args.out / "prepared"


def merged_states(names, n_states: int) -> list[int]:
    """The states that are merged: all but the patterns of no dataset."""
    return [k for k in range(n_states) if not (k < len(names) and names[k] == UNASSIGNED)]


def _dataset_names(splits) -> list[str]:
    """The datasets of ``_splits_from_args`` inputs, each once, in the order first given."""
    return list(dict.fromkeys(name for name, _ in splits))


def load_prep(args, *, recipe_defaults: dict | None = None, verbose: bool = True) -> PrepBundle:
    """Streams (or a prepared cache) → ``PrepBundle``.

    All inputs are prepared together, so they share a single reflection index —
    which is what makes a difference between two states meaningful at all.  The
    prepared observations are written to an on-disk store (``--cache``, default
    ``RUN/prepared``) block by block and read back per batch, so host memory
    does not grow with the observation count.

    The store holds every crystal of the inputs once and no state: the states
    are assigned here, from the input names or ``--split-file``, each time the
    store is opened.  Other states of the same inputs read the same store.
    """
    from torchsx.merging.config import MergeConfig
    from torchsx.merging.hkl.noise import PoissonNoiseModel
    from torchsx.merging.observations import OBSERVATION_FILTER_VERSION
    from torchsx.io.sources import inspect_source
    from torchsx.measurement import combine_measurements, resolve_measurement, validate_measurement
    import torch

    d = dict(recipe_defaults or {})
    d_min = args.dmin if args.dmin is not None else d.get("d_min")
    if d_min is None and not d:
        # a probixi database records its crystals' diffraction limits
        limits = [dict(s.provenance).get("diffraction_limit_p10_A")
                  for s in (inspect_source(path) for _, path in _splits_from_args(args)) if s is not None]
        if limits and all(limits):
            d_min = max(float(x) for x in limits)
            if verbose:
                print(f"  --dmin not given: {d_min:.2f} A, the 10th percentile of the crystals' "
                      f"diffraction limits", flush=True)
    spacegroup = args.spacegroup or d.get("spacegroup")
    merge_friedel = (bool(args.merge_friedel) if args.merge_friedel is not None
                     else bool(d.get("merge_friedel", True)))
    args.dmax = args.dmax if args.dmax is not None else d.get("d_max", 999.0)
    if d_min is None:
        raise SystemExit("--dmin is required")
    if not (np.isfinite(d_min) and np.isfinite(args.dmax) and 0 < d_min < args.dmax):
        raise SystemExit("Resolution cuts must be finite and satisfy 0 < dmin < dmax")

    splits = _splits_from_args(args)
    unassigned = getattr(args, "unassigned", None) or d.get("unassigned") or "train"

    def labelled(prep, recipe, bvf) -> PrepBundle:
        """The store with this run's states on its crystals."""
        try:
            member, names = _memberships(args, splits, prep, unassigned=unassigned, verbose=verbose)
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
        assign_states(prep.obs_info, member)
        recipe = dict(recipe, inputs=[[name, str(path.resolve())] for name, path in splits])
        recipe.pop("unassigned", None)
        if args.split_file is not None:
            recipe["unassigned"] = unassigned
        if verbose and member is not None:
            print(f"  states {names} -> crystals {member.sum(0).tolist()}", flush=True)
        return PrepBundle(prep, recipe, names, bvf)

    cache = args.cache_prep
    if cache is None and getattr(args, "out", None) is not None:
        cache = _default_cache(args)
    stored = None
    if cache is not None and (cache / "meta.json").is_file():
        stored = json.loads((cache / "meta.json").read_text())
    elif cache is not None and cache.exists():
        raise SystemExit(f"--cache {cache} exists but is not a prepared cache; "
                         "remove it or point --cache somewhere else.")
    if stored is not None:
        if (stored.get("signature") or {}).get("observation_filter_version") != OBSERVATION_FILTER_VERSION:
            raise SystemExit(
                f"Prepared cache {cache} uses an incompatible observation filter. "
                "Rebuild it from the source using a new --cache path; "
                "Cache validation cannot be bypassed."
            )
    def _stamp(path):
        if path is None:
            return None
        digest = hashlib.sha256()
        with Path(path).open("rb") as handle:
            for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                digest.update(block)
        return [Path(path).stat().st_size, digest.hexdigest()]

    signature = {
        "observation_filter_version": OBSERVATION_FILTER_VERSION,
        "cache_schema": 4,  # 4: the store carries no states
        "d_min": float(d_min), "d_max": float(args.dmax),
        "spacegroup": spacegroup,
        "merge_friedel": merge_friedel,
    }

    sources = [path for _, path in splits]
    try:
        from torchsx.measurement import per_reflection_counts
        from torchsx.merging.hkl.detector_mask import resolve_detector_shadow_filter

        specs = [inspect_source(path) for path in sources]
        measurement = combine_measurements(specs)
        if spacegroup is None and measurement is not None:
            sg_src = dict(measurement.provenance).get("spacegroup")
            if sg_src:
                spacegroup = sg_src
                signature["spacegroup"] = spacegroup
        # probixi and DIALS switch on what they record; a checkpoint keeps its recipe
        auto_probixi = bool(measurement is not None and measurement.producer == "probixi" and not d)
        auto_dials = bool(per_reflection_counts(measurement) and not d)
        disk_size = d.get("disk_size") or ("recorded" if (auto_probixi or auto_dials) else "nominal")
        background = d.get("background") or ("model" if auto_probixi else "annulus")
        per_frame = ((auto_probixi or auto_dials)
                     and dict(measurement.provenance).get("photon_energy") == "per-frame")
        per_image_k0 = bool(d.get("per_image_k0") if d else per_frame)
        explicit_shadow = getattr(args, "detector_shadow_filter", None)
        if explicit_shadow is not None:
            detector_shadow_filter = bool(explicit_shadow)
        elif "detector_shadow_filter" in d:
            detector_shadow_filter = bool(d["detector_shadow_filter"])
        else:
            detector_shadow_filter = resolve_detector_shadow_filter("auto", measurement)
        resolved = resolve_measurement(measurement, radii=args.int_radius,
                                       gain=args.gain, defaults=d)
        explicit_rings = args.int_radius is not None or d.get("radii") is not None
        for spec in specs:
            validate_measurement(spec, explicit_rings=explicit_rings)
        radii, gain = resolved.radii, resolved.gain
        if gain in ("auto", "calibrate"):
            signature["gain_policy_version"] = GAIN_POLICY_VERSION
        if gain == "auto":
            signature["gain_tolerance"] = DEFAULT_GAIN_TOLERANCE
        signature.update(radii=None if radii is None else list(radii), gain=gain,
                         disk_size=disk_size, background=background,
                         per_image_k0=per_image_k0,
                         detector_shadow_filter=detector_shadow_filter,
                         measurement={"source": measurement.to_dict() if measurement else None,
                                      "resolved": resolved.to_dict()},
                         source_files=[_stamp(path) for _, path in splits])
        if verbose:
            origins = dict(resolved.provenance)
            print(f"  measurement: radii={radii} [{origins['radii']}], "
                  f"gain={gain} [{origins['gain']}], disks={disk_size}, "
                  f"background={background}", flush=True)
            for override in resolved.overrides:
                print(f"    override: {override}", flush=True)
            if measurement and measurement.unresolved:
                print(f"    unresolved source fields: {', '.join(measurement.unresolved)}", flush=True)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Cannot resolve input measurement: {exc}") from exc

    if stored is not None:
        got = stored.get("signature")
        comparable_got = _comparable_prep_signature(got, {})
        comparable_signature = _comparable_prep_signature(signature, {})
        if isinstance(signature.get("gain"), (float, int)):
            comparable_got = _comparable_prep_signature(got, stored.get("recipe"))
        if comparable_got != comparable_signature:
            differ = sorted(
                k for k in set(comparable_signature) | set(comparable_got)
                if comparable_got.get(k) != comparable_signature.get(k))
            raise SystemExit(
                f"--cache {cache} was built with different settings "
                f"({', '.join(differ) if differ else 'no signature recorded'}); "
                f"delete it or point --cache somewhere else.")
        from torchsx.merging.store import PreparedStore
        prep = PreparedStore(cache)
        if verbose:
            print(f"prep from cache {cache} "
                  f"({prep.n_valid:,} reflections, {prep.n_obs_total:,} obs)", flush=True)
        return labelled(prep, stored["recipe"], stored["bg_var_factor"])

    from torchsx.merging.prepare_store import StoreBuilder, check_staging, staging_paths

    if cache is None:
        import atexit
        import shutil
        import tempfile
        scratch = Path(tempfile.mkdtemp(prefix="torchsx-prepared-"))
        atexit.register(shutil.rmtree, scratch, ignore_errors=True)
        cache = scratch / "prepared"
    try:
        # before any parsing: the build stages beside the store and replaces only
        # directories it created itself
        for staging in staging_paths(cache):
            check_staging(staging)
    except FileExistsError as exc:
        raise SystemExit(f"--cache {cache}: {exc}") from None
    builder = StoreBuilder(staging_paths(cache)[0], spacegroup=spacegroup,
                           merge_friedel=merge_friedel, n_workers=_workers(),
                           disk_size=disk_size, background=background)
    try:
        # --spacegroup reaches the .sfx loader too, and is applied before
        # canonicalization: an .sfx cache carries whatever group it was parsed
        # with, and reducing a P 2 21 21 data set as P 1 marks every reflection
        # acentric and gives the wrong Wilson prior for every centric one.
        for name, path in splits:
            builder.add(name, path)
        builder.filter_resolution(d_min, args.dmax)
        if verbose:
            for inp in builder.inputs:
                print(f"  {inp.name + ': ' if inp.name else ''}{inp.path.name}: {inp.n_crystals:,} crystals, "
                      f"{inp.n_obs:,} obs (d >= {d_min} A)", flush=True)
        builder.set_layout()

        if radii is not None:
            noise = PoissonNoiseModel(r_peak=radii[0], r_gap=radii[1], r_bg=radii[2],
                                      gain=(gain if isinstance(gain, float) else 1.0))
        else:
            noise = PoissonNoiseModel(gain=(gain if isinstance(gain, float) else 1.0))
        recipe, meta_out = {}, {}

        def store_meta():
            # after preparation: the recipe records the selected gain and variance factor
            bvf = (builder.bg_var_factor if builder.bg_var_factor is not None
                   else noise.n_peak / noise.n_bg)
            recipe.update(_recipe(args, d, splits, d_min, builder.spacegroup or spacegroup,
                                  merge_friedel, gain, radii, noise, resolved, measurement,
                                  disk_size, background, per_image_k0,
                                  detector_shadow_filter=detector_shadow_filter))
            # observations whose source recorded its variance law (--detector-noise probixi)
            recipe["obs_noise_rows"] = int(builder.n_obs_noise)
            meta_out.update({"signature": signature, "recipe": recipe, "bg_var_factor": bvf})
            return meta_out

        prep = builder.finish(
            cache, config=MergeConfig(gain=gain, disk_size=disk_size, background=background,
                                      per_image_k0=per_image_k0,
                                      detector_shadow_filter=detector_shadow_filter),
            noise=noise, resolved_measurement=resolved, meta=store_meta)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    finally:
        builder.close()
    bvf = meta_out["bg_var_factor"]
    if verbose:
        print(f"prepared: {prep.n_valid:,} reflections, {prep.n_obs_total:,} obs, "
              f"{prep.obs_info.n_crystals:,} crystals, n_peak/n_bg={bvf:.4f}, "
              f"{100 * float(prep.is_centric.float().mean()):.1f} % centric", flush=True)
        size = (cache / "obs.bin").stat().st_size
        print(f"  prep stored -> {cache} ({size / 2**30:.1f} GiB)", flush=True)
    return labelled(prep, recipe, bvf)


def _recipe(args, d, splits, d_min, spacegroup, merge_friedel, gain, radii, noise,
            resolved, measurement, disk_size="nominal", background="annulus",
            per_image_k0=False, *, detector_shadow_filter=False) -> dict:
    """What the prepared data was made with, for the checkpoint and the merge."""
    from torchsx.measurement import per_reflection_counts
    per_refl = per_reflection_counts(measurement)
    gain_sel = dict(noise.gain_selection or {})
    gain_table = gain_sel.pop("gain_table", None)
    meas_rec = {**resolved.to_dict(), "gain_adu_per_photon": noise.gain,
                "n_peak": None if per_refl else noise.n_peak,
                "n_bg": None if per_refl else noise.n_bg,
                "gain_selection": gain_sel,
                "pixel_count_definition": ("per_reflection" if per_refl
                                           else "recorded_per_observation"
                                           if disk_size == "recorded"
                                           else "nominal_integer_ring_mask"),
                "source": measurement.to_dict() if measurement else None}
    if gain_table is not None:
        meas_rec["gain_table"] = gain_table
    recipe = {"d_min": float(d_min), "d_max": float(args.dmax),
              "spacegroup": spacegroup or "P 1",
              "gain": gain, "radii": None if radii is None else list(radii),
              "gain_tolerance": DEFAULT_GAIN_TOLERANCE,
              "inputs": [[name, str(path.resolve())] for name, path in splits],
              "n_peak": None if per_refl else noise.n_peak,
              "n_bg": None if per_refl else noise.n_bg,
              "merge_friedel": merge_friedel,
              "disk_size": disk_size, "background": background,
              "per_image_k0": per_image_k0,
              "detector_shadow_filter": bool(detector_shadow_filter),
              "measurement": meas_rec}
    previous_selection = (d.get("measurement") or {}).get("gain_selection")
    if previous_selection and dict(resolved.provenance)["gain"] == "checkpoint":
        recipe["measurement"]["gain_selection"] = dict(previous_selection, reused_from_checkpoint=True)
    return recipe


def assign_states(obs_info, member) -> None:
    """Put the states of ``member`` (``(n_crystals, n_states)`` bool, or None
    for one state of every crystal) on a prepared data set's crystals."""
    import torch

    obs_info.membership = member
    obs_info.delay_bin_idx = None if member is None else member.to(torch.uint8).argmax(1)
    obs_info.unique_timepoints = (None if member is None
                                  else torch.arange(member.shape[1], dtype=torch.float64))


def _memberships(args, splits, prep, *, unassigned: str = "train", verbose: bool = True):
    """``(member, names)``: the states of every prepared crystal as an
    ``(n_crystals, n_states)`` bool table, and the state names.  ``member`` is
    None when all crystals form one state.

    States come from the input names, or from ``--split-file``, where a frame
    may be named in several.  A crystal the split file assigns to no state is,
    by ``unassigned``, a member of a last state, :data:`UNASSIGNED` (``train``),
    of none (``drop``), or refused (``error``).
    """
    import torch

    n_crystals = prep.obs_info.n_crystals
    if args.split_file is None:
        names = _dataset_names(splits)
        if len(names) < 2:
            return None, []
        position = torch.tensor([names.index(name) for name, _ in splits])
        return torch.nn.functional.one_hot(position[prep.crystal_input], len(names)).bool(), names

    if str(args.split_file).endswith((".pt", ".pth")):
        labels = torch.load(args.split_file).long().reshape(-1)
        if labels.numel() != n_crystals:
            raise ValueError(
                f"--split-file has {labels.numel():,} labels but the data has "
                f"{n_crystals:,} crystals (after the resolution filter)")
        names = [str(i) for i in range(int(labels.max()) + 1 if labels.numel() else 0)]
        member = torch.zeros(n_crystals, len(names), dtype=torch.bool)
        has = labels >= 0
        member[has.nonzero(as_tuple=True)[0], labels[has]] = True
    else:
        # CrystFEL custom-split file: "filename event dataset", the unit
        # being a frame, not a crystal. All crystals of a frame belong
        # to each of its named states.
        from torchsx.io.times import ANY_EVENT, event_key, load_split_labels

        lookup = load_split_labels(args.split_file)
        names = sorted({name for bins in lookup.values() for name in bins})
        if UNASSIGNED in names:
            raise ValueError(f"--split-file: the dataset name {UNASSIGNED!r} is reserved "
                             "for the patterns of no dataset")
        index = {n: i for i, n in enumerate(names)}
        frames = prep.frames()
        if frames is None:
            raise ValueError(
                "the stream carries no image filename/event metadata, so a "
                "custom-split file cannot be matched to it; re-parse from "
                "the .stream, or pass a .pt label tensor")
        nothing = frozenset()
        hits = [(i, index[name]) for i, (f, e) in enumerate(zip(*frames))
                for name in lookup.get((f, event_key(e)), nothing) | lookup.get((f, ANY_EVENT), nothing)]
        per_image = torch.zeros(len(frames[0]), len(names), dtype=torch.bool)
        if hits:
            at = torch.tensor(hits)
            per_image[at[:, 0], at[:, 1]] = True
        member = per_image[prep.crystal_image]
        if verbose:
            print(f"  custom split {args.split_file.name}: {len(lookup):,} "
                  f"frames, {len(names)} datasets", flush=True)
    free = ~member.any(1)
    n_free = int(free.sum())
    if n_free == n_crystals:
        raise ValueError("--split-file assigns no crystal of the data to a dataset")
    if n_free and unassigned == "error":
        raise ValueError(f"--split-file: {n_free:,} crystals belong to no dataset "
                         "(--unassigned error)")
    if n_free and unassigned == "train":
        member = torch.cat([member, free[:, None]], dim=1)
        names = names + [UNASSIGNED]
    if verbose and n_free:
        fate = {"train": "train the network and are merged into no dataset",
                "drop": "are neither trained on nor merged"}[unassigned]
        print(f"  {n_free:,} crystals belong to no dataset: they {fate} "
              f"(--unassigned {unassigned})", flush=True)
    if member.shape[1] == 1 and not n_free:
        return None, names
    return member, names


# ── free flags ─────────────────────────────────────────────────────────


def add_free_args(p: argparse.ArgumentParser) -> None:
    p.set_defaults(free_frac=0.05, free_seed=20260902)
    p.add_argument("--seed", type=int, default=None, help="random seed (default 0; a merge and a resumed training reuse the run's seed)")
    p.add_argument("--free-from", type=Path, default=None,
                   help="take the free set from an existing .mtz (FreeR_flag / "
                        "R-free-flags) or a .pkl of {(h,k,l): flag} on the "
                        "Friedel-canonical index.  Sharing the free set is the "
                        "only thing that makes two merges' R_free comparable, "
                        "so prefer this over generating a new one.")


def canonical_hkl(hkl: np.ndarray) -> np.ndarray:
    """Friedel-canonical Miller index: first non-zero component positive."""
    h = np.asarray(hkl, dtype=int).copy()
    for col in (0, 1, 2):
        undecided = np.ones(len(h), dtype=bool)
        for c in range(col):
            undecided &= h[:, c] == 0
        flip = undecided & (h[:, col] < 0)
        h[flip] *= -1
    return h


def work_mask(hkl: np.ndarray, args, *, verbose: bool = True) -> np.ndarray:
    """``True = working set, False = free`` (CCP4's 0 = free convention).

    Reflections absent from a shared free set go to the WORKING set: inventing
    them into the test set would score the model on data no other merge held
    out.
    """
    import torch

    n = len(hkl)
    if args.free_from is not None:
        if str(args.free_from).endswith(".pkl"):
            flags = pickle.load(open(args.free_from, "rb"))
            canon = canonical_hkl(hkl)
            work = np.array([int(flags.get(tuple(k), 1)) != 0 for k in canon], dtype=bool)
        else:
            import gemmi
            mtz = gemmi.read_mtz_file(str(args.free_from))
            lab = next((c.label for c in mtz.columns
                        if c.label in ("FreeR_flag", "R-free-flags", "FREE")), None)
            if lab is None:
                raise SystemExit(f"{args.free_from}: no free-flag column found")
            src = {tuple(int(v) for v in row[:3]): int(row[3])
                   for row in np.array(mtz, dtype=float)[:, [0, 1, 2, mtz.column_labels().index(lab)]]}
            canon = canonical_hkl(hkl)
            work = np.array([src.get(tuple(k), 1) != 0 for k in canon], dtype=bool)
        if verbose:
            print(f"  free set from {args.free_from.name}: "
                  f"{int((~work).sum()):,} of {n:,} held out "
                  f"({100 * float((~work).mean()):.2f} %)", flush=True)
        return work
    g = torch.Generator().manual_seed(args.free_seed)
    free = torch.zeros(n, dtype=torch.bool)
    free[torch.randperm(n, generator=g)[: int(round(args.free_frac * n))]] = True
    # Separated Friedel mates are two rows sharing one canonical key, and
    # splitting them across work and free leaks the held-out reflection.  Let the
    # first member of each group decide for both.  A no-op when mates are merged,
    # where the fold is injective and every group is a single row, so the draw is
    # bit-for-bit what it was before anomalous merging existed.
    _, first, group_id = np.unique(canonical_hkl(hkl), axis=0,
                                   return_index=True, return_inverse=True)
    free = free[torch.from_numpy(first[np.asarray(group_id).reshape(-1)]).long()]
    if verbose:
        print(f"  free set generated (seed {args.free_seed}): "
              f"{int(free.sum()):,} of {n:,} held out", flush=True)
    return (~free).numpy()


# ── output ─────────────────────────────────────────────────────────────


def write_mtz(path: Path, hkl: np.ndarray, F, F_sd, *, cell, spacegroup: str,
              work: np.ndarray, keep: np.ndarray, merge_friedel: bool = True,
              n_meas: np.ndarray | None = None, verbose: bool = True) -> None:
    """Write F/SIGF (+ free flags) and prove no intensity column landed.

    With ``merge_friedel=False`` the indices are signed, and ``ReflectionData``
    pivots the mates onto one ASU row carrying ``F-obs(+)``/``F-obs(-)``.
    ``n_meas`` (observations per row of ``hkl``) is written as ``MULTIPLICITY``,
    or as ``MULTIPLICITY(+)``/``MULTIPLICITY(-)`` on rows that hold both mates.
    A centric reflection has one mate: its count is in that column and the
    other is 0, although its amplitude is written to both.
    """
    import gemmi
    import torch
    from torchref import ReflectionData
    from torchref.io import mtz as mtz_io
    from torchref.symmetry import Cell, SpaceGroup

    path.parent.mkdir(parents=True, exist_ok=True)
    kt = torch.from_numpy(keep)
    data = ReflectionData.from_tensors(
        hkl=torch.from_numpy(hkl[keep]).int(),
        F=F.detach().cpu()[kt].float().clamp(min=1e-6),
        F_sigma=F_sd.detach().cpu()[kt].float().clamp(min=1e-6),
        cell=Cell(list(cell)),
        spacegroup=SpaceGroup(spacegroup),
        rfree_flags=torch.from_numpy(work[keep]),
        friedel_merged=merge_friedel,
    )
    # Deliberately NOT setting data.I / data.I_sigma -- see the module docstring.
    table = mtz_io.reflection_table(data, anomalous=not data.friedel_merged)
    if n_meas is not None:
        # ReflectionData sorted its rows onto the CCP4 ASU; the same call gives the order.
        order = data.spacegroup.canonicalize_hkl(torch.from_numpy(hkl[keep]).int(), include_friedel=True)[3]
        n = torch.from_numpy(n_meas[keep]).long()[order.cpu()]
        if data.friedel_merged:
            table["MULTIPLICITY"] = n.int().numpy()
        else:
            row, minus = data.asu_group_indices()[0].cpu(), data.friedel_flags.cpu()
            for sign, mate in (("+", ~minus), ("-", minus)):
                table[f"MULTIPLICITY({sign})"] = torch.zeros(len(table), dtype=torch.int32).index_add(
                    0, row[mate], n[mate].int()).numpy()
    mtz_io.write(table, data.cell.data, data.spacegroup, str(path))

    mtz = gemmi.read_mtz_file(str(path))
    labels = [c.label for c in mtz.columns]
    bad = [l for l in labels if l.upper() in ("I", "IMEAN", "SIGI", "SIGIMEAN", "I-OBS")]
    if bad:
        raise SystemExit(f"REFUSING: intensity columns {bad} present in {path}; "
                         "ReflectionData.load would apply French-Wilson")
    if verbose:
        print(f"wrote {path}\n  reflections {int(keep.sum()):,}  columns {labels}",
              flush=True)
        free_label = next((l for l in ("FreeR_flag", "R-free-flags") if l in labels), None)
        if free_label is not None:
            fr = np.array(mtz.column_with_label(free_label), dtype=int)
            print(f"  readback free {100 * (fr == 0).mean():.2f} % "
                  f"({int((fr == 0).sum()):,} of {len(fr):,})", flush=True)


def _bijvoet_columns(hkl: np.ndarray, cols: dict,
                     spacegroup: str) -> tuple[np.ndarray, dict]:
    """Pivot signed ASU indices onto one row per reflection.

    A row is the I(-) member exactly when its index is outside the ASU, which is
    what :meth:`SFXStream.symmetrize` encodes by negating it.  Each column splits
    into a ``(+)``/``(-)`` pair, NaN where a mate was not measured.
    """
    import gemmi

    asu = gemmi.ReciprocalAsu(gemmi.SpaceGroup(spacegroup))
    plus = np.array([asu.is_in(row.tolist()) for row in hkl], dtype=bool)
    rows, inverse = np.unique(np.where(plus[:, None], hkl, -hkl), axis=0,
                              return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)

    out = {}
    for sel, suffix in ((plus, "(+)"), (~plus, "(-)")):
        for name, values in cols.items():
            col = out.setdefault(f"{name}{suffix}", np.full(len(rows), np.nan))
            col[inverse[sel]] = values[sel]
    return rows, out


def tether_summary(rec: dict) -> str:
    """One line of a merge's tether readout (:meth:`~torchsx.merging.tether.Tether.readout`)."""
    parts = []
    g = rec.get("gauge")
    if g:
        parts.append(f"gauge RMS {g['rms']:.4f} nats"
                     + (" (by shell, low to high resolution: "
                        + " ".join(f"{s['mean']:+.3f}" for s in g["by_shell"]) + ")" if g.get("by_shell") else ""))
    return f"sum-of-spots tether over {rec['n_obs']:,} observations: " + "; ".join(parts)


def report_merge(res: dict, *, verbose: bool = True) -> None:
    """The diagnostics that have actually caught bugs in this pipeline."""
    if not verbose:
        return
    import torch

    q = lambda t, p: float(t.quantile(torch.tensor(p, dtype=t.dtype, device=t.device)))
    seen = res["seen"]
    if not int(seen.sum()):
        # Nothing survived the merge.  Say so and return: quantile() on an
        # empty tensor raises, and a split whose grid missed every reflection
        # would take the run's remaining merges down with it.
        print(f"  estimator {res['estimator']}: NO reflections merged "
              f"({res['n_crystals']:,} crystals) -- the outer grid found no "
              f"support; check edge_mass and the locating rounds", flush=True)
        return
    if res["estimator"] in ("pooled", "mean"):
        I, sd = res["I"][seen], res["I_sd"][seen]
        ratio = I / sd.clamp(min=1e-12)
        print(f"  estimator {res['estimator']}: {int(seen.sum()):,} reflections, "
              f"median I/sig {float(ratio.median()):.2f}, "
              f"negative {100 * float((I < 0).float().mean()):.1f} %", flush=True)
        return
    if res.get("n_nonfinite_rows"):
        print(f"  NOTE {res['n_nonfinite_rows']:,} reflection-batch rows were "
              f"non-finite and were dropped from the accumulation", flush=True)
    F, S, E = res["F"][seen], res["F_sd"][seen], res["edge_mass"][seen]
    ratio = F / S.clamp(min=1e-12)
    # MEDIAN of the per-reflection ratio: F is heavily right-skewed, so
    # <F>/<sigF> is dominated by a few strong reflections and flatters the data.
    print(f"  F           median {float(F.median()):.3f}   <F> {float(F.mean()):.3f}")
    print(f"  F/sigF      median {float(ratio.median()):.2f}  "
          f"q10 {q(ratio, 0.1):.2f}  q90 {q(ratio, 0.9):.2f}")
    if res.get("loc_sd") is not None:
        sd = res["loc_sd"]
        print(f"  outer grid  sd med {float(sd.median()):.3f}  "
              f"q90 {float(sd.quantile(0.90)):.3f}  frac at clamp "
              f"{float((sd >= 0.999 * res['scan_halfwidth']).float().mean()):.4f}")
    # edge_mass is the truncation sentinel: a posterior clipped low is a
    # reflection indistinguishable from zero, clipped high means the grid is too
    # narrow for a real peak.  They call for opposite fixes.
    print(f"  edge split  low {float(res['edge_low'].median()):.2e}  "
          f"high {float(res['edge_high'].median()):.2e}  | "
          f"frac low>0.01 {float((res['edge_low'] > 0.01).float().mean()):.4f}  "
          f"frac high>0.01 {float((res['edge_high'] > 0.01).float().mean()):.4f}")
    print(f"  edge_mass   median {float(E.median()):.2e}  q99 {q(E, 0.99):.2e}  "
          f"max {float(E.max()):.2e}  | frac>0.01 "
          f"{100 * float((E > 0.01).double().mean()):.3f} %", flush=True)


# ── model stack ────────────────────────────────────────────────────────


#: The production configuration of a new run.  The fold transformer:
#: ``context_folds`` masked runs per crystal, ``ctx_layers`` self-attention and
#: ``query_layers`` cross-attention blocks of ``n_heads`` heads, each run's
#: geometry refined.  The heads take their defaults from
#: :class:`~torchsx.nn.heads.ScaleHeads`.  A checkpoint's own record replaces
#: these in a merge.
DEFAULTS = dict(
    d_model=128, context_folds=5, ctx_layers=2, query_layers=1, n_heads=8, refine_geometry=True,
    inner_points=192,
    k_coarse=63, m_fine=257, n_sigma=24.0, max_halfwidth=12.0,
    wilson_degree=4, gauge_anchor="basis",
    # the sum-of-spots tether's terms (torchsx.merging.tether); with "gauge" the scale pins
    # the scalar gauge only and the tether holds the smooth one
    tether=("gauge",),
)


def tether_terms(args) -> tuple:
    """The tether's terms of a new run: ``--tether``, else the default."""
    terms = getattr(args, "tether", None)
    return tuple(DEFAULTS["tether"] if terms is None else terms)


def configure_torch() -> None:
    """Torch settings shared by training and the merge, before CUDA is first used.

    TF32 for the encoder's float32 matmuls (the likelihood and posterior
    integrals are elementwise and Triton code, which this does not touch), and
    CUDA memory in expandable segments unless ``PYTORCH_ALLOC_CONF`` (or the
    older ``PYTORCH_CUDA_ALLOC_CONF``) says otherwise: the packed encoder blocks
    change size every batch, and fixed segments sized to earlier blocks fill
    the cache with pieces the next block cannot use.
    """
    import torch

    torch.set_float32_matmul_precision("high")
    if "PYTORCH_ALLOC_CONF" not in os.environ and "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
        name = ("PYTORCH_ALLOC_CONF" if torch.torch_version.TorchVersion(torch.__version__) >= "2.9"
                else "PYTORCH_CUDA_ALLOC_CONF")
        os.environ[name] = "expandable_segments:True"
        if torch.cuda.is_initialized():
            torch.cuda.memory._set_allocator_settings("expandable_segments:True")


class ResourceProbe:
    """Wall time and GPU memory of a run, phase by phase.

    :meth:`begin` ends the running phase and starts the next; :meth:`end` ends
    the last.  A phase records its seconds and, on CUDA, the caching
    allocator's peak allocated and reserved memory and the most device memory
    seen in use, sampled at every update and at the phase's ends.  Device
    memory is what ``nvidia-smi`` shows for the whole GPU: the reserved cache,
    the CUDA context and any other process on the same device.  :meth:`update`
    records an update's wall seconds; the first includes compilation.  The
    probe never initialises CUDA itself: a phase that starts before the first
    CUDA call counts from that call.
    """

    def __init__(self, device):
        import torch

        self._torch = torch
        self.cuda = str(device or "").startswith("cuda") and torch.cuda.is_available()
        self.phases: dict[str, dict] = {}
        self.update_s: list[float] = []
        self._name = None

    def _live(self) -> bool:
        return self.cuda and self._torch.cuda.is_initialized()

    def _sample(self) -> None:
        if self._live():
            free, total = self._torch.cuda.mem_get_info()
            self._device_used = max(self._device_used, (total - free) / 2**30)

    def begin(self, name: str) -> None:
        self.end()
        if self._live():
            self._torch.cuda.synchronize()
            self._torch.cuda.reset_peak_memory_stats()
        self._name, self._t0, self._device_used = name, time.time(), 0.0
        self._sample()

    def end(self) -> None:
        if self._name is None:
            return
        rec = {}
        if self._live():
            self._torch.cuda.synchronize()
            self._sample()
            cuda = self._torch.cuda
            rec = dict(gpu_peak_allocated_gib=cuda.max_memory_allocated() / 2**30,
                       gpu_peak_reserved_gib=cuda.max_memory_reserved() / 2**30,
                       gpu_device_used_gib=self._device_used)
        self.phases[self._name] = dict(seconds=time.time() - self._t0, **rec)
        self._name = None

    def update(self, seconds: float) -> None:
        self.update_s.append(float(seconds))
        self._sample()

    def summary(self) -> dict:
        out = dict(phases=dict(self.phases))
        if self.cuda:
            out["gpu"] = self._torch.cuda.get_device_name()
        if self.update_s:
            s = sorted(self.update_s[1:]) or self.update_s
            out["updates"] = dict(
                n=len(self.update_s), first_s=self.update_s[0], median_s=s[len(s) // 2],
                p90_s=s[int(0.9 * (len(s) - 1))], max_s=s[-1], total_s=sum(self.update_s))
        return out

    def report(self) -> str:
        lines = []
        for name, r in self.phases.items():
            line = f"{name}: {r['seconds']:.0f} s"
            if "gpu_peak_allocated_gib" in r:
                line += (f", GPU peak {r['gpu_peak_allocated_gib']:.2f} GiB allocated, "
                         f"{r['gpu_peak_reserved_gib']:.2f} reserved, "
                         f"{r['gpu_device_used_gib']:.2f} in use on the device")
            lines.append(line)
        u = self.summary().get("updates")
        if u:
            lines.append(f"updates: {u['n']}, median {u['median_s']:.2f} s, p90 {u['p90_s']:.2f} s, "
                         f"max {u['max_s']:.1f} s, first {u['first_s']:.0f} s")
        return "\n".join(lines)


def add_model_args(p: argparse.ArgumentParser) -> None:
    """Flags shared by every command that builds the merge stack."""
    p.add_argument("--device", default=None, help="cuda | cpu")
    p.add_argument("--prior", choices=("wilson",), default=None,
                   help="intensity prior: wilson, one surface per state, the one that maximises "
                        "the evidence of the observations at hand (the only prior; the flag is "
                        "kept for existing scripts)")
    p.add_argument("--tether-report", action="store_true",
                   help="report the sum-of-spots tether's terms over each state's merged observations "
                        "in merged.metrics.json; the fit holds all of a state's observations on the "
                        "device at once")
    p.add_argument("--no-bg-mean-offset", action="store_true", default=False,
                   help=argparse.SUPPRESS)


def add_shared_args(p: argparse.ArgumentParser, *, out: str) -> None:
    """Every option ``torchsx.train`` and ``torchsx.merge`` both take, defined
    once so the two cannot drift apart: inputs and measurement, device and
    prior, the free set and the seed, and ``-o`` with the command's own ``out``
    help."""
    add_data_args(p)
    add_model_args(p)
    add_free_args(p)
    p.add_argument("-o", "--out", type=Path, required=True, help=out)


# ── checkpoints ────────────────────────────────────────────────────────
#
# A merge and a resumed training set up from a checkpoint the same way:
# load_checkpoint, load_prep(recipe_defaults=ckpt["data"]), build_stack(ckpt=ckpt),
# a trainer from trainer_config, then restore_checkpoint.


def load_checkpoint(path) -> dict:
    """A checkpoint of ``torchsx.train`` (``best.pt`` or ``last.pt``), on the host."""
    import torch

    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except (OSError, pickle.UnpicklingError, EOFError, RuntimeError) as exc:
        raise SystemExit(f"cannot read checkpoint {path}: {exc}") from None
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
        raise SystemExit(f"{path} is not a checkpoint of torchsx.train")
    print(f"checkpoint {path} (step {ckpt.get('best_step')}, "
          f"heldout {ckpt.get('best_heldout')})", flush=True)
    return ckpt


def checkpoint_seed(ckpt: dict) -> int:
    """The seed of the run that wrote ``ckpt``: with it a merge draws the same
    halves, and a resumed training the same validation crystals."""
    return int(((ckpt.get("data") or {}).get("training") or {}).get("config", {}).get("seed", 0))


def checkpoint_updates(ckpt: dict) -> int:
    """How many updates the checkpoint's network has had, over every run it
    was resumed through."""
    if ckpt.get("updates") is not None:
        return int(ckpt["updates"])
    return max(0, int(ckpt.get("best_step") or 0))       # written before resuming existed


def checkpoint_tether(ckpt: dict) -> tuple[tuple, float]:
    """``(terms, weight)`` of the sum-of-spots tether the checkpoint was trained with."""
    sc = ckpt.get("scale") or {}
    if "tether" not in sc:
        raise SystemExit("checkpoint does not record 'tether'; it was written by another "
                         "version of torchsx. Retrain it.")
    return tuple(sc["tether"]), float(sc.get("lam_tether", 1.0))


def trainer_config(settings: dict, **fields):
    """The :class:`~torchsx.nn.train_amortized.TrainConfig` of a CLI run: what
    training and the merge must agree on, from :func:`build_stack`'s
    ``settings``, plus the command's own ``fields``."""
    from torchsx.nn.train_amortized import TrainConfig

    return TrainConfig(**{**dict(
        posterior_max_halfwidth=settings["max_halfwidth"],
        locate_windows=(8.0, 1.0, 0.125),
        posterior_prior=settings["prior"], wilson_degree=settings["wilson_degree"],
        stream_batches=True, heldout_frac=0.05, device=settings["device"],
    ), **fields})


def restore_checkpoint(tr, prep, ckpt: dict, names=None, *, surface: bool = True) -> None:
    """Put a checkpoint's fitted state on a trainer whose stack came from
    ``build_stack(ckpt=ckpt)`` (which restores the objective's scalars and the
    detector noise): the prior's modulation, the pseudo-translation classes and
    the network's weights.  Everything per reflection is formed from the
    supplied data, as in training.

    The Wilson surface is not fitted state: every batch and every merge solves
    it on its own observations, from wherever the last solve left it.  A merge
    starts its solve at the checkpoint's surface (``surface``, see
    :func:`restore_wilson_surface`).  A training that goes on passes
    ``surface=False`` and starts as every training does, at the Wilson fit to
    its data in its own basis, the one its checkpoints record."""
    if surface:
        restore_wilson_surface(tr, prep, ckpt, names=names)
    restore_intensity_modulation(tr, prep, ckpt)
    if not surface and ckpt.get("intensity_modulation") is not None:
        # the fit of a new run under its modulation (AmortizedTrainer.set_intensity_modulation)
        for t in tr.targets:
            if tr.cfg.posterior_prior == "wilson" and t.has_basis:
                t.fit_wilson_surface()
    if (ckpt.get("scale") or {}).get("phase_classes"):
        from torchsx.merging.scale.pseudo_translation import PhaseClasses
        tr.set_phase_classes(PhaseClasses.from_definition(ckpt["scale"]["phase_classes"]))
    # Strict: a checkpoint from another version of the model fails here rather
    # than running with some of its weights silently left out.
    try:
        tr.scale.load_state_dict(ckpt["state_dict"])
    except RuntimeError as exc:
        raise SystemExit(f"checkpoint does not match this version's model; retrain it.\n{exc}")


def restore_wilson_surface(tr, prep, ckpt, names=None) -> None:
    """Install the checkpoint's Wilson surfaces on these reflections.

    A surface belongs to the network's scale convention, so a merge evaluates
    the stored basis definition on the supplied reflections and applies the
    stored coefficients, whatever reflection set they were solved on.  They are
    where each state's merge starts: it solves its own surface on all of its
    observations.  Each input state starts from the surface of the trained
    state of the same name (``names`` against the checkpoint's ``splits``), or
    of the same position when the checkpoint and the inputs carry the same
    unnamed states; any other state from the first trained state's surface.
    """
    if tr.cfg.posterior_prior != "wilson":
        return
    surface = ckpt.get("wilson_surface")
    if surface is None:
        raise SystemExit("the checkpoint carries no Wilson surface")
    coefs, trained = list(surface["coef"]), list(ckpt.get("splits") or [])
    names = list(names or [])
    chosen = []
    for k in range(len(tr.targets)):
        name = names[k] if k < len(names) else None
        if name is not None and name in trained:
            chosen.append(coefs[trained.index(name)])
        elif not names and not trained and len(coefs) == len(tr.targets):
            chosen.append(coefs[k])
        else:
            chosen.append(coefs[0])
    from torchsx.merging.priors.reciprocal_basis import ReciprocalBasis
    phi = ReciprocalBasis.from_definition(surface["basis"]).evaluate(prep.hkl_valid)
    for t, c in zip(tr.targets, chosen):
        c = c.to(t.wilson_coef.device)
        t.set_basis(phi.to(t.wilson_coef.device))
        t.set_wilson_coef(c)


def restore_intensity_modulation(tr, prep, ckpt) -> None:
    """Install the checkpoint's prior modulation (:mod:`torchsx.merging.priors.modulation`),
    evaluated on these reflections, on the trained surfaces; nothing when it has none.
    The trainer keeps its definition, so a checkpoint it writes records it again."""
    d = ckpt.get("intensity_modulation")
    if d is None:
        return
    import torch

    from torchsx.merging.priors.modulation import PhaseModulation
    mod = PhaseModulation.from_definition(d)
    log_mod = torch.as_tensor(mod.log_prior_offset(
        prep.hkl_valid.long().cpu().numpy(), (1.0 / prep.d_spacing.double() ** 2).cpu().numpy()),
        dtype=torch.float32)
    for t in tr.targets:
        t.set_modulation(log_mod.to(t.wilson_log_mod.device))
    tr.intensity_modulation = d


# Checkpoint ``kind`` markers for the corrected detection stack.
_BG_MEAN_QUAD_KIND = "SplitLogGrid+bgmean"
_BG_MEAN_LIK_KIND = "Poisson+bgmean"


def bg_mean_offset_from_ckpt(ck: dict) -> float:
    """The background-mean offset a checkpoint was trained with.

    Both ``kind`` markers have to agree: a checkpoint carrying one alone is a
    write we do not know how to interpret, and guessing would merge the model
    at the wrong background convention -- silently, at exactly the scale that
    motivated the correction.
    """
    qkind = (ck.get("quadrature") or {}).get("kind")
    lkind = (ck.get("likelihood") or {}).get("kind")
    corrected = (qkind == _BG_MEAN_QUAD_KIND, lkind == _BG_MEAN_LIK_KIND)
    if any(corrected) and not all(corrected):
        raise SystemExit(
            f"checkpoint markers disagree: quadrature {qkind!r} vs likelihood "
            f"{lkind!r}; one says the background mean was corrected and the "
            "other does not")
    lik_ck = ck.get("likelihood") or {}
    stored = lik_ck.get("bg_mean_offset")
    if any(corrected) and stored is None and not lik_ck.get("bg_mean_per_obs"):
        raise SystemExit("checkpoint marks a corrected background mean but records no bg_mean_offset")
    return float(stored or 0.0)


def _refine_geometry(args) -> bool:
    """``--refine-geometry`` / ``--no-refine-geometry``; by default on."""
    v = getattr(args, "refine_geometry", None)
    return DEFAULTS["refine_geometry"] if v is None else bool(v)


def build_stack(bundle: PrepBundle, args, *, ckpt: dict | None = None,
                verbose: bool = True, phase_classes=None):
    """Build the production model, preserving recorded checkpoint geometry.

    ``phase_classes`` gives a new model the pseudo-translation classes' phase
    features; a checkpoint restores its own."""
    import torch
    from torchsx.merging.likelihood import Poisson
    from torchsx.merging.quadrature.split_log_grid import SplitLogGrid
    from torchsx.merging.scale import AmortizedScale
    from torchsx.nn.objective import MarginalNLL

    ck = ckpt or {}
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    prep = bundle.prep  # Host residency bounds device memory independently of dataset size.
    # The predicted scatter carries every per-observation shape parameter;
    # there are no per-HKL parameters to fit, so the objective's ``params`` slot
    # is empty.
    params = None

    # A checkpoint's record decides the model; a new run takes DEFAULTS and the flags.
    enc = ck.get("encoder") or {}
    sc = ck.get("scale") or {}
    scat = ck.get("scatter") or {}

    def rec(section: dict, key: str):
        if key not in section:
            raise SystemExit(f"checkpoint does not record {key!r}; it was written by another "
                             "version of torchsx. Retrain it.")
        return section[key]

    from torchsx.merging.observations import DEFAULT_CRYSTAL_FEATURES, PROBIXI_CRYSTAL_FEATURES
    from torchsx.nn.obs_features import DISK_FEATURE, SELF_FEATURES
    if ck:
        if rec(enc, "kind") != "fold":
            raise SystemExit("checkpoint was written with another scale encoder; this version of "
                             "torchsx has the fold transformer only. Retrain it.")
        kw = dict(
            d_model=rec(enc, "d_model"),
            **{k: int(rec(enc, k)) for k in ("context_folds", "ctx_layers", "query_layers",
                                             "n_heads")},
            refine_geometry=bool(rec(enc, "refine_geometry")),
            n_components=int(rec(scat, "n_components")),
            anchor_log_k=bool(rec(sc, "anchor_log_k")), anchor_stat=rec(sc, "anchor_stat"),
            self_features=tuple(rec(sc, "self_features")),
            context_features=tuple(rec(sc, "context_features")),
            crystal_features=tuple(rec(sc, "crystal_features")),
        )
    else:
        recorded = bundle.recipe.get("disk_size") == "recorded"
        producer = ((bundle.recipe.get("measurement") or {}).get("source") or {}).get("producer")

        def flag(name):
            v = getattr(args, name, None)
            return DEFAULTS[name] if v is None else int(v)
        kw = dict(
            d_model=flag("d_model"), context_folds=flag("context_folds"),
            ctx_layers=flag("ctx_layers"), query_layers=flag("query_layers"),
            n_heads=DEFAULTS["n_heads"], refine_geometry=_refine_geometry(args),
            anchor_stat="median" if "gauge" in tether_terms(args) else DEFAULTS["gauge_anchor"],
            self_features=SELF_FEATURES + ((DISK_FEATURE,) if recorded else ()),
            crystal_features=(DEFAULT_CRYSTAL_FEATURES + PROBIXI_CRYSTAL_FEATURES
                              if producer == "probixi" else None),
        )
    if ck and sc.get("phase_classes"):
        from torchsx.merging.scale.pseudo_translation import PhaseClasses
        phase_classes = PhaseClasses.from_definition(sc["phase_classes"])
    elif ck:
        phase_classes = None
    kw.update(phase_classes=phase_classes)
    scale = AmortizedScale.from_prep(prep, **kw).to(dev)

    lik_ck = ck.get("likelihood") or {}
    bvf = lik_ck.get("bg_var_factor", bundle.bg_var_factor)
    noise_rec = ck.get("detector_noise") if ck else None
    # The source's own variance law (probixi err_a, err_b) describes the
    # model-subtracted count, and its A holds the background estimate's variance:
    # the likelihood takes no variance factor of its own.  Rows without a record
    # keep the factor this run would otherwise have used.
    probixi_noise = (((noise_rec or {}).get("config") or {}).get("kind") == "probixi" if ck
                     else getattr(args, "detector_noise", None) == "probixi")
    fallback_bvf = float(bvf)
    if probixi_noise:
        if bundle.recipe.get("background") != "model":
            raise SystemExit("--detector-noise probixi describes the model-subtracted count; "
                             "it needs the modelled background of a probixi database "
                             "(reflections.background_model)")
        rows = int(bundle.recipe.get("obs_noise_rows") or 0)
        if not rows:
            raise SystemExit("--detector-noise probixi: the input records no variance law "
                             "(reflections.err_a, err_b of a probixi database)")
        if verbose:
            print(f"  source variance law: {rows:,} of {bundle.prep.n_obs_total:,} observations",
                  flush=True)
        bvf = 0.0
    has_per_obs_bvc = bool(
        getattr(prep.obs_info, "has_bg_var_coef", False)
        or getattr(prep.obs_info, "bg_var_coef", None) is not None
    )
    bg_var_per_obs = not probixi_noise and bool(lik_ck.get("bg_var_per_obs", has_per_obs_bvc))
    no_offset = bool(getattr(args, "no_bg_mean_offset", False))
    if bg_var_per_obs:
        bg_mean_per_obs = bool(
            lik_ck.get("bg_mean_per_obs", False) if ck
            else (bundle.recipe.get("background") != "model" and not no_offset)
        )
        bg_mean_offset = 0.0
    else:
        bg_mean_per_obs = False
        # the +c mean correction applies to the annulus estimate only
        bg_mean_offset = (bg_mean_offset_from_ckpt(ck) if ck
                          else 0.0 if (bundle.recipe.get("background") == "model" or no_offset)
                          else float(bvf))
    if bg_mean_offset and float(bvf) <= 0.0:
        raise SystemExit(
            f"Background mean offset {bg_mean_offset:g} requires a positive "
            "background variance coefficient in the measurement/checkpoint recipe")
    quad = dict(ck.get("quadrature") or {})
    n_points = quad.get("n_points") or DEFAULTS["inner_points"]
    if quad and quad.get("kind") not in (None, "SplitLogGrid", _BG_MEAN_QUAD_KIND):
        raise SystemExit(f"checkpoint was trained with {quad['kind']}; these CLIs "
                         "support SplitLogGrid checkpoints only")
    obj = MarginalNLL(SplitLogGrid(n_points=int(n_points)).to(dev),
                      Poisson(bg_var_factor=float(bvf),
                              bg_mean_offset=bg_mean_offset,
                              bg_var_per_obs=bg_var_per_obs,
                              bg_mean_per_obs=bg_mean_per_obs)).to(dev)
    # Learned detector noise: a checkpoint restores what it fitted; a new run
    # builds it from --detector-noise.  auto: one global B when preparation
    # replaced the declared gain by its calibration, whose estimate is biased
    # (a global B is exactly a gain correction on the integrated sums), else none;
    # panel: A and/or B per panel (--noise-terms, panels from the stream's panel ids);
    # probixi: the variance the source records per observation, fixed.
    noise_mode = None if ck else getattr(args, "detector_noise", None)
    if noise_mode == "auto":
        selection = (bundle.recipe.get("measurement") or {}).get("gain_selection") or {}
        noise_mode = "global_B" if selection.get("selected") == "calibration" else "off"
        if verbose:
            print(f"detector noise auto: {noise_mode} (gain from "
                  f"{'calibration' if noise_mode == 'global_B' else 'input'})", flush=True)
    if noise_rec or noise_mode in ("global_B", "panel", "probixi"):
        from torchsx.merging.likelihood.detector_noise import (
            DetectorNoise,
            ProbixiNoise,
            noise_from_config,
        )
        if noise_rec:
            dn = noise_from_config(noise_rec["config"])
            dn.load_state_dict({k: torch.tensor(v, dtype=torch.float32)
                                for k, v in noise_rec["state"].items()})
            noise_mode = "checkpoint"
        elif noise_mode == "probixi":
            dn = ProbixiNoise(fallback_bvf)
        elif noise_mode == "global_B":
            dn = DetectorNoise(1, terms="B")
        else:
            if hasattr(prep, "n_panels"):
                n_groups = max(1, prep.n_panels)
            else:
                pid = prep.obs_info.panel_id
                n_groups = int(pid.max()) + 1 if pid is not None else 1
            dn = DetectorNoise(n_groups, terms=str(getattr(args, "noise_terms", "AB") or "AB"))
        obj.detector_noise = dn.to(dev)
        if verbose and isinstance(dn, ProbixiNoise):
            print(f"detector noise: {noise_mode}, the source's V = A + B S per observation "
                  f"(fixed; rows without one: lam + {dn.fallback_bvf:.4f} bg)")
        elif verbose:
            print(f"detector noise: {noise_mode}, {dn.n_groups} panel(s), "
                  f"V = A + B (lam + sig_b2), fitted terms {dn.terms}")
    elif noise_mode not in (None, "off"):
        raise ValueError(f"Unknown detector noise mode {noise_mode!r}; expected auto, off, panel "
                         "or probixi")

    # The outer grid is deliberately NOT inherited from the checkpoint.  A
    # training run may integrate on a cheaper grid than a merge should: at a
    # small n_sigma many reflections put posterior mass against the grid edge
    # in a full merge, a defect invisible during training because edge_mass is
    # computed per batch, where fewer observations leave the posterior wider.
    # The merge uses the DEFAULTS grid (n_sigma 24, k_coarse 63, m_fine 257),
    # and the checkpoint's training grid is reported, not applied.
    grid = dict(ck.get("posterior_grid") or {})
    # The flat prior (``--prior none``) was removed in 0.2.4: its posterior has
    # no upper bound and runs off the top of the finite integration grid (#24).
    # A network trained under it carries no Wilson surface, so it cannot be
    # merged under the Wilson prior either.
    ck_prior = str(grid.get("prior", "wilson"))
    if ck_prior == "none":
        raise SystemExit("this checkpoint was trained with --prior none, which torchsx 0.2.4 "
                         "removed: the flat posterior runs off the top of the integration grid "
                         "(https://github.com/HatPdotS/TorchSX/issues/24). Retrain with the "
                         "Wilson prior, or merge it with torchsx 0.2.3.")
    if ck_prior != "wilson":
        raise ValueError(f"Invalid checkpoint prior {ck_prior!r}; expected 'wilson'")
    prior = getattr(args, "prior", None) or "wilson"
    if prior != "wilson":
        raise ValueError(f"Invalid prior {prior!r}; expected 'wilson'")
    wilson_degree = int(grid.get("wilson_degree", DEFAULTS["wilson_degree"]))
    # One smooth reciprocal-space basis for the prior's Sigma(h) and the scale's
    # gauge pin, built from the prepared reflections, the median cell and the
    # space group.
    from torchsx.merging.priors.reciprocal_basis import ReciprocalBasis
    basis = ReciprocalBasis.from_hkl(
        prep.hkl_valid.long(), prep.median_cell, bundle.spacegroup, degree=wilson_degree,
    )
    settings = dict(
        device=dev, max_obs=READOUT_MAX_OBS,
        k_coarse=int(DEFAULTS["k_coarse"]),
        m_fine=int(DEFAULTS["m_fine"]),
        n_sigma=float(DEFAULTS["n_sigma"]),
        max_halfwidth=float(DEFAULTS["max_halfwidth"]),
        prior=prior,
        bg_var_factor=float(bvf),
        bg_mean_offset=float(bg_mean_offset), inner_points=int(n_points),
        detector_noise=noise_mode or "off",
        wilson_degree=wilson_degree, basis=basis,
        scatter_components=int(scale.heads.n_components),
    )
    if verbose:
        print(f"intensity prior: {prior}", flush=True)
        print(f"stack: amortised scale, "
              f"{scale.heads.n_components}-component Gaussian mixture scatter, "
              f"SplitLogGrid({n_points}), "
              f"outer {settings['k_coarse']}/{settings['m_fine']} "
              f"n_sigma {settings['n_sigma']:g}, "
              f"Poisson(bg_var={bvf:.4f}"
              + (f", bg_mean+{bg_mean_offset:.4f}" if bg_mean_offset else "")
              + f"), device {dev}", flush=True)
        if bg_mean_offset:
            print(f"  detection background mean is bg+{bg_mean_offset:.4f} "
                  f"({bg_mean_offset / float(bvf):.3f} x n_peak/n_bg); variance "
                  f"stays {bvf:.4f}*max(bg,0); raw bg still feeds the encoder, "
                  "the pooled estimator and the calibration", flush=True)
        if basis is not None:
            print(f"  smooth reciprocal basis: Chebyshev degree {wilson_degree} + "
                  f"{basis.n_aniso} invariant anisotropy tensor(s) ({bundle.spacegroup}), "
                  f"p = {basis.p}; log K anchor "
                  f"{getattr(scale, 'anchor_stat', None)}", flush=True)
        if grid:
            print(f"  (checkpoint trained on outer grid "
                  f"{grid.get('k_coarse')}/{grid.get('m_fine')} "
                  f"n_sigma {grid.get('n_sigma')}, prior {grid.get('prior')})",
                  flush=True)
    return prep, params, scale, obj, settings
