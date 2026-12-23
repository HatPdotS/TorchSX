"""Small source dispatcher. Adapters return the existing stream representation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Sequence

from torchsx.measurement import MEASUREMENT_KEY, MeasurementSpec


@dataclass(frozen=True)
class SourceInput:
    """Named files for one datasource (e.g. a CrystFEL stream or DIALS pair)."""
    kind: str
    files: Mapping[str, str | Path | Sequence[str | Path]]

    def __post_init__(self):
        object.__setattr__(self, "kind", self.kind.lower())
        norm = {}
        for k, v in self.files.items():
            if isinstance(v, (str, Path)):
                norm[k] = Path(v)
            else:
                norm[k] = tuple(Path(p) for p in v)
        object.__setattr__(self, "files", MappingProxyType(norm))


def source_input(source: str | Path | SourceInput) -> SourceInput:
    if isinstance(source, SourceInput):
        return source
    path = Path(source)
    if path.suffix == ".stream":
        return SourceInput("crystfel", {"stream": path})
    if path.suffix == ".sfx":
        return SourceInput("sfx", {"cache": path})
    if path.suffix == ".duckdb":
        return SourceInput("probixi", {"database": path})
    if path.suffix in (".expt", ".refl"):
        from torchsx.io._dials import pair_dials_path
        expt, refl = pair_dials_path(path)
        return SourceInput("dials", {"experiments": expt, "reflections": refl})
    raise ValueError(f"Cannot infer datasource from {path}; use SourceInput(kind, files).")


def _path(source: SourceInput) -> Path:
    name = {"crystfel": "stream", "sfx": "cache", "probixi": "database"}.get(source.kind)
    if name is None:
        raise ValueError(f"Unknown datasource kind {source.kind!r}")
    if set(source.files) != {name}:
        raise ValueError(f"{source.kind} requires exactly files={{'{name}': path}}")
    val = source.files[name]
    if not isinstance(val, Path):
        raise ValueError(f"{source.kind} expects a single file for {name!r}")
    return val


def _dials_pairs(source: SourceInput) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
    if set(source.files) != {"experiments", "reflections"}:
        raise ValueError("dials requires exactly files={'experiments': ..., 'reflections': ...}")
    expt = source.files["experiments"]
    refl = source.files["reflections"]
    expts = (expt,) if isinstance(expt, Path) else tuple(expt)
    refls = (refl,) if isinstance(refl, Path) else tuple(refl)
    if not expts or len(expts) != len(refls):
        raise ValueError("dials requires equal non-empty experiments and reflections lists")
    return expts, refls


def read_source(source, **kwargs):
    from torchsx.stream import SFXStream
    source = source_input(source)
    clipped = kwargs.pop("clipped", False)  # probixi only: keep clipped disks
    if source.kind == "crystfel":
        path = _path(source)
        return SFXStream.from_stream(path, **kwargs)
    if source.kind == "dials":
        expts, refls = _dials_pairs(source)
        merge_friedel = kwargs.pop("merge_friedel", True)
        spacegroup = kwargs.pop("spacegroup", None)
        n_workers = kwargs.pop("n_workers", 1)
        require_flags = kwargs.pop("require_flags", ("integrated_sum",))
        exclude_flags = kwargs.pop("exclude_flags", None)
        for key in ("cache", "max_crystals", "seed", "sequential"):
            kwargs.pop(key, None)
        if kwargs:
            raise TypeError(f"Unexpected read options: {', '.join(kwargs)}")
        dials_kw = dict(spacegroup=spacegroup, merge_friedel=merge_friedel,
                        n_workers=n_workers, require_flags=require_flags)
        if exclude_flags is not None:
            dials_kw["exclude_flags"] = exclude_flags
        return SFXStream.from_dials(expts, refls, **dials_kw)
    path = _path(source)
    # Parser-only controls have no meaning for an already parsed .sfx, but the
    # symmetry is not one of them: it decides how the cached indices are reduced.
    merge_friedel = kwargs.pop("merge_friedel", True)
    spacegroup = kwargs.pop("spacegroup", None)
    for key in ("cache", "n_workers", "max_crystals", "seed", "sequential"):
        kwargs.pop(key, None)
    if kwargs:
        raise TypeError(f"Unexpected read options: {', '.join(kwargs)}")
    if source.kind == "probixi":
        return SFXStream.from_duckdb(path, spacegroup=spacegroup, merge_friedel=merge_friedel,
                                     clipped=clipped)
    return SFXStream.load(path, merge_friedel=merge_friedel, spacegroup=spacegroup)


def inspect_source(source) -> MeasurementSpec | None:
    """Read only a stream header, DIALS .expt or .sfx JSON sidecar; never reflection tensors."""
    import json
    source = source_input(source)
    if source.kind == "dials":
        from torchsx.io._dials import read_measurement
        expts, refls = _dials_pairs(source)
        return read_measurement(expts, refls)
    path = _path(source)
    if source.kind == "crystfel":
        from torchsx.io._crystfel import read_measurement
        return read_measurement(path)
    if source.kind == "probixi":
        from torchsx.io._duckdb import read_measurement
        return read_measurement(path)
    with open(path.with_suffix(path.suffix + ".json")) as f:
        sidecar = json.load(f)
    entry = sidecar.get("metadata_schema", {}).get(f"{MEASUREMENT_KEY}/record")
    return MeasurementSpec.from_dict(entry["value"]) if entry else None
