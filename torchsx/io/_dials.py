"""Read DIALS still-shot integration (``.expt`` + ``.refl`` pairs) into a stream core.

Pure Python: ``.expt`` is JSON and ``.refl`` is msgpack, so neither cctbx, dxtbx
nor DIALS is needed.  Each experiment is one lattice on one still image; lattices
that share an image keep a shared image index, as in the other readers.

Both ``dials.stills_process`` outputs (with ``num_pixels.*`` and
``background.mse``, as in CXIDB 81) and modern ``xia2.ssx`` /
``dials.ssx_integrate`` outputs (single-frame zero-oscillation ``ImageSequence``
scans, per-experiment detector copies, and ``background.sum.variance`` without
``num_pixels.*`` / ``background.mse``) are supported.

**Frame.** DIALS stores the beam as ``direction`` (towards the source), so
``s0 = -direction/λ``, conventionally along −z.  TorchSX puts the beam along +z
(``merging/observations.py::_ewald_offset``).  Each crystal's reciprocal basis is
turned by the proper rotation ``R`` that takes its own ``ŝ0`` onto +z: the 180°
turn about y, ``(x, y, z) → (−x, y, −z)``, after the smallest rotation taking
``ŝ0`` onto −z.  ``R`` preserves ``|q + s0| − 1/λ``, the Ewald offset.

**Background & variance coefficient.**
DIALS stores the integrated background summed over each reflection's own
foreground mask in ``background.sum.value`` (``B``).

* When ``num_pixels.foreground`` and ``num_pixels.background_used`` are present:
  ``n_fg = num_pixels.foreground``, ``n_bg = num_pixels.background_used``, and
  ``bg_var_coef = n_fg / max(n_bg, 1)``.
* When ``num_pixels.*`` are absent (``xia2.ssx`` / ``dials.ssx_integrate``):
  ``n_fg`` is recovered from ``round(background.sum.value / background.mean)``
  where ``background.mean > 0`` (falling back to the file median where ``B = 0``),
  and ``bg_var_coef`` is recovered from
  ``max(background.sum.variance / background.sum.value - 1, 0)`` (since DIALS
  summation stores ``background.sum.variance = B · (1 + c)`` at unit gain,
  falling back to the file median where ``B = 0``).

In both cases ``background`` (per-pixel) is stored as ``B / max(n_fg, 1)`` and
``n_pixels = n_fg``, so ``I + n_pixels * background`` equals the exact raw
foreground sum ``I + B``.  The intensity is DIALS's raw summation: no Lorentz,
polarisation or detector efficiency factor is applied (those live in ``lp``/``qe``).
"""
from __future__ import annotations

import json
import math
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from torchsx._core import SFXStreamCore
from torchsx.io._metadata import StreamMetadata
from torchsx.measurement import MEASUREMENT_KEY, MeasurementSpec

#: ``hc`` in eV·Å (matches ``torchsx.geometry``).
HC_EV_A = 12398.419843320026

#: ``enum Flags`` of ``dials/src/dials/array_family/reflection_table.h``, under
#: the names ``flex_reflection_table.cc`` binds them to in Python.
FLAGS = {
    "predicted": 1 << 0,
    "observed": 1 << 1,
    "indexed": 1 << 2,
    "used_in_refinement": 1 << 3,
    "strong": 1 << 5,
    "reference_spot": 1 << 6,
    "dont_integrate": 1 << 7,
    "integrated_sum": 1 << 8,
    "integrated_prf": 1 << 9,
    "integrated": (1 << 8) | (1 << 9),
    "overloaded": 1 << 10,
    "overlapped_bg": 1 << 11,
    "overlapped_fg": 1 << 12,
    "in_powder_ring": 1 << 13,
    "foreground_includes_bad_pixels": 1 << 14,
    "background_includes_bad_pixels": 1 << 15,
    "includes_bad_pixels": (1 << 14) | (1 << 15),
    "bad_shoebox": (1 << 10) | (1 << 11) | (1 << 12) | (1 << 13) | (1 << 14) | (1 << 15),
    "bad_spot": (1 << 10) | (1 << 11) | (1 << 12) | (1 << 13) | (1 << 14) | (1 << 15),
    "used_in_modelling": 1 << 16,
    "centroid_outlier": 1 << 17,
    "failed_during_background_modelling": 1 << 18,
    "failed_during_summation": 1 << 19,
    "failed_during_profile_fitting": 1 << 20,
    "bad_reference": 1 << 21,
    "user_excluded_in_scaling": 1 << 22,
    "outlier_in_scaling": 1 << 23,
    "excluded_for_scaling": 1 << 24,
    "bad_for_scaling": (1 << 22) | (1 << 23) | (1 << 24),
    "scaled": 1 << 26,
    "excluded_for_refinement": 1 << 25,
    "bad_for_refinement": (1 << 25) | (1 << 17) | (1 << 27),
    "not_suitable_for_refinement": 1 << 27,
}

#: Missing diffraction limit is NaN (TorchSX v0.3.0+, #49).
_NO_RESOLUTION = float("nan")
_DEFAULT_PROFILE_RAD = 0.004  # Å⁻¹; CrystFEL's 0.04 nm⁻¹

_REFL_MAGIC = "dials::af::reflection_table"
# msgpack column type → (numpy dtype, values per row); DIALS writes little-endian.
_DTYPES = {
    "double": ("<f8", 1),
    "float": ("<f4", 1),
    "int": ("<i4", 1),
    "bool": ("|b1", 1),
    "std::size_t": ("<u8", 1),
    "uint64_t": ("<u8", 1),
    "int6": ("<i4", 6),
    "cctbx::miller::index<>": ("<i4", 3),
    "vec3<double>": ("<f8", 3),
}

#: Columns required in every DIALS still reflection table.
_REQUIRED_COLUMNS = (
    "id", "flags", "miller_index", "panel",
    "intensity.sum.value", "intensity.sum.variance",
    "background.sum.value", "background.mean",
    "xyzcal.px",
)
#: Optional columns decoded when present (stills_process and/or xia2.ssx).
_OPTIONAL_COLUMNS = (
    "background.sum.variance",
    "background.mse",
    "num_pixels.foreground",
    "num_pixels.background_used",
    "num_pixels.background",
)

#: Rows DIALS flags as integrated that its own background or summation step
#: failed on: with ``failed_during_background_modelling`` the plane was still
#: written but its statistics are zero and the background is unusable.
DEFAULT_EXCLUDE = (
    "dont_integrate",
    "failed_during_background_modelling",
    "failed_during_summation",
)


def pair_dials_path(path: str | Path) -> tuple[Path, Path]:
    """Pair a single ``.expt`` or ``.refl`` path with its sibling file."""
    p = Path(path)
    if p.suffix == ".expt":
        expt, refl = p, p.with_suffix(".refl")
    elif p.suffix == ".refl":
        expt, refl = p.with_suffix(".expt"), p
    else:
        raise ValueError(f"Expected a .expt or .refl file, got {p}")
    if not expt.is_file():
        raise FileNotFoundError(f"Matching DIALS experiments file not found: {expt}")
    if not refl.is_file():
        raise FileNotFoundError(f"Matching DIALS reflections file not found: {refl}")
    return expt, refl


def flag_mask(names) -> int:
    """OR of the named DIALS flags; unknown names raise."""
    unknown = [n for n in names if n not in FLAGS]
    if unknown:
        raise ValueError(f"Unknown DIALS flag(s) {unknown}; known: {', '.join(FLAGS)}")
    mask = 0
    for name in names:
        mask |= FLAGS[name]
    return mask


def list_refl_columns(path: str | Path) -> set[str]:
    """Read only the column names of a ``.refl`` table (skips column payloads)."""
    import msgpack

    present: set[str] = set()
    with open(path, "rb") as f:
        unpacker = msgpack.Unpacker(f, raw=False, strict_map_key=False, max_buffer_size=0)
        if unpacker.read_array_header() != 3 or unpacker.unpack() != _REFL_MAGIC:
            raise ValueError(f"{path}: not a DIALS reflection table")
        version = unpacker.unpack()
        if version != 1:
            raise ValueError(f"{path}: unsupported reflection table version {version}")
        for _ in range(unpacker.read_map_header()):
            key = unpacker.unpack()
            if key == "data":
                for _ in range(unpacker.read_map_header()):
                    present.add(unpacker.unpack())
                    unpacker.skip()
            else:
                unpacker.skip()
    return present


def read_table(
    path: str | Path,
    required=_REQUIRED_COLUMNS,
    optional=_OPTIONAL_COLUMNS,
) -> tuple[dict, int, dict[str, np.ndarray]]:
    """Decode the requested columns of a ``.refl``; others are skipped unread.

    Returns ``(identifiers, nrows, {name: array})``; multi-valued types are
    ``(nrows, k)``.  A missing required column raises, listing the ones present.
    """
    import msgpack

    req_set = set(required)
    wanted = req_set | set(optional)
    identifiers, nrows, data, present = {}, None, {}, []
    with open(path, "rb") as f:
        unpacker = msgpack.Unpacker(f, raw=False, strict_map_key=False, max_buffer_size=0)
        if unpacker.read_array_header() != 3 or unpacker.unpack() != _REFL_MAGIC:
            raise ValueError(f"{path}: not a DIALS reflection table")
        version = unpacker.unpack()
        if version != 1:
            raise ValueError(f"{path}: unsupported reflection table version {version}")
        for _ in range(unpacker.read_map_header()):
            key = unpacker.unpack()
            if key == "identifiers":
                identifiers = unpacker.unpack()
            elif key == "nrows":
                nrows = unpacker.unpack()
            elif key == "data":
                for _ in range(unpacker.read_map_header()):
                    name = unpacker.unpack()
                    present.append(name)
                    if name not in wanted:
                        unpacker.skip()
                        continue
                    type_name, (num, buffer) = unpacker.unpack()
                    if type_name not in _DTYPES:
                        raise ValueError(f"{path}: column {name!r} has unsupported type {type_name!r}")
                    dtype, width = _DTYPES[type_name]
                    values = np.frombuffer(buffer, dtype=dtype)
                    data[name] = values if width == 1 else values.reshape(num, width)
            else:
                unpacker.skip()
    missing = sorted(req_set - set(data))
    if missing:
        raise ValueError(f"{path}: missing DIALS column(s) {missing}; present: {sorted(present)}")
    bad = [name for name, values in data.items() if values.shape[0] != nrows]
    if bad:
        raise ValueError(f"{path}: column(s) {bad} do not have nrows={nrows} rows")
    return identifiers, nrows, data


@dataclass
class _Experiments:
    """Per-experiment arrays of one ``.expt`` (a lattice on a still image)."""
    identifier: list[str]
    filename: list[str]
    event: list[str]
    wavelength: np.ndarray  # (E,) Å
    s0_unit: np.ndarray     # (E, 3) along the incident beam
    real_space: np.ndarray  # (E, 3, 3) rows a, b, c in Å
    hall: list[str]
    ml_half_mosaicity_deg: np.ndarray
    ml_domain_size_ang: np.ndarray
    panel_names: list[str]
    panel_gains: list[float]


def _scan_is_still(scan: dict) -> tuple[bool, int | None]:
    """Return ``(is_still, frame_number)`` for a DIALS scan entry.

    Modern ``xia2.ssx`` stores stills from NeXus containers as single-frame
    ``ImageSequence`` scans with ``image_range = [k, k]`` and zero oscillation.
    """
    ir = scan.get("image_range")
    if not ir or len(ir) != 2 or ir[0] != ir[1]:
        return False, None
    props = scan.get("properties") or {}
    osc = props.get("oscillation") or scan.get("oscillation")
    osc_w = props.get("oscillation_width")
    if osc_w is not None:
        if any(abs(float(w)) > 1e-9 for w in osc_w):
            return False, None
    elif osc is not None and len(osc) >= 2 and abs(float(osc[1])) > 1e-9:
        return False, None
    return True, int(ir[0])


def _detector_panels(det: dict) -> tuple[list[str], list[float]]:
    panels = det["panels"]
    names = [p.get("name") or f"panel{i}" for i, p in enumerate(panels)]
    gains = [float(p.get("gain", 1.0)) for p in panels]
    return names, gains


def read_experiments(path: str | Path) -> _Experiments:
    """Parse a stills ``ExperimentList``; multi-frame rotation scans are refused."""
    with open(path) as f:
        doc = json.load(f)
    if doc.get("__id__") != "ExperimentList" or not doc.get("experiment"):
        raise ValueError(f"{path}: not a DIALS experiment list, or empty")
    expts = doc["experiment"]
    detectors = doc.get("detector") or []
    if not detectors:
        raise ValueError(f"{path}: no detector in experiment list")

    det0_names, det0_gains = _detector_panels(detectors[expts[0]["detector"]])
    for i, e in enumerate(expts):
        d_idx = e.get("detector")
        if d_idx is None or d_idx < 0 or d_idx >= len(detectors):
            raise ValueError(f"{path}: experiment {i} has invalid detector index {d_idx!r}")
        p_names, _ = _detector_panels(detectors[d_idx])
        if p_names != det0_names:
            raise NotImplementedError(
                f"{path}: experiment {i} detector panels differ from experiment 0"
            )

    scans = doc.get("scan") or []
    imagesets = doc.get("imageset") or []
    beams = doc.get("beam") or []
    crystals = doc.get("crystal") or []

    out = _Experiments(
        [], [], [],
        np.empty(len(expts), dtype=np.float64),
        np.empty((len(expts), 3), dtype=np.float64),
        np.empty((len(expts), 3, 3), dtype=np.float64),
        [],
        np.full(len(expts), np.nan, dtype=np.float64),
        np.full(len(expts), np.nan, dtype=np.float64),
        det0_names, det0_gains,
    )
    for i, e in enumerate(expts):
        scan_frame: int | None = None
        if e.get("scan") is not None:
            is_still, scan_frame = _scan_is_still(scans[e["scan"]])
            if not is_still:
                raise NotImplementedError(
                    f"{path}: experiment {i} is a rotation scan; only stills are supported"
                )
        elif e.get("goniometer") is not None:
            # A goniometer without a scan is ignored only if no oscillation occurred;
            # still refuse if it looks like a rotation setup without a zero-osc scan.
            raise NotImplementedError(
                f"{path}: rotation data (goniometer without still scan); only stills are supported"
            )

        imageset = imagesets[e["imageset"]]
        iset_type = imageset.get("__id__", "ImageSet")
        if iset_type == "ImageSequence" or ("template" in imageset and "images" not in imageset):
            fname = str(imageset["template"])
            if scan_frame is not None:
                event = str(scan_frame)
            else:
                idx_list = imageset.get("single_file_indices")
                if idx_list and len(idx_list) == 1:
                    event = str(idx_list[0])
                else:
                    raise NotImplementedError(
                        f"{path}: experiment {i} uses ImageSequence without a single-frame scan"
                    )
        else:
            images = imageset.get("images", [])
            index = imageset.get("single_file_indices")
            if len(images) != 1 or (index is not None and len(index) != 1):
                raise NotImplementedError(
                    f"{path}: experiment {i} refers to an imageset of {len(images)} images; "
                    "one image per imageset is supported"
                )
            fname = str(images[0])
            event = "" if index is None else str(index[0])

        beam = beams[e["beam"]]
        if beam.get("__id__", "monochromatic") != "monochromatic":
            raise NotImplementedError(f"{path}: {beam['__id__']} beam; only monochromatic is supported")
        direction = np.asarray(beam["direction"], dtype=np.float64)
        crystal = crystals[e["crystal"]]

        out.identifier.append(e.get("identifier", ""))
        out.filename.append(fname)
        out.event.append(event)
        out.wavelength[i] = beam["wavelength"]
        out.s0_unit[i] = -direction / np.linalg.norm(direction)
        out.real_space[i] = [crystal["real_space_a"], crystal["real_space_b"], crystal["real_space_c"]]
        out.hall.append(crystal["space_group_hall_symbol"])
        out.ml_half_mosaicity_deg[i] = crystal.get("ML_half_mosaicity_deg", np.nan)
        out.ml_domain_size_ang[i] = crystal.get("ML_domain_size_ang", np.nan)
    return out


def beam_to_plus_z(s0_unit: np.ndarray) -> np.ndarray:
    """Proper rotations ``(E, 3, 3)`` taking each ``ŝ0`` onto +z (see module doc)."""
    flip = np.diag([-1.0, 1.0, -1.0])  # 180° about y: −z → +z
    target = np.array([0.0, 0.0, -1.0])
    out = np.empty((len(s0_unit), 3, 3))
    for i, u in enumerate(s0_unit):
        axis = np.cross(u, target)
        s, c = np.linalg.norm(axis), float(u @ target)
        if s < 1e-12:
            first = np.eye(3) if c > 0 else flip  # already −z, or exactly +z
        else:
            k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
            first = np.eye(3) + k + k @ k * ((1.0 - c) / (s * s))
        out[i] = flip @ first
    return out


def _cell(real_space: np.ndarray) -> np.ndarray:
    a, b, c = real_space[:, 0], real_space[:, 1], real_space[:, 2]
    la, lb, lc = (np.linalg.norm(v, axis=1) for v in (a, b, c))

    def angle(u, v, lu, lv):
        return np.degrees(np.arccos(np.clip((u * v).sum(1) / (lu * lv), -1.0, 1.0)))

    return np.stack([la, lb, lc, angle(b, c, lb, lc), angle(a, c, la, lc), angle(a, b, la, lb)], axis=1)


def resolve_spacegroup(halls, spacegroup: str | None, where: str) -> str:
    """The group the crystals record; an explicit, different one raises."""
    import gemmi

    groups = {}
    for hall in dict.fromkeys(halls):
        sg = gemmi.find_spacegroup_by_ops(gemmi.symops_from_hall(hall))
        groups[hall] = sg
    found = {sg.hall if sg else None for sg in groups.values()}
    if None in found:
        odd = [h for h, sg in groups.items() if sg is None]
        if spacegroup is None:
            raise ValueError(f"{where}: Hall symbol(s) {odd} are not a tabulated setting; "
                             "pass spacegroup explicitly")
        warnings.warn(f"{where}: cannot check spacegroup={spacegroup!r} against Hall {odd}", stacklevel=3)
        return spacegroup
    if len(found) != 1:
        raise ValueError(f"{where}: crystals disagree on the space group: {sorted(groups)}")
    recorded = next(iter(groups.values()))
    if spacegroup is None:
        return recorded.hm
    try:
        explicit = gemmi.SpaceGroup(spacegroup)
    except (ValueError, RuntimeError):
        return spacegroup  # a name only torchref knows; symmetrize will check it
    if explicit.hall != recorded.hall:
        raise ValueError(f"{where}: spacegroup={spacegroup!r} but the crystals record "
                         f"{recorded.hm!r} (Hall {recorded.hall!r})")
    return spacegroup


def _decode_pair(expt_path: str, refl_path: str, require: int, exclude: int) -> dict:
    """One pair: experiments plus the kept reflection rows, with exclusion counts."""
    expts = read_experiments(expt_path)
    identifiers, nrows, table = read_table(refl_path)
    n_expt = len(expts.filename)
    ids = table["id"].astype(np.int64)
    # Older converted .expt files can have empty identifier strings even when
    # identifiers is populated or empty; use the identifier map only when non-empty
    # identifiers actually exist on both sides.
    if identifiers and any(ident != "" for ident in expts.identifier):
        row_of = {ident: i for i, ident in enumerate(expts.identifier)}
        lookup = np.full(max(identifiers) + 1, -1, dtype=np.int64)
        for key, ident in identifiers.items():
            if ident not in row_of:
                raise ValueError(f"{refl_path}: identifier {ident!r} is not in {expt_path}")
            lookup[key] = row_of[ident]
        valid = (ids >= 0) & (ids < len(lookup))
        ids = np.where(valid, lookup[np.clip(ids, 0, len(lookup) - 1)], -1)
    if (ids >= n_expt).any():
        raise ValueError(f"{refl_path}: experiment id beyond the {n_expt} experiments of {expt_path}")

    flags = table["flags"]
    reasons = Counter()
    unassigned = ids < 0
    reasons["unassigned"] = int(unassigned.sum())
    keep = ~unassigned
    for name, bit in FLAGS.items():
        if require & bit == bit and bin(bit).count("1") == 1:
            missing = (flags & np.uint64(bit)) == 0
            reasons[f"not {name}"] = int(missing.sum())
            keep &= ~missing
        if exclude & bit and bin(bit).count("1") == 1:
            hit = (flags & np.uint64(bit)) != 0
            reasons[name] = int(hit.sum())
            keep &= ~hit

    bg_sum = table["background.sum.value"][keep].astype(np.float64)
    bg_raw_mean = table["background.mean"][keep].astype(np.float64)

    has_num_pixels = (
        "num_pixels.foreground" in table
        and "num_pixels.background_used" in table
    )
    if has_num_pixels:
        n_fg = table["num_pixels.foreground"][keep].astype(np.float64)
        n_bg = table["num_pixels.background_used"][keep].astype(np.float64)
        n_bg_all = (
            table["num_pixels.background"][keep].astype(np.float64)
            if "num_pixels.background" in table
            else n_bg
        )
        bg_var_coef = n_fg / np.maximum(n_bg, 1.0)
    elif "background.sum.variance" in table:
        bg_var = table["background.sum.variance"][keep].astype(np.float64)
        pos_mean = (bg_raw_mean > 0) & (bg_sum > 0)
        inferred_nfg = np.zeros_like(bg_sum)
        if pos_mean.any():
            inferred_nfg[pos_mean] = np.maximum(np.round(bg_sum[pos_mean] / bg_raw_mean[pos_mean]), 1.0)
            med_nfg = float(np.median(inferred_nfg[pos_mean]))
        else:
            med_nfg = 1.0
        n_fg = np.where(pos_mean, inferred_nfg, med_nfg)

        pos_sum = (bg_sum > 0) & np.isfinite(bg_var)
        inferred_c = np.zeros_like(bg_sum)
        if pos_sum.any():
            inferred_c[pos_sum] = np.maximum(bg_var[pos_sum] / bg_sum[pos_sum] - 1.0, 0.0)
            med_c = float(np.median(inferred_c[pos_sum]))
        else:
            med_c = 0.0
        bg_var_coef = np.where(pos_sum, inferred_c, med_c)
        n_bg = np.where(bg_var_coef > 1e-6, np.round(n_fg / bg_var_coef), np.nan)
        n_bg_all = np.full_like(n_fg, np.nan)
    else:
        raise ValueError(
            f"{refl_path}: need either (num_pixels.foreground, num_pixels.background_used) "
            "or background.sum.variance to determine per-reflection background pixel counts"
        )

    bg_mse = (
        table["background.mse"][keep].astype(np.float64)
        if "background.mse" in table
        else np.full_like(bg_sum, np.nan)
    )

    return {
        "expts": expts,
        "nrows": nrows,
        "reasons": reasons,
        "expt": ids[keep],
        "hkl": table["miller_index"][keep],
        "panel": table["panel"][keep],
        "I": table["intensity.sum.value"][keep],
        "var": table["intensity.sum.variance"][keep],
        "background": bg_sum / np.maximum(n_fg, 1.0),
        "bg_raw_mean_px": bg_raw_mean,
        "bg_mse_px": bg_mse,
        "bg_var_coef": bg_var_coef,
        "xy": table["xyzcal.px"][keep, :2],
        "n_peak_px": n_fg,
        "n_bg_px": n_bg,
        "n_bg_all_px": n_bg_all,
        "has_bg_mse": "background.mse" in table and "num_pixels.background" in table,
    }


def read_measurement(
    experiments,
    reflections,
    require_flags=("integrated_sum",),
    exclude_flags=DEFAULT_EXCLUDE,
) -> MeasurementSpec:
    """Header-only DIALS summation semantics; reads ``.expt`` JSON + ``.refl`` column names."""
    if isinstance(experiments, (str, Path)):
        experiments = [experiments]
    if isinstance(reflections, (str, Path)):
        reflections = [reflections]
    gains: set[float] = set()
    sensor_types: set[str] = set()
    w_min, w_max = math.inf, 0.0
    halls: list[str] = []
    for path in experiments:
        with open(path) as f:
            doc = json.load(f)
        for d in doc.get("detector", []):
            for p in d["panels"]:
                gains.add(float(p.get("gain", 1.0)))
                sensor_types.add(str(p.get("type", "")))
        for b in doc.get("beam", []):
            w = float(b.get("wavelength", 0.0))
            if w > 0:
                w_min = min(w_min, w)
                w_max = max(w_max, w)
        for c in doc.get("crystal", []):
            h = c.get("space_group_hall_symbol")
            if h:
                halls.append(h)

    has_bg_mse = False
    has_num_pixels = False
    if reflections:
        cols = list_refl_columns(reflections[0])
        has_bg_mse = {"background.mse", "num_pixels.background", "num_pixels.background_used"} <= cols
        has_num_pixels = {"num_pixels.foreground", "num_pixels.background_used"} <= cols

    files = tuple(str(Path(p).resolve()) for pair in zip(experiments, reflections) for p in pair)
    provenance = [
        ("dials:intensity", "intensity.sum.value, intensity.sum.variance"),
        ("dials:background",
         "background.sum.value / num_pixels.foreground (linear2d plane after outlier rejection)"
         if has_num_pixels else
         "background.sum.value / inferred_n_fg (from background.sum.value, background.mean, background.sum.variance)"),
        ("dials:pixel_counts",
         "num_pixels.foreground, num_pixels.background_used"
         if has_num_pixels else
         "inferred from background.sum.value / background.mean and background.sum.variance"),
        ("dials:flags", f"require {','.join(require_flags) or '-'}; "
                        f"exclude {','.join(exclude_flags) or '-'}"),
        ("dials:frame", "per crystal: R(s0 -> +z) = R_y(pi) . R_min(s0 -> -z)"),
        ("dials:panel_gain", ",".join(f"{g:g}" for g in sorted(gains))),
        ("dials:has_bg_mse", "true" if has_bg_mse else "false"),
    ]
    if w_max > 0 and w_min < math.inf and w_max / w_min > 1.0001:
        provenance.append(("photon_energy", "per-frame"))
    if halls:
        try:
            sg_hm = resolve_spacegroup(halls, None, str(experiments[0]))
            provenance.append(("spacegroup", sg_hm))
        except Exception:
            pass

    # Photon-counting PADs (e.g., Eiger/Pilatus/Merlin with SENSOR_PAD & gain=1 and no
    # clipped-plane ADU mse) declare their gain directly; ADU stills (CSPAD with empty
    # panel type or bg_mse present) treat panel gain=1 as bookkeeping (unresolved).
    is_photon_pad = (
        not has_bg_mse
        and sensor_types == {"SENSOR_PAD"}
        and len(gains) == 1
        and math.isclose(next(iter(gains)), 1.0, rel_tol=1e-6)
    )
    if is_photon_pad:
        intensity_unit, background_unit = "photon", "photon/pixel"
        gain_declarations = (("global", "adu_per_photon", 1.0),)
        unresolved = ()
    else:
        intensity_unit, background_unit = "adu", "adu/pixel"
        gain_declarations = (
            (("global", "adu_per_photon", next(iter(gains))),)
            if len(gains) == 1 and not has_bg_mse else ()
        )
        unresolved = ("gain",)

    return MeasurementSpec(
        producer="dials",
        integration_method="summation",
        intensity_unit=intensity_unit,
        intensity_definition="background_subtracted_sum",
        background_unit=background_unit,
        background_definition="local_plane_at_peak" if has_bg_mse else "local_mean_per_pixel",
        uncertainty_definition="supplied_sigma_of_intensity",
        gain_declarations=gain_declarations,
        pixel_count_definition="per_reflection",
        source_files=files,
        provenance=tuple(provenance),
        unresolved=unresolved,
    )


def load_dials(
    experiments,
    reflections=None,
    *,
    require_flags=("integrated_sum",),
    exclude_flags=DEFAULT_EXCLUDE,
    spacegroup: str | None = None,
    n_workers: int = 1,
) -> SFXStreamCore:
    """Build a stream core from paired ``.expt``/``.refl`` files.

    Images are ordered by ``(filename, frame index)``, lattices by their order in the
    ``.expt`` within an image, and observations by ``(crystal, h, k, l, panel,
    fs, ss)``, so the result does not depend on the order of the pairs.  An image in
    more than one pair raises; lattices with no kept reflection are dropped.  The
    space group defaults to the one the crystals record.
    """
    if isinstance(experiments, (str, Path)):
        experiments = [experiments]
    if reflections is None:
        pairs_resolved = [pair_dials_path(p) for p in experiments]
        experiments = [str(e) for e, _ in pairs_resolved]
        reflections = [str(r) for _, r in pairs_resolved]
    else:
        if isinstance(reflections, (str, Path)):
            reflections = [reflections]
        experiments = [str(p) for p in experiments]
        reflections = [str(p) for p in reflections]
    if len(experiments) != len(reflections) or not experiments:
        raise ValueError("load_dials requires equal non-empty lists of experiments and reflections")

    require, exclude = flag_mask(require_flags), flag_mask(exclude_flags)
    jobs = [(e, r, require, exclude) for e, r in zip(experiments, reflections)]
    if n_workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(n_workers, len(jobs))) as pool:
            pairs = list(pool.map(_decode_pair, *zip(*jobs)))
    else:
        pairs = [_decode_pair(*job) for job in jobs]

    panel_names = pairs[0]["expts"].panel_names
    for (path, _, _, _), pair in zip(jobs, pairs):
        if pair["expts"].panel_names != panel_names:
            raise ValueError(f"{path}: panel names differ from {experiments[0]}")

    # --- lattices, images ----------------------------------------------
    counts = [np.bincount(p["expt"], minlength=len(p["expts"].filename)) for p in pairs]
    lattices = []  # (filename, event, pair, expt)
    for k, (pair, n) in enumerate(zip(pairs, counts)):
        ex = pair["expts"]
        lattices += [(ex.filename[i], ex.event[i], k, i) for i in np.flatnonzero(n)]
    if not lattices:
        raise ValueError(f"{experiments[0]}: no reflections pass the flag policy")
    lattices.sort(key=lambda x: (
        x[0],
        (0, int(x[1]), "") if x[1].isdigit() else (1, 0, x[1]),
        x[2],
        x[3],
    ))
    image_keys = list(dict.fromkeys((f, e) for f, e, _, _ in lattices))
    owner = {}
    for f, e, k, _ in lattices:
        if owner.setdefault((f, e), k) != k:
            raise ValueError(
                f"image {f} {e!r} appears in {experiments[owner[(f, e)]]} and {experiments[k]}"
            )
    image_of = {key: i for i, key in enumerate(image_keys)}
    image_id = np.array([image_of[(f, e)] for f, e, _, _ in lattices], dtype=np.int32)
    crystal_in_image = np.zeros(len(lattices), dtype=np.int32)
    for j in range(1, len(lattices)):
        if image_id[j] == image_id[j - 1]:
            crystal_in_image[j] = crystal_in_image[j - 1] + 1

    def per_lattice(field):
        return np.stack([getattr(pairs[k]["expts"], field)[i] for _, _, k, i in lattices])

    real = per_lattice("real_space")
    wavelength = per_lattice("wavelength")
    s0_unit = per_lattice("s0_unit")
    halls = [pairs[k]["expts"].hall[i] for _, _, k, i in lattices]
    spacegroup = resolve_spacegroup(halls, spacegroup, experiments[0])

    # Reciprocal basis in Å⁻¹ rotated into TorchSX's +z beam frame:
    # M = [a; b; c] (rows), M⁻¹ columns are a*, b*, c* (so rows of M⁻ᵀ are a*, b*, c*).
    recip_dials = np.swapaxes(np.linalg.inv(real), 1, 2)  # (C, 3, 3), rows = a*, b*, c*
    R = beam_to_plus_z(s0_unit)                           # (C, 3, 3)
    recip = np.einsum("cij,ckj->cki", R, recip_dials)     # (C, 3, 3)

    n_images = len(image_keys)
    energy = np.empty(n_images, dtype=np.float64)
    first = np.ones(n_images, dtype=bool)
    for j, i in enumerate(image_id):
        e = HC_EV_A / wavelength[j]
        if first[i]:
            energy[i], first[i] = e, False
        elif not math.isclose(energy[i], e, rel_tol=1e-9):
            f, ev = image_keys[i]
            raise ValueError(f"image {f} {ev!r}: lattices disagree on the wavelength")

    # --- observations ---------------------------------------------------
    crystal_of = [np.full(len(p["expts"].filename), -1, dtype=np.int64) for p in pairs]
    for j, (_, _, k, i) in enumerate(lattices):
        crystal_of[k][i] = j

    def gather(name):
        return np.concatenate([p[name] for p in pairs])

    cid = np.concatenate([crystal_of[k][p["expt"]] for k, p in enumerate(pairs)])
    hkl, panel, xy = gather("hkl"), gather("panel"), gather("xy")
    order = np.lexsort((xy[:, 1], xy[:, 0], panel, hkl[:, 2], hkl[:, 1], hkl[:, 0], cid))
    if np.abs(hkl).max() > np.iinfo(np.int16).max or panel.max() > np.iinfo(np.int16).max:
        raise ValueError(f"{experiments[0]}: Miller index or panel beyond int16")

    def obs(values, dtype=torch.float32):
        return torch.from_numpy(np.ascontiguousarray(values[order])).to(dtype)

    sources = {k: str(Path(experiments[k]).resolve()) for k in range(len(pairs))}
    metadata = StreamMetadata()
    metadata["image"] = {
        "filename": [f for f, _ in image_keys],
        "event": [e for _, e in image_keys],
        "source_file": [sources[owner[key]] for key in image_keys],
    }
    metadata["crystal"] = {
        "panel_names": list(panel_names),
        "expt_index": [int(i) for _, _, _, i in lattices],
    }
    spec = read_measurement(experiments, reflections, require_flags, exclude_flags)
    metadata[MEASUREMENT_KEY] = {"record": spec.to_dict()}

    reasons = sum((p["reasons"] for p in pairs), Counter())
    dropped = sum(int((n == 0).sum()) for n in counts)
    total = sum(p["nrows"] for p in pairs)
    excluded = total - len(cid)
    if excluded or dropped:
        detail = ", ".join(f"{k} {v:,}" for k, v in sorted(reasons.items()) if v)
        warnings.warn(
            f"DIALS: excluded {excluded:,} of {total:,} reflections ({detail}; a row can "
            f"have several reasons); {dropped:,} lattices without a kept reflection were dropped",
            stacklevel=2,
        )

    recip32 = torch.from_numpy(recip).float()
    core = SFXStreamCore(
        hkl=obs(hkl, torch.int16),
        I=obs(gather("I")),
        sigma=obs(np.sqrt(np.clip(gather("var"), 0.0, None))),
        background=obs(gather("background")),
        peak=torch.zeros(len(cid), dtype=torch.float32),
        fs=obs(xy[:, 0]),
        ss=obs(xy[:, 1]),
        panel_id=obs(panel.astype(np.int64), torch.int16),
        crystal_id=obs(cid, torch.int32),
        astar=recip32[:, 0].contiguous(),
        bstar=recip32[:, 1].contiguous(),
        cstar=recip32[:, 2].contiguous(),
        cell=torch.from_numpy(_cell(real)).float(),
        profile_rad=torch.full((len(lattices),), _DEFAULT_PROFILE_RAD, dtype=torch.float32),
        resolution=torch.full((len(lattices),), _NO_RESOLUTION, dtype=torch.float32),
        n_refl=torch.from_numpy(np.bincount(cid, minlength=len(lattices))).to(torch.int32),
        image_id=torch.from_numpy(image_id),
        crystal_in_image=torch.from_numpy(crystal_in_image),
        beam_energy=torch.from_numpy(energy).float(),
        # Allocated separately: aliased storage breaks .sfx saving.
        det_shift_x=torch.zeros(n_images, dtype=torch.float32),
        det_shift_y=torch.zeros(n_images, dtype=torch.float32),
        n_peaks=torch.zeros(n_images, dtype=torch.int32),
        camera_length=torch.zeros(n_images, dtype=torch.float32),
        geometry=None,
        metadata=metadata,
        spacegroup=spacegroup,
        source_path=sources[0] if len(sources) == 1 else "",
        friedel_merged=False,
    )

    n_peak_px = gather("n_peak_px")
    obs_cols = {
        "observed_hkl": core.hkl,
        "n_pixels": obs(n_peak_px, torch.float32),
        "bg_var_coef": obs(gather("bg_var_coef"), torch.float32),
        "n_peak_px": obs(np.round(n_peak_px), torch.int32),
        "bg_raw_mean_px": obs(gather("bg_raw_mean_px"), torch.float32),
    }
    if any(p["has_bg_mse"] for p in pairs):
        obs_cols["n_bg_px"] = obs(np.nan_to_num(gather("n_bg_px"), nan=0.0), torch.int32)
        obs_cols["n_bg_all_px"] = obs(np.nan_to_num(gather("n_bg_all_px"), nan=0.0), torch.int32)
        obs_cols["bg_mse_px"] = obs(gather("bg_mse_px"), torch.float32)
    core = core.with_columns("obs", **obs_cols)

    rank = {k: r for r, k in enumerate(sorted(sources, key=sources.get))}
    core = core.with_columns(
        "image",
        source_index=torch.tensor([rank[owner[key]] for key in image_keys], dtype=torch.int32),
    )
    core = core.with_columns(
        "crystal",
        source_lattice_index=core.crystal_in_image,
        ml_half_mosaicity_deg=torch.from_numpy(per_lattice("ml_half_mosaicity_deg")).float(),
        ml_domain_size_ang=torch.from_numpy(per_lattice("ml_domain_size_ang")).float(),
    )
    return core
