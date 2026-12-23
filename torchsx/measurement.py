"""Measurement semantics and recipe resolution, independent of the producer.

Adapters attach this small, versioned record to the existing stream metadata.
It describes the *stored* values; conversion to photon counts happens only in
``prepare_observations``. A run is assumed to use one integration recipe.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math


MEASUREMENT_KEY = "_torchsx_measurement"
# 3: off-Bragg calibration, else a truncated normal on the negative sums; a gain the
# calibration replaced can be refined in training by one global B (--detector-noise auto).
GAIN_POLICY_VERSION = 3
DEFAULT_GAIN_TOLERANCE = 0.5
_PLANE_WARNED: set[str] = set()


@dataclass(frozen=True)
class MeasurementSpec:
    schema_version: int = 1
    producer: str = "unknown"
    producer_version: str | None = None
    integration_method: str | None = None
    integration_modifiers: tuple[str, ...] = ()
    intensity_unit: str = "unknown"
    intensity_definition: str = "unknown"
    background_unit: str = "unknown"
    background_definition: str = "unknown"
    uncertainty_definition: str = "unknown"
    # (scope: 'global' or panel name, convention, value); None means unparsed.
    gain_declarations: tuple[tuple[str, str, float | None], ...] = ()
    radii: tuple[float, float, float] | None = None
    nominal_n_peak: int | None = None
    nominal_n_bg: int | None = None
    pixel_count_definition: str = "unknown"
    upstream_corrections: tuple[str, ...] = ()
    source_files: tuple[str, ...] = ()
    provenance: tuple[tuple[str, str], ...] = ()
    unresolved: tuple[str, ...] = ()

    def __post_init__(self):
        for key in ("integration_modifiers", "upstream_corrections", "source_files", "unresolved"):
            object.__setattr__(self, key, tuple(getattr(self, key)))
        for key in ("gain_declarations", "provenance"):
            object.__setattr__(self, key, tuple(tuple(row) for row in getattr(self, key)))
        if self.radii is not None:
            object.__setattr__(self, "radii", tuple(self.radii))

    def to_dict(self) -> dict:
        # JSON-shaped, including tuples, so checkpoint/cache equality survives
        # JSON round trips without float32 conversion of recipe values.
        import json
        return json.loads(json.dumps(asdict(self)))

    @classmethod
    def from_dict(cls, record: dict) -> MeasurementSpec:
        if record.get("schema_version") != 1:
            raise ValueError(f"Unsupported measurement schema {record.get('schema_version')!r}")
        return cls(**record)

    @classmethod
    def from_metadata(cls, metadata) -> MeasurementSpec | None:
        entry = metadata.get(MEASUREMENT_KEY)
        return cls.from_dict(entry["record"]) if entry else None


def combine_measurements(specs) -> MeasurementSpec | None:
    """Retain semantics and input provenance for a homogeneous run."""
    specs = list(specs)
    if not specs or any(s is None for s in specs):
        return None
    return replace(specs[0], source_files=tuple(dict.fromkeys(
        path for spec in specs for path in spec.source_files)),
        provenance=tuple(dict.fromkeys(item for spec in specs for item in spec.provenance)))


def parse_radii(value) -> tuple[float, float, float]:
    parts = ([float(x) for x in value.replace(":", ",").split(",")]
             if isinstance(value, str) else [float(x) for x in value])
    if (len(parts) != 3 or not all(math.isfinite(x) for x in parts)
            or not 0 <= parts[0] < parts[1] <= parts[2]):
        raise ValueError(f"--int-radius wants 0 <= r_peak < r_gap <= r_bg, got {value!r}")
    return tuple(parts)


def parse_gain(value) -> str | float:
    if value is None:
        return "auto"
    if str(value) in ("trust_input", "auto", "calibrate"):
        return str(value)
    error = (f"Invalid --gain {value!r}. Expected 'auto' (default), 'trust_input', "
             "'calibrate', or a positive finite integer/float (ADU/photon).")
    try:
        gain = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(error) from exc
    if isinstance(value, bool) or not math.isfinite(gain) or gain <= 0:
        raise ValueError(error)
    return gain


def per_reflection_counts(spec: MeasurementSpec | None) -> bool:
    """Whether the source records per-reflection foreground/background pixel counts (e.g. DIALS)."""
    return spec is not None and spec.pixel_count_definition == "per_reflection"


def validate_measurement(spec: MeasurementSpec | None, *, explicit_rings: bool) -> None:
    """Gate the present likelihood by semantics, never by producer name.

    Supports both ring integration with one aperture per run (CrystFEL/probixi)
    and summation over per-reflection shoebox masks (DIALS stills/SSX).
    """
    if spec is None:  # legacy cache/reader, with an explicit historical recipe
        if explicit_rings:
            return
        raise ValueError("Measurement metadata unavailable; supply --int-radius and --gain.")
    if spec.schema_version != 1:
        raise ValueError(f"Unsupported measurement schema {spec.schema_version}")
    per_refl = per_reflection_counts(spec)
    expected = {
        "intensity_definition": "background_subtracted_sum",
        "background_definition": "local_mean_per_pixel",
        "uncertainty_definition": "supplied_sigma_of_intensity",
    }
    plane = spec.background_definition == "local_plane_at_peak"
    bad = [f"{key} is {getattr(spec, key)!r}, expected {val!r}" for key, val in expected.items()
           if getattr(spec, key) != val and not (key == "background_definition" and plane)]
    if (spec.intensity_unit, spec.background_unit) not in (("adu", "adu/pixel"),
                                                         ("photon", "photon/pixel")):
        bad.append(f"units are {spec.intensity_unit!r} and {spec.background_unit!r}, "
                   "expected 'adu' and 'adu/pixel' or 'photon' and 'photon/pixel'")
    if spec.upstream_corrections:
        bad.append(f"upstream_corrections {list(spec.upstream_corrections)} were applied, expected none")
    allowed_methods = ("summation",) if per_refl else (None, "rings")
    if spec.integration_method not in allowed_methods:
        bad.append(f"integration_method is {spec.integration_method!r}, expected {allowed_methods[-1]!r}")
    if bad:
        sources = ", ".join(spec.source_files) or "the input"
        raise ValueError(f"Unsupported measurement semantics in {sources}: " + "; ".join(bad)
                         + ". The noise model needs background-subtracted sums with "
                         "their supplied sigma.")
    if per_refl:
        if explicit_rings:
            raise ValueError("The source records per-reflection pixel counts; --int-radius does not apply.")
        return
    recipe = "-".join((spec.integration_method or "rings", *spec.integration_modifiers))
    if plane and recipe not in _PLANE_WARNED:
        # Validation runs at several stages of one run; warn once per recipe.
        import warnings
        _PLANE_WARNED.add(recipe)
        warnings.warn(
            f"Gradient background: the stream was integrated with --integration={recipe}, "
            "so CrystFEL subtracted a background plane fitted to the background ring, not "
            "the ring's mean. The noise model assumes the mean background and is used here "
            "as an approximation. For an exact match, integrate with nograd (the "
            "indexamajig default).", stacklevel=1)
    if (spec.integration_method is None or "integration_modifiers" in spec.unresolved) and not explicit_rings:
        raise ValueError("Integration recipe is unresolved; confirm the ring recipe with --int-radius.")


@dataclass(frozen=True)
class ResolvedMeasurement:
    """``radii`` is ``None`` when the source records per-reflection pixel counts.

    ``gain_table`` is a checkpoint's per-reflection gain calibration
    (``merging.hkl.background_gain``), reused instead of recalibrating.
    """
    radii: tuple[float, float, float] | None
    gain: str | float
    provenance: tuple[tuple[str, str], ...]
    overrides: tuple[str, ...] = ()
    gain_table: dict | None = None

    def to_dict(self) -> dict:
        return {"schema_version": 1,
                "radii": None if self.radii is None else list(self.radii),
                "gain": self.gain,
                "provenance": dict(self.provenance),
                "overrides": list(self.overrides)}


def resolve_measurement(spec: MeasurementSpec | None, *, radii=None, gain=None,
                        defaults: dict | None = None) -> ResolvedMeasurement:
    """Explicit values > checkpoint recipe > automatic source-gain validation.

    Gain modes remain requests for the existing preparation-time calibration.
    New checkpoints also record the numeric result, so their recipe is reusable.
    """
    d = defaults or {}
    checkpoint_gain = (d.get("measurement") or {}).get("gain_adu_per_photon", d.get("gain"))
    source_radii = spec.radii if spec else None
    checkpoint_radii = d.get("radii")
    explicit_rings = radii is not None or checkpoint_radii is not None
    gain_table = None
    if per_reflection_counts(spec):
        validate_measurement(spec, explicit_rings=explicit_rings)
        resolved_radii = None
        if gain is None:
            gain_table = (d.get("measurement") or {}).get("gain_table")
            if gain_table is not None:
                checkpoint_gain = "auto"
    else:
        resolved_radii = radii if radii is not None else (
            checkpoint_radii if checkpoint_radii is not None else source_radii)
        if resolved_radii is None:
            raise ValueError("Integration radii unavailable; supply --int-radius R_PEAK,R_GAP,R_BG.")
        resolved_radii = parse_radii(resolved_radii)
        from torchsx.merging.hkl.noise import _crystfel_pixel_counts
        if min(_crystfel_pixel_counts(*resolved_radii)) <= 0:
            raise ValueError("--int-radius must define nonempty peak and background masks.")
        validate_measurement(spec, explicit_rings=explicit_rings)
    resolved_gain = parse_gain(gain if gain is not None else checkpoint_gain)
    legacy_stream_request = spec is None and resolved_gain == "trust_input"
    if resolved_gain == "trust_input" and not legacy_stream_request and (spec is None or (
            spec.intensity_unit != "photon" and not spec.gain_declarations)):
        raise ValueError("Detector gain unavailable; supply --gain (ADU/photon), auto or calibrate.")
    provenance = (
        ("radii", "per_reflection" if resolved_radii is None
                  else "explicit" if radii is not None
                  else "checkpoint" if checkpoint_radii is not None else "source"),
        ("gain", "explicit" if gain is not None else "checkpoint" if checkpoint_gain is not None else "source"),
    )
    overrides = []
    if source_radii is not None and resolved_radii != source_radii:
        overrides.append(f"radii {source_radii} from source -> {resolved_radii}")
    if gain is not None and checkpoint_gain is not None and parse_gain(gain) != parse_gain(checkpoint_gain):
        overrides.append(f"checkpoint gain {checkpoint_gain} -> {resolved_gain}")
    if resolved_gain not in ("trust_input", "auto") and spec and spec.gain_declarations:
        overrides.append(f"source gain declarations overridden by {resolved_gain}")
    return ResolvedMeasurement(resolved_radii, resolved_gain, provenance, tuple(overrides), gain_table)


def legacy_stream_gain(core) -> float:
    """Gain of an input without a measurement specification, with a warning.

    The geometry's ``adu_per_eV`` times the mean beam energy.  The CLI resolver
    never selects this path implicitly for missing metadata.
    """
    import warnings
    warnings.warn("Legacy input has no measurement specification; using the historical "
                  "geometry-based gain, whose missing declarations cannot be checked. "
                  "Supply an explicit gain for a reproducible recipe.", stacklevel=2)
    adu_per_eV = float(getattr(core.geometry, "adu_per_eV", 1.0) or 1.0)
    gain = adu_per_eV * float(core.beam_energy.float().mean().item())
    return gain if gain > 0 else 1.0


def gain_from_measurement(spec: MeasurementSpec | None, beam_energy_eV: float) -> float:
    """Resolve one run-wide gain without inventing a missing declaration."""
    if spec is None:
        raise ValueError("Legacy input has no gain declaration; supply an explicit --gain.")
    if spec.intensity_unit == "photon":
        return 1.0
    values = []
    for scope, convention, value in spec.gain_declarations:
        if value is None or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid {scope}/{convention} gain declaration; supply --gain.")
        if convention == "adu_per_eV":
            value *= beam_energy_eV
        elif convention != "adu_per_photon":
            raise ValueError(f"Unsupported gain convention {convention!r}; supply --gain.")
        values.append(value)
    if not values or not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError("Gain/beam energy unavailable or invalid; supply --gain.")
    if not all(math.isclose(v, values[0], rel_tol=1e-6) for v in values):
        raise ValueError("Gain declarations do not resolve to one scalar; supply --gain.")
    return values[0]
