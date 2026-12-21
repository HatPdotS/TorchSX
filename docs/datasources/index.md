# Data sources

TorchSX ingests integrated serial crystallography observations through a common
source interface (`torchsx.io.sources`) and validates every input by its
measurement semantics rather than by file format alone.

## Supported data sources

| Data source | Extension | What it carries | Status |
|---|---|---|---|
| [CrystFEL](crystfel.md) | `.stream` | Ring-integrated intensities, uncertainties, per-pixel annulus backgrounds, crystal geometry, `indexamajig` command and embedded detector geometry | Supported |
| [probixi](probixi.md) | `.duckdb` | Everything in a stream plus per-disk pixel counts (`n_pixels`), clipped disks, noise-model backgrounds and variances, per-crystal diagnostics, calibration metadata and per-frame photon energies | Supported |
| `.sfx` working cache | `.sfx` + `.sfx.json` | TorchSX's columnar safetensors working format with JSON sidecar preserving the `MeasurementSpec` record, Friedel state and metadata | Supported |
| DIALS | — | Integrated reflection tables and experiments | In progress |

## What the measurement model requires

Before preparing observations, TorchSX inspects the source header or run-level
tables (without loading reflection tensors) to build a `MeasurementSpec`. The
detection likelihood requires:

- **Background-subtracted ring sums** (`intensity_definition = background_subtracted_sum`)
  with their supplied uncertainties (`sigma`).
- **Units** of ADU and ADU/pixel (or photons and photons/pixel), with no
  upstream corrections applied.
- **Integration radii** `(r_peak, r_gap, r_bg)` satisfying
  $0 \le r_{\mathrm{peak}} < r_{\mathrm{gap}} \le r_{\mathrm{bg}}$ and
  defining non-empty peak and background masks.
- **Detector gain** in ADU per photon (unless the input is already in photons).

Settings resolve in strict precedence order:

1. Explicit CLI flags (`--int-radius`, `--gain`, `--no-merge-friedel`).
2. Checkpoint recipe (when running `torchsx.merge` or `torchsx.train --resume`).
3. Source metadata recorded in the `.stream` header, `.duckdb` tables, or `.sfx.json` sidecar.

## Prepared store and states across data sources

`torchsx.train` and `torchsx.merge` prepare all supplied inputs together into a
shared on-disk store (`--cache`, default `RUN/prepared`) so every stream or
state shares one canonical reflection index:

- The store holds every crystal once and carries no state labels; states from
  `--split` or `--split-file` are assigned when the store is opened, so
  changing split assignments reuses the store without reparsing.
- Inputs are validated by SHA-256 content hash and preparation settings. Moving
  identical files is accepted; modified inputs or changed preparation settings
  require a new `--cache` path.

See [States](../cli.md#states) and
[Cache and reproducibility](../cli.md#cache-and-reproducibility) for full rules.

## Python API

`SFXStream.read` dispatches by extension (`.stream`, `.duckdb`, `.sfx`), or
you can construct a `SourceInput` explicitly:

```python
from torchsx import SFXStream, SourceInput

s_stream = SFXStream.read("indexed.stream", spacegroup="P 63")
s_db = SFXStream.read("run.duckdb", spacegroup="P 63")

# Save and reload the columnar working cache (.sfx + .sfx.json sidecar)
s_stream.save("data.sfx")
s_cached = SFXStream.load("data.sfx")
```

## Guides by data source

- [CrystFEL (`.stream`)](crystfel.md)
- [probixi (`.duckdb`)](probixi.md)
