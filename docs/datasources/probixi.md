# probixi (`.duckdb`)

TorchSX reads `probixi` DuckDB runs (`.duckdb`) directly in `torchsx.train`,
`torchsx.merge`, `torchsx.observation-stats` and `SFXStream.read`.

## Basic usage

```bash
torchsx.train run.duckdb --spacegroup 'P 63' -o out/
```

- **`--spacegroup`:** probixi's `cell` table records a lattice type and
  centering, not a space group, so pass `--spacegroup` explicitly (in Python,
  `SFXStream.from_duckdb` defaults to `P 1`).
- **`--dmin`:** optional for probixi databases. When omitted, TorchSX sets
  `--dmin` to the 10th percentile of the crystals' diffraction limits
  (`diffraction_limit_p10_A`), keeping empty high-resolution shells out of the
  merge and its statistics.
- **Custom-split files:** `--split-file` names a database's frames using the
  same `filename //event` convention as CrystFEL.

## What probixi provides beyond a `.stream`

When a run is prepared from a probixi database, TorchSX automatically enables
the additional information the database carries (a checkpoint remembers the
recipe it was trained with):

- **Integration and calibration tables.** Integration radii (`r_peak`, `r_gap`,
  `r_bg`) come from `integration`, and gain comes from `calibration.gain`
  (falling back to `integration.adu_per_photon`, then `geometry.adu_per_photon`).
  `probixi_version`, `schema_version`, `flux_variance`, `mf_threshold` and
  `tail_ratio` are stored as provenance. Databases whose `schema_version` is
  newer than TorchSX supports (currently `1`) are refused.
- **Clipped disks and recorded pixel counts (`n_pixels`).** The CLI preparation
  pipeline keeps every predicted reflection — including disks clipped by the
  detector mask, frame edge or a neighbouring disk (`n_masked`, `n_overlap`) —
  sums the background over the pixels actually integrated (`n_pixels`), and
  passes `disk_pix` as an input feature to the scale network.
- **Noise-model background (`background_model`).** Replaces the uniform annulus
  mean with the noise model's per-disk background estimate and its measured
  variance (`background_model_var`), with no mean correction; intensities are
  re-referenced so that intensity plus background remains the measured count.
- **Per-crystal and per-image diagnostics.** The crystal head reads the frame's
  fluence `scale` and `scale_sigma`, plus crystal `enrichment`, `enrich_p`,
  `n_bright`, `n_indexed`, `rmsd`, `mosaicity`, `profile_rad` and
  `peak_resolution`.
- **Per-frame photon energies.** When `frames.photon_energy_eV` varies across
  indexed frames by more than 0.01 % (`max / min > 1.0001`), Ewald offsets are
  computed at each image's own wavelength rather than the median wavelength.

## Database unit mapping

`torchsx.io._duckdb` converts probixi's mixed database units to TorchSX's
internal Å / Å⁻¹ conventions on load:

| DuckDB column | Database unit | TorchSX column / unit |
|---|---|---|
| `cell_a_A` … `cell_gamma_deg` | Å, degrees | `cell` (Å, degrees) |
| `astar_x` … `cstar_z` | nm⁻¹ *(unmarked)* | `astar`, `bstar`, `cstar` (Å⁻¹) |
| `profile_radius_nm_inv` | nm⁻¹ | `profile_rad` (Å⁻¹) |
| `diffraction_limit_nm_inv` | nm⁻¹ | `resolution` ($d_{\min}$ in Å; missing → `NaN`) |
| `peak_resolution_nm_inv` | nm⁻¹ | `peak_resolution` (Å) |

Unindexed images are omitted. Both legacy single-crystal (`frames` only) and
multi-lattice (`crystals` table) databases are supported, with dense tensor
indices ordered deterministically by `(filename, event, lattice_index)`.
Detector shifts are not recorded by probixi and are emitted as zero-valued
image columns.

## Python API

```python
from torchsx import SFXStream

# Default drops clipped disks to match probixi's stream writer:
stream = SFXStream.read("run.duckdb", spacegroup="P 63")

# Keep clipped disks (as torchsx.train / torchsx.merge do automatically):
stream_all = SFXStream.from_duckdb("run.duckdb", spacegroup="P 63", clipped=True)
```
