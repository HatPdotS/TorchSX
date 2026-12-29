# Getting started

## Install

```bash
pip install torchsx
```

Requires Python ≥ 3.10. This brings TorchRef 0.8, PyTorch, Triton, `gemmi` and
`torchsx-native`, the compiled Rust `.stream` reader for your platform.

- **GPU.** TorchSX is meant to run on a CUDA GPU: its core integrals are Triton
  kernels. `--device cpu` exists, though CPU runtime has not been investigated.
  `torchsx.merge-stats`, `torchsx.observation-stats` and `torchsx.SFXStream`
  run on CPU.
- **GPU memory** generally stays below 10 GB. It scales with the training batch
  redundancy (`--redundancy`, default 100) and the number of unique
  reflections, not with the number of images.
- **Host memory** does not scale with dataset size either. Inputs are prepared
  block by block into an on-disk store (`prepared/`, about 56 bytes per
  observation) and streamed one batch at a time with read-ahead.

From a source checkout, build the native extension first (needs Rust; see
`native/README.md`):

```bash
pip install ./native
pip install -e .
```

## Quick start

```bash
torchsx.train indexed.stream --spacegroup 'P 63' --dmin 2.0 -o run/
```

TorchSX does not resolve indexing ambiguity; on space groups whose lattice
symmetry is higher than the Laue group (such as `P 63`), run `ambigator` on the
stream first.

`torchsx.train` prepares the observations, checks the detector gain, trains the
scale network (400 updates by default) and merges the data into `run/`:

```text
run/
├── merged.mtz              merged amplitudes from all crystals
├── merged_half1.mtz        the same from one half of the crystals
├── merged_half2.mtz        ... and from the other half
├── merged.metrics.json     in-run precision: CC1/2 and R_split between the halves
├── best.pt                 the network at the lowest validation loss; it made the merges
├── last.pt                 the network at the end of training
├── prepared/               prepared observations on disk, reused by later runs
├── run.json                resolved settings
├── training_summary.json   updates, best step, run time; time and GPU memory by phase
└── metrics.jsonl           training log: one line per update and per validation
```

## Output MTZ columns

| Column | MTZ type | Content |
|---|---|---|
| `H`, `K`, `L` | `H` | Canonical Miller index; Friedel mates merged by default |
| `F-obs` | `F` | Posterior mean of the amplitude $\mathbb{E}[\sqrt{I_h}]$ |
| `SIGF-obs` | `Q` | Posterior standard deviation $\mathrm{sd}[\sqrt{I_h}]$ |
| `R-free-flags` | `I` | Refinement free set: `0` = free (5 %), `1` = work |
| `MULTIPLICITY` | `I` | Observations merged into the reflection; `MULTIPLICITY(+)` and `MULTIPLICITY(-)` with `--no-merge-friedel` |

There are no intensity columns. `F-obs` and `SIGF-obs` are already posterior
estimates of the amplitude under the Wilson prior, so they must not pass
through French–Wilson a second time; refinement and map programs (`TorchRef`,
`phenix.refine`, `REFMAC`, `PanDDA`) use them as written. To compare
refinements across merges, pass `--free-from earlier.mtz` so they share the
same free set.

With `--no-merge-friedel`, Bijvoet mates stay apart and the MTZs carry
`F-obs(+)`, `SIGF-obs(+)`, `F-obs(-)` and `SIGF-obs(-)`.

The two halves in a run directory split the crystals at merge time using the
same network; for independent halves, train two runs on disjoint sets of
images. See [Evaluating merges and diagnostics](evaluation.md).

## Light and dark states

Pass separate streams with `--split`:

```bash
torchsx.train --split dark=dark.stream --split light=light.stream \
  --spacegroup 'P 63' --dmin 2.0 -o run/
```

Or pass a CrystFEL custom-split file (`filename event dataset`, the same format
Partialator takes as `--custom-split`):

```bash
torchsx.train combined.stream --split-file states.split \
  --spacegroup 'P 63' --dmin 2.0 -o run/
```

One network is trained across all states without receiving any state label, and
each state is merged on its own (`merged_dark.mtz`, `merged_light.mtz`, each
with its halves). Patterns unassigned by `--split-file` train the network by
default and are merged into no MTZ. See [States](cli.md#states).

## Merging new data or resuming

Because the network has no per-reflection or per-crystal parameters, a trained
checkpoint can merge new streams, additional delays or new ligand soaks
directly, or serve as the starting point for further training:

```bash
# Merge with a trained checkpoint (each state solves its own Wilson surface)
torchsx.merge run/best.pt more.stream -o more/

# Continue training from a checkpoint
torchsx.train indexed.stream --resume run/last.pt -o run2/ --steps 400
```

## Diagnostics and Python API

```bash
# Score all states and halves in a run directory
torchsx.merge-stats run/

# Plot raw unmerged intensity distributions before merging
torchsx.observation-stats indexed.stream --spacegroup 'P 63' -o figures/
```

In Python, `torchsx.SFXStream` reads [CrystFEL](datasources/crystfel.md)
`.stream` and [probixi](datasources/probixi.md) `.duckdb` files with their
geometry and measurement settings (see [Data sources](datasources/index.md)):

```python
from torchsx import SFXStream

stream = SFXStream.read("indexed.stream", spacegroup="P 63")
```

For the full option list, see the [command-line reference](cli.md).
