# Frequently asked questions

## Does TorchSX resolve indexing ambiguity?

No. On space groups whose lattice symmetry is higher than the Laue group (such
as `P 63`, `P 4`, `P 3`), resolve indexing ambiguity upstream (for example with
CrystFEL's `ambigator`) before running `torchsx.train` or `torchsx.merge`.

## Can a joint multi-state network leak signal between light and dark?

The scale network never receives state, delay or timepoint labels, nor Miller
indices, and each state is merged strictly from its own crystals (see
[How TorchSX works](how_it_works.md#peer-context-and-five-fold-self-exclusion)).
Because context intensities and crystal metadata can still correlate weakly
with acquisition period or laser-induced cell changes, architectural exclusion
is a safeguard rather than a proof. For a strict check on a dataset, train on
dark alone and merge light with `torchsx.merge`, or run a dark-vs-dark null
control. See also
[Prior shrinkage — light-minus-dark differences](prior_and_shrinkage.md#light-minus-dark-differences).

## Why are there no `I` / `SIGI` columns in the output MTZ?

`F-obs` and `SIGF-obs` are already posterior amplitudes under the Wilson prior
([Getting started](getting_started.md#output-mtz-columns)). For custom analysis
that needs posterior intensities `I0` and `I0_sd`, call
`AmortizedTrainer.merge(..., estimator="posterior")` in Python;
`torchsx.merge-stats` uses $F^2$ when an MTZ carries amplitudes only.

## How small a dataset can TorchSX merge?

When a state has fewer training observations than one batch at `--redundancy`,
TorchSX warns once and uses all training crystals in each batch while keeping
the 5 % validation set held out. You can also merge small datasets directly
with a checkpoint trained on a related dataset (`torchsx.merge`) or fine-tune
with `--resume`.

## How should I choose `--dmin`, `--dmax` and `--steps`?

- **`--dmin`:** cut slightly beyond where usable signal ends, and inspect
  completeness, flat $\mathrm{CC}_{1/2}$ and prior dominance
  ([Prior shrinkage](prior_and_shrinkage.md#ordinary-cc12-versus-flat-cc12))
  when choosing a refinement cutoff. On `probixi` `.duckdb` inputs, `--dmin`
  can be omitted ([probixi](datasources/probixi.md)).
- **`--dmax`:** omit unless low-resolution reflections near the beamstop shadow
  are heavily over-subtracted.
- **`--steps`:** batches target a fixed multiplicity (`--redundancy`), so the
  default step count scales across dataset sizes; if validation NLL is still
  falling at the end, continue with `--resume run/last.pt`.

## What should I do about `--gain`?

Start with `--gain auto` (the default) and check the resolved gain in the log
and `run.json`; override with `--gain <number>` or `--gain trust_input` if you
know the exact detector gain, or see `--detector-noise` for per-panel gain
variation ([Gain](cli.md#gain)).

## How much GPU memory and disk space do I need?

GPU memory scales with `--redundancy` and unique reflection count rather than
image count (usually under 10 GB), and host RAM stays bounded by streaming
batches from the on-disk store. See [Getting started](getting_started.md#install)
and [Cache and reproducibility](cli.md#cache-and-reproducibility) for sizing
and `TORCHSX_MERGE_CACHE_RAM_MB`.

## Do I have to delete `prepared/` when changing split files or re-indexing?

No for changing `--split`, `--split-file` or `--unassigned` (or moving
unchanged streams); yes (or point `--cache` to a new path) when inputs or
preparation flags change. See
[Cache and reproducibility](cli.md#cache-and-reproducibility).

## Can I merge new data or many ligand soaks without retraining?

Yes. Pass a trained checkpoint to `torchsx.merge`; each state is merged on its
own crystals and solves its own empirical-Bayes Wilson surface.

## Does TorchSX run on CPU?

TorchSX targets CUDA GPUs via Triton kernels. `--device cpu` exists, though CPU
runtime has not been investigated; `torchsx.merge-stats`,
`torchsx.observation-stats` and `torchsx.SFXStream` run on CPU.
