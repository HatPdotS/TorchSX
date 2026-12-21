# Frequently asked questions

## Does TorchSX resolve indexing ambiguity (e.g. $P6_3$, $P4$, $P3$)?

No. Resolve indexing ambiguity upstream (for example with CrystFEL's
`ambigator`) before passing the `.stream` to `torchsx.train` or `torchsx.merge`.

## Can a joint multi-state network leak signal between light and dark?

The scale network never receives state, delay or timepoint labels, nor Miller
indices, and each state is merged strictly from its own crystals (see
[How TorchSX works](how_it_works.md#network-architecture-and-input-contract)).
Because context intensities and crystal metadata can still correlate weakly
with acquisition period or laser-induced cell changes, architectural exclusion
is a safeguard rather than a proof. If you want a strict check on a dataset,
train on dark alone and merge light with `torchsx.merge`, or run a dark-vs-dark
null control. For how prior shrinkage affects $\Delta F$ when states have
different crystal counts or Wilson surfaces, see
[Prior shrinkage — light-minus-dark differences](prior_and_shrinkage.md#light-minus-dark-differences).

## Why are there no `I` / `SIGI` columns in the output MTZ?

To prevent downstream software from running French–Wilson a second time on
amplitudes that are already posterior estimates under the Wilson prior (see
[Getting started](getting_started.md#output-mtz-columns)). For anomalous
merges, `--no-merge-friedel` writes `F-obs(+)`, `SIGF-obs(+)`, `F-obs(-)` and
`SIGF-obs(-)`. If you need posterior intensities `I0` and `I0_sd` for custom
analysis, `AmortizedTrainer.merge(..., estimator="posterior")` returns them in
Python; `torchsx.merge-stats` uses $F^2$ when an MTZ carries amplitudes only.

## How small a dataset can TorchSX merge?

If a state has fewer training observations than one batch at `--redundancy 100`,
TorchSX warns once and uses all training crystals in each batch while keeping
the 5 % validation set held out. Check `metrics.jsonl` to confirm validation
NLL converges cleanly (`best.pt` keeps the lowest validation NLL). For small
datasets from a related crystal form or experiment, you can also merge with a
frozen checkpoint (`torchsx.merge`) or fine-tune with `--resume`.

## How should I choose `--dmin`, `--dmax` and `--steps`?

- **`--dmin`:** cut slightly beyond where usable signal ends, as in
  Partialator, and use flat $\mathrm{CC}_{1/2}$ from `torchsx.merge-stats` to
  set your refinement cutoff. On `probixi` `.duckdb` inputs, omitting `--dmin`
  defaults to the 10th percentile of the crystals' diffraction limits.
- **`--dmax`:** omit unless low-resolution reflections near the beamstop shadow
  are heavily over-subtracted.
- **`--steps`:** the default (400) scales across dataset sizes because batches
  target a fixed multiplicity (`--redundancy 100`) rather than a fraction of
  the dataset. If validation NLL is still falling at update 400, continue with
  `--resume run/last.pt`.

## What should I do about `--gain`?

Start with `--gain auto` (the default) and check the selected gain in the log
and `run.json`. `auto` keeps the stream's gain unless calibration from negative
intensities (or off-Bragg variance) disagrees by more than 50 %. If you know
the exact detector gain and calibration was disturbed by unusual background
subtraction, pass `--gain <number>` or `--gain trust_input`. For suspected
per-panel gain variation or readout noise, see `--detector-noise` in the
[command-line reference](cli.md#measurement).

## How much GPU memory and disk space do I need?

- **GPU memory:** usually under 10 GB, scaling with `--redundancy` and unique
  reflection count rather than total image count.
- **Disk:** `prepared/` uses about 56 bytes per observation (plus ~50 bytes per
  observation temporarily during staging). During merging, frozen network
  predictions are cached at ~100 bytes per observation (in RAM up to 1.5 GiB
  via `TORCHSX_MERGE_CACHE_RAM_MB`, then in `/scratch/$USER` or `$TMPDIR`).

## Do I have to delete `prepared/` when changing split files or re-indexing?

- **Changing state names, `--split-file` or `--unassigned` on the same
  streams:** no. The store holds crystals without state labels and is reused
  automatically.
- **Re-indexing or changing inputs, `--dmin`/`--dmax`, `--spacegroup`, `--gain`
  or `--int-radius`:** the store checks SHA-256 content hashes and settings and
  refuses a mismatch; point `--cache` to a new path or delete the old folder.
- **Moving unchanged stream files to another directory:** accepted
  automatically.

## Can I merge new data or many ligand soaks without retraining?

Yes. Pass a trained checkpoint to `torchsx.merge`; each state is merged on its
own crystals and solves its own empirical-Bayes Wilson surface.

## Does TorchSX run on CPU?

TorchSX is meant to run on a CUDA GPU because its core algorithms are Triton
kernels. `--device cpu` exists, though CPU runtime (or whether it runs cleanly
on CPU) has not been investigated. `torchsx.merge-stats`,
`torchsx.observation-stats` and `torchsx.SFXStream` run on CPU only.
