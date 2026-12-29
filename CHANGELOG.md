# Changelog

## Unreleased

### probixi input

- `--gain auto` takes the gain of a probixi database as it is, without estimating one. probixi measures the gain on the pixels and checks its variance law on the run's own spot-free boxes; the estimates here are for sources whose gain is only declared, and on probixi's wider disks they were biased by a factor of 4 to 10, past the 50 % tolerance, so `auto` replaced a correct gain by a wrong one. Runs on probixi databases whose gain `auto` had replaced change; `--gain calibrate` still forces the estimate. Streams are unchanged.
- `--detector-noise probixi` takes the variance of each observation from the probixi database instead of fitting one: `Var(y | S) = A + B S` for the model-subtracted count `y` at true signal `S`, from the reflection columns `err_a` (ADU²) and `err_b` (ADU per photon), converted to photons with the run's gain `g` (`A / g²`, `B / g`). A relative (`S²`) term is the scale model's scatter, not the source's. The terms are fixed. The likelihood then carries no background-variance factor (`A` holds the variance of the background estimate); a row without a positive `err_a` and `err_b` keeps the plain model with the factor the run would have used. An `err_a` below 1e-4 photons² is raised to that value. Needs the modelled background (`background_model`), the default for a probixi database. The merge inherits the mode from the checkpoint. The reader accepts probixi database schemas up to 3 (schema 2 adds `err_a`/`err_b`, schema 3 trims unused columns and adds `model_var`/`null_boxes`). The prepared store gains two fields per observation (68 bytes per record): a prepared cache of an earlier version is refused and has to be rebuilt.

### Features of the network

- Features are standardised robustly (#49): a few extreme values (beyond 10 robust SD, under 1 % of a column) are left out of the column's mean and standard deviation, a missing (non-finite) value reads as the mean, and every standardised value is clipped to ±10. A crystal with a sentinel diffraction limit no longer stretches the scale of the healthy rows or reaches the network as a thousand-sigma input that makes the gradients non-finite. A warning names the columns with clipped values. Columns without such values are standardised as before.
- A crystal whose stream gives no finite diffraction limit (`diffraction_resolution_limit = 0.00 nm^-1 or inf A`) has `resolution` NaN instead of 999 Å, from the stream parser and from the probixi database alike. The stream writer writes it back as `inf A`. Prepared stores that hold 999 Å need not be prepared again: the robust standardisation clips them.

## v0.3.0

Checkpoints and prepared stores of 0.2.x load unchanged. Scripts may need changes (`-o` of `torchsx.merge`, `--merge-friedel`, `--miss-frac`), and merged values change.

### Command line

- `-o` of `torchsx.merge` is a directory, as in `torchsx.train`, holding `merged.mtz` (`merged_STATE.mtz`), its halves, `merged.metrics.json` and `merged.resources.json` (#43). `-o merged.mtz` now makes a directory `merged.mtz/`: give `-o .` instead.
- `--merge-friedel` is removed from `torchsx.train`, `torchsx.merge` and `torchsx.stats`: merging Friedel mates is the default, `--no-merge-friedel` stays.
- `--miss-frac` is removed, with the miss component it set and the hidden detector-outlier component (`--outlier-frac`): the scatter model is the four-component Gaussian mixture alone (#48). Checkpoints trained with either component still load, and `torchsx.merge` leaves it out.

### New

- `torchsx.train --resume CKPT` trains `--steps` more updates from a `best.pt` or `last.pt`, with a new optimizer. Model and measurement settings come from the checkpoint, so options that define a new model are refused; without `--seed` the run keeps the checkpoint's seed and validation crystals. The prepared store next to the checkpoint is reused.
- The merged MTZs carry a `MULTIPLICITY` column (`MULTIPLICITY(+)` and `MULTIPLICITY(-)` with `--no-merge-friedel`), and `torchsx.merge-stats` reports the mean multiplicity per shell.

### Training with several states

`--warmup`, the validation interval and `--average-last` count updates of the run, as `--steps` always did, instead of updates per state. Runs with one state are unchanged. Before, a default run of 400 updates spent all of them in warm-up from 16 states on, was validated only at its end from 4 states on, and could average its last 80 updates. To get the old behaviour, multiply `--warmup` and `--average-last` by the number of states.

### Merged values

- The Wilson surface is solved, not trained: every training batch, and every merge, solves the coefficients that maximise the marginal likelihood of its own observations. A merge of other data, or of a state the network was not trained on, gets the prior of its own observations. The coefficients stored in older checkpoints are where the merge starts.
- The fold encoder runs its blocks in bf16 under autocast, with fused QKV projections; the geometry correction stays in float32 (#46). `TORCHSX_PEER_BF16=0` turns it off.
- The flat CC1/2 of `torchsx.merge-stats` takes each reflection's local trend from a plane through its 32 nearest reflections in reciprocal space. Halves that agree to a few percent now read close to zero in every shell instead of 0.3 to 0.7. The neighbour search is 4 to 8 times faster.

### Speed and memory

- A merge caches each crystal's predictions on its first pass and reuses them for the later passes and both halves, instead of running the encoder up to eight times per crystal (#46). The cache spills to `/scratch/$USER` or `$TMPDIR` above 1.5 GiB.
- A merge reads at most 2 million observations per batch, lowering its device memory.
- Retuned Triton posterior-node kernel: about 17% faster backward pass, 22% faster locate scan.
- Batch buffers are reused by the store, fixing host memory growth of one batch per update with torch 2.13 on aarch64, which on hosts with `zone_reclaim_mode` set slowed updates from seconds to minutes.
- The options shared by `torchsx.train` and `torchsx.merge`, and checkpoint loading, live in `torchsx.cli._pipeline`.

## v0.2.4

- `--prior none` is removed (#24). Runs with the default Wilson prior are unaffected. The flat prior was never a usable option: its posterior has no upper bound, so for weak reflections it could run off the top of the integration grid, with F at the grid ceiling and a standard deviation near zero. `--prior` accepts only `wilson` and stays for existing scripts. `torchsx.merge` refuses a checkpoint trained with `--prior none`.
- TorchRef 0.8 (`>=0.8.1,<0.9`). torchsx's use of it is unchanged: 0.8 drops the `verbose` arguments of its readers and of `ReflectionData`, which torchsx never passed, and reports through `logging` instead of `print` and `warnings`. The one visible difference is that writing the merged MTZ no longer prints TorchRef's "✓ Wrote … MTZ" summary; torchsx's own summary stays.
- A state can come from several streams: `--split` names repeat, a `--split` path may be a glob pattern, and several unnamed streams are one data set.
- `--split-file` labels the frames of any number of streams, and an event of `*` names every frame of a file.
- Patterns a split file assigns to no state no longer stop the run: by default they train the network, with their share of the updates, and are merged into nothing; `--unassigned drop` or `error` chooses otherwise.
- The prepared store carries no states; they are assigned when it is opened. Other state names, another split file or another `--unassigned` reuse the store, so `torchsx.merge` can merge a run's data into new states without preparing it again. Prepared caches of earlier versions are rebuilt.
- A frame in several states is stored once and is a member of each, instead of being prepared once per state.
- The merge's report of the sum-of-spots tether is opt-in (`--tether-report`, off by default). It fits all of a state's observations at once, at about 100 bytes of device memory each, and set the GPU peak of large merges; the merged intensities never depended on it.
- The compile dry run of the fold encoder holds one pass at a time, and an evaluation on flex attention dry-runs only the checkpointed pass it uses. Before, the dry run of the first evaluation held a plain pass with its autograd graph while it ran the checkpointed one, and set the device memory peak of training.
- `SFXStream.completeness()` and `.multiplicity()` work again: they imported a TorchRef module that does not exist and failed on every call. Both now count unique reflections in the stream's space group with Friedel mates merged, whether or not the stream was symmetrized; completeness leaves out systematic absences, and the shells are equal in `1/d^3` over the observed resolution range in the median cell.

## v0.2.3

- torch 2.7 to 2.14 instead of 2.9 only: on 2.11 to 2.13 the fold encoder compiles with inductor's coalescing analysis and mix-order reduction off, the two passes that fail on it.
- The fold encoder is compiled on its first block before training or merging; where torch cannot compile it, it runs uncompiled with a warning, and `training_summary.json` records `compiled`.

## v0.2.2

- Pin torch 2.9, the version the compiled fold encoder is known to train with. 0.2.1 only excluded torch 2.13, so it installs torch 2.12.1; torch 2.11 fails as well. On 0.2.1, `pip install "torch==2.9.*"` pins it by hand.

## v0.2.1

- Exclude torch 2.13: its compiler fails on the fold encoder's backward pass (`InductorError: CantSplit ... not divisible by ...`) on any GPU. Without the upgrade, `TORCHSX_PEER_COMPILE=0` avoids it, at some speed.

## v0.2.0

Nothing is backwards compatible with 0.1.0: retrain, and rebuild prepared caches.

- Fold transformer scale encoder with per-crystal geometry correction (#9, #16)
- Sum-of-spots tether: merged intensities follow the sum of the spots at every resolution (#12)
- Pseudo-translation search on by default: structured Wilson prior and phase classes for tNCS and lattice translocation defects (#14)
- Mean of the last updates when training oscillates (`--average-last`, #15)
- Four-component Gaussian-mixture scatter model (#10)
- probixi DuckDB runs as input (Ryan O'Dea, #7)
- On-disk prepared store: training and merging read batches from disk (#3)
- `torchsx.merge-stats` takes run directories and reports flat CC1/2 (#4, #11)

## 0.1.0 (2026-10-12)

Initial public release.
