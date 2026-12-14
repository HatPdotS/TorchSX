# Changelog

## v0.3.0

Checkpoints and prepared stores of 0.2.x load unchanged, but scripts may need changes: `-o` of `torchsx.merge` is now a directory and `--merge-friedel` is gone. With several states, the default schedule of `torchsx.train` is shorter in warm-up and averaging and validates more often. Merged values change: the Wilson surface is solved on the data at hand and the fold encoder runs in bf16.

### Command line

- `-o` of `torchsx.merge` is a directory, as in `torchsx.train`, and gets the same files: `merged.mtz` (`merged_STATE.mtz`), its halves, `merged.metrics.json` and `merged.resources.json` (#43). Before, `-o` named the output file; a directory given as `-o` got the merges beside it, named after it and without `.mtz`. `-o merged.mtz` now makes a directory `merged.mtz/`: give `-o .` instead.
- `--merge-friedel` is removed from `torchsx.train`, `torchsx.merge` and `torchsx.stats`; merging Friedel mates is the default and `--no-merge-friedel` stays. `torchsx.merge` on a checkpoint trained with `--no-merge-friedel` keeps the mates apart and can no longer be told to merge them.

### Training with several states

The warm-up, the validation interval and `--average-last` now count updates of the run, as `--steps` always did. Runs with one state are unchanged.

- `--warmup` counts updates of the run, not updates per state: the default is 25 updates however many states there are. Before, the warm-up was 25 updates times the number of states while `--steps` is the total over all states, so it took a growing share of the run, and all of the default 400 updates from 16 states on, where the learning rate never reached its full value. Runs with one state are unchanged; with several states the warm-up is shorter, and `--warmup N` gives the old length with N = 25 × states.
- Validation and checkpoints come every 100 updates of the run, not every 100 updates per state. Before, the interval was multiplied by the number of states while `--steps` is the total over all of them, so a default run of 400 updates on four or more states was validated and checkpointed only at its end. Runs with one state are unchanged; with several states `best.pt` is chosen among more points. `run.json` records the interval as `evaluate_every`.
- `--average-last` counts updates of the run, not updates per state: the default window is the last 5 updates however many states there are. Before, it was 5 updates times the number of states, so with 16 states the checkpoints and the merge could hold the mean of the last 80 updates, a fifth of a default run. Runs with one state are unchanged; `--average-last N` gives the old window with N = 5 × states.

### New

- `torchsx.train --resume CKPT` continues from a checkpoint (`best.pt` or `last.pt`): the run starts from its network and trains `--steps` more updates with a new optimizer. The model and the measurement settings come from the checkpoint as in `torchsx.merge`, so the options that define a new model (`--miss-frac`, `--detector-noise`, `--tether`, `--pseudo-translation` and the hidden encoder options) are refused with it. Without `--seed` the run takes the checkpoint's seed and holds out the same validation crystals; batches are drawn on from where the checkpoint's run had come to; the starting network's validation counts for `best.pt`. The Wilson surface is not taken from the checkpoint: every batch solves it, from the Wilson fit to the run's data. Checkpoints record `updates`, the updates behind their weights over every run they were resumed through. The prepared store next to the checkpoint is reused.
- The merged MTZs carry a `MULTIPLICITY` column: the number of observations merged into each reflection, in the full merge and in each half. With `--no-merge-friedel` the count of each mate is in `MULTIPLICITY(+)` and `MULTIPLICITY(-)`. `torchsx.merge-stats` reads the column, or the sum of the two mates, and reports the mean multiplicity per shell.

### Merged values and statistics

- The Wilson surface is solved, not trained. Each state's surface was a set of coefficients trained with the network, at ten times its learning rate, and stored in the checkpoint for the merge. Now every training batch solves the coefficients that maximise the marginal likelihood of its own observations, and a merge solves them on all observations of the state: a few Newton steps on the reflections' likelihood curves, which the batch has computed anyway. Nothing of the prior is learned across batches, so a state the network was not trained with, or other data merged with the same network, gets the prior of its own observations instead of a stored one; the coefficients in the checkpoint are only where a merge starts. Merged values change. Checkpoints of earlier versions load unchanged: their stored surface is where the merge starts. With fewer than 50 observed reflections per coefficient the surface stays at the Wilson fit to the data. `TrainConfig.wilson_lr_mult`, `PosteriorMergeTarget.enable_evidence_prior` and `sync_evidence_prior` are gone; `PosteriorMergeTarget.solve_wilson_surface` is the solve.
- The fold encoder runs its attention blocks in bf16 throughout, not only the attention itself: activations between the blocks, the feed-forward layers and the projections are bf16 under autocast, the geometry correction stays in float32. The query, key and value projections run as one matrix product, and the flex-attention mask reads each block's key count instead of indexing the validity mask. On GPUs without bf16 (compute capability below 8) and with `TORCHSX_PEER_BF16=0` nothing changes. Checkpoints load unchanged; trained networks and merged values differ within bf16 precision.
- The flat CC1/2 of `torchsx.merge-stats` takes each reflection's local trend from a plane fitted through its 32 nearest reflections in reciprocal space, instead of the mean of its 32 nearest in direction within a fine resolution shell. Values change. Halves that share a prior and agree to a few percent now read close to zero in every shell, the lowest and the highest included, and with reflections missing; before, they read 0.3 to 0.7. Where the halves carry signal the values move by a few hundredths.
- The neighbours of the flat CC1/2 are looked up in a table of the lattice points instead of a KD-tree: the same up to ties at equal distance, and 4 to 8 times faster (1.2 s instead of 5.2 s for 170,000 reflections in P212121).

### Speed and memory

- A merge runs the network once per crystal. Its weights are frozen, so the predictions of each crystal are cached on the first pass and reused by the later locating passes, the final accumulation and the two half-data sets, which before each read the store and ran the encoder again, up to eight times per crystal. The cache stays in host memory up to 1.5 GiB and beyond that goes to an unlinked temporary file in `/scratch/$USER` or `$TMPDIR`. The merged values do not change. `TrainConfig.cache_merge_predictions` turns it off.
- A merge reads at most 2 million observations per batch (`TrainConfig.merge_max_obs_per_batch`), whatever the training batch size: accumulation is additive over batches, so large merges need less device memory and give the same values.
- The Triton kernel of the posterior nodes processes one observation per program, with 16 outer nodes per pass: the backward pass no longer spills registers (about 17% faster) and the 9-node locate scan takes one pass instead of two (about 22% faster).
- Training and merging read their batches into a few host buffers that the store reuses (`torchsx.merging.store.RecordBuffers`). A buffer returns to the store when the last tensor on it is released, in the thread that releases it. Before, a read-ahead thread allocated each batch buffer and the consumer released it; the mimalloc allocator inside torch (2.13 on aarch64) kept such a buffer resident, so host memory grew by one batch per update (1.5 GB per update at 28 million observations per batch). On hosts with `zone_reclaim_mode` set, an update then took minutes instead of seconds once the NUMA node of the process was full. The merged values do not change.

### Internal

- The options `torchsx.train` and `torchsx.merge` share, and the way both set up from a checkpoint, are defined once in `torchsx.cli._pipeline` (`add_shared_args`, `load_checkpoint`, `trainer_config`, `restore_checkpoint`). `restore_wilson_surface` and `restore_intensity_modulation` moved there from `torchsx.cli.merge_nn`.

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
