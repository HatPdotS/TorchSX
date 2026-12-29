# Command-line reference

`torchsx.train` trains the scaling network on one or more streams and merges
them with it. `torchsx.merge` merges streams with an already trained network.
Both take the same input and measurement options.

## torchsx.train

```bash
torchsx.train STREAM --spacegroup SG -o RUN [options]
torchsx.train --split NAME=PATH --split NAME=PATH --spacegroup SG -o RUN [options]
```

### Inputs

| Option | Default | |
|---|---|---|
| `STREAM` | | CrystFEL `.stream`, a prepared `.sfx`, or a probixi `.duckdb` run (see [probixi input](#probixi-input)). Several streams form one data set. |
| `--split NAME=PATH` | | A stream of the state `NAME`; repeatable. Streams of the same name form one state, and `PATH` may be a quoted glob pattern. Each state is merged on its own. |
| `--split-file FILE` | | States for the frames of the streams (see [States](#states)). |
| `--unassigned` | `train` | Patterns `--split-file` assigns to no state: `train` on them without merging them, `drop` them from both, or refuse the input with `error`. |
| `--spacegroup SG` | | Space group, e.g. `'P 63'`. Required for `.stream` input. |
| `--dmin`, `--dmax` | all | High- and low-resolution cut in Å. |
| `--no-merge-friedel` | merge | Keep Friedel mates apart; the MTZs then carry (+) and (−) columns. |

### Measurement

| Option | Default | |
|---|---|---|
| `--int-radius R_PEAK,R_GAP,R_BG` | from the stream | The integration radii in pixels, as given to indexamajig. |
| `--gain` | `auto` | Detector gain in ADU per photon (see [Gain](#gain)). |
| `--detector-noise` | `off` | Learned detector variance A + B (λ + σ<sub>b</sub>²): `auto` fits one global B when the gain was calibrated, `panel` fits it per detector panel. `probixi` takes the variance A + B S of each observation from a probixi database (`err_a`, `err_b`), fixed, with its modelled background. |
| `--noise-terms` | `AB` | With `--detector-noise panel`: which of A and B are fitted. B alone is a per-panel gain correction. |

### Training

| Option | Default | |
|---|---|---|
| `--steps N` | 400 | Optimizer updates in total, divided evenly over the states (see [States](#states) for patterns of no state). |
| `--resume CKPT` | | Start from the network of an earlier run's `best.pt` or `last.pt` and train `--steps` more updates (see [Continuing a run](#continuing-a-run)). |
| `--redundancy N` | 100 | Target observations per reflection in a batch. |
| `--warmup N` | 25 | Learning-rate warm-up, in updates: the first N of `--steps`, whatever the number of states. |
| `--lr-schedule` | `constant` | Learning rate after the warm-up: `constant`, or `cosine` decay to zero at the last update. |
| `--average-last N` | 5 | When the last N updates oscillate, validate, checkpoint and merge the mean of the network after each of them; 0 uses the last update alone. |
| `--prior` | `wilson` | Intensity prior: `wilson`, the only one (see [Intensity prior](#intensity-prior)). |
| `--tether TERMS` | `gauge` | Directions the likelihood leaves to the model, held at the raw counts; `none` turns it off (see [Sum-of-spots tether](#sum-of-spots-tether)). |
| `--pseudo-translation` | `auto` | Finds translational pseudo-symmetry in the data and, with a dominant translation, handles its classes of reflections; `off` skips the search (see [Pseudo-translation](#pseudo-translation)). |
| `--seed N` | 0 | Network initialization, validation crystals and batch sampling. With `--resume`: the checkpoint's seed. |
| `--device` | `cuda` if available | `cuda` or `cpu`. |

### Output

| Option | Default | |
|---|---|---|
| `-o`, `--out RUN` | | Run directory. |
| `--no-merge` | | Stop after saving the checkpoints, for a separate `torchsx.merge`. |
| `--tether-report` | off | Report the tether's terms over each state's merged observations in `merged.metrics.json` (see [Sum-of-spots tether](#sum-of-spots-tether)). |
| `--free-from FILE` | 5 % new | Copy the free set from an `.mtz` (`R-free-flags` or `FreeR_flag`), or a `.pkl` of `{(h, k, l): flag}`. |
| `--cache DIR` | `RUN/prepared` | Where the prepared observations are stored. The store depends on the inputs and the measurement settings, not on the states. With `--resume`, the store next to the checkpoint is used when there is one. |

`torchsx.train --help` lists the same options.

### How a run proceeds

1. The streams are parsed block by block, converted to photons with the
   selected gain and written to the store `prepared/`, one crystal's
   observations after the other.
2. 5 % of the crystals of the first state are held out for validation.
3. The network is trained for `--steps` updates. Each batch holds crystals of
   one state, and the states take turns: 400 updates over two states give 200
   per state.
4. Every 100 updates and at the end, the validation crystals are scored and
   the checkpoints written: `best.pt` keeps the network at the lowest
   validation loss, `last.pt` the network at the latest of these points. At a
   constant learning rate, consecutive updates scatter around the optimum.
   When the last `--average-last` updates do (each gradient points back
   against the step before it), both checkpoints hold the mean of the network
   after each of them, so the merge does not inherit that scatter; otherwise
   they hold the latest update. The window is in updates of the run, whatever
   the number of states. The validation line in the log says which. Training itself continues from the
   latest update.
5. With `best.pt`, all crystals of each state are merged into `merged.mtz`, and
   each half of the crystals into `merged_half1.mtz` and `merged_half2.mtz`.
   `merged.metrics.json` records CC<sub>1/2</sub> and R<sub>split</sub> between
   the halves.

The halves share the network. For independent merges, train two runs on
disjoint sets of patterns.

### Continuing a run

```bash
torchsx.train STREAM --resume RUN/last.pt -o RUN2 --steps 400
```

`--resume` starts from a checkpoint instead of a new network and trains
`--steps` more updates. The checkpoint holds the network and what was fitted
with it, not the optimizer: the run starts a new optimizer, with its warm-up.
`last.pt` continues from the end of a run and `best.pt` from its best
validation loss.

The checkpoint supplies what it supplies to `torchsx.merge`: the model,
the detector noise, the tether, the pseudo-translation classes
and the measurement settings. The Wilson surface is not among them: every
batch solves it on its own observations (see [Intensity prior](#intensity-prior)),
so the run starts from the Wilson fit to its data like any other. The options
that define a new model
(`--detector-noise`, `--noise-terms`, `--tether`,
`--pseudo-translation`) are therefore refused with `--resume`; the input,
measurement and training options work as in any run. The streams are given
again and may be the same data, more of it, or other states.

Without `--seed` the run takes the checkpoint's seed and so holds out the same
validation crystals; with another seed it would validate on crystals the
network has trained on, and says so. Batches are drawn on from where the
checkpoint's run had come to, not over the same ones again. The validation of
the starting network counts for `best.pt`, so `best.pt` is never worse on the
validation crystals than the checkpoint the run started from. `run.json`
records the checkpoint and the number of updates its network has had.

Give a new run directory to keep the earlier run's checkpoints and merge: with
the same directory, `best.pt`, `last.pt` and the merged files are replaced.
The prepared store next to the checkpoint is reused, so the data are not
prepared again.

## torchsx.merge

```bash
torchsx.merge RUN/best.pt STREAM -o OUT
torchsx.merge RUN/best.pt --split dark=dark.stream --split light=light.stream -o OUT
```

Merges the given streams with a trained network. The checkpoint supplies the
network, the measurement settings (radii, gain, detector noise) and the seed
for the halves; each state's Wilson surface is solved on the observations
being merged (see [Intensity prior](#intensity-prior)); `--int-radius`, `--gain` and
`--no-merge-friedel` override them. `--tether-report` adds the tether's report. The streams can be the training data, more
data from the same experiment, or other states. Merging the training data
reproduces the merge written by `torchsx.train`.

`-o` is a directory, as in `torchsx.train`. With one state it gets `merged.mtz`, its two halves and
`merged.metrics.json`. With several states each gets its own set:
`merged_dark.mtz`, `merged_dark_half1.mtz`, and so on. `merged.resources.json`
records the time and GPU memory of each phase.

The network is run once per crystal: its predictions are kept from the first
pass over the data and reused by the later passes and both halves.

## States

States are subsets of the data that share the network but are merged
separately, typically light and dark. The state label is not an input to the
network.

```bash
torchsx.train --split dark=dark.stream --split light=light.stream \
  --spacegroup 'P 63' --dmin 2.0 -o joint/
```

A state can come from several streams: repeat its name, or give a glob
pattern, quoted so that the shell leaves it to TorchSX. Several streams without
a name are one data set.

```bash
torchsx.train --split dark=run1.stream --split dark=run2.stream \
  --split light='light_runs/*.stream' --spacegroup 'P 63' --dmin 2.0 -o joint/
torchsx.train run1.stream run2.stream --spacegroup 'P 63' --dmin 2.0 -o pooled/
```

The frames of one or more streams can instead be divided with `--split-file`,
either a CrystFEL custom-split file (the one partialator takes as
`--custom-split`) or a `.pt` tensor with one integer label per crystal after
the resolution cut (−1: no state):

```bash
torchsx.train run1.stream run2.stream --split-file states.split \
  --spacegroup 'P 63' --dmin 2.0 -o joint/
```

A custom-split file has three columns, `filename event dataset`:

```
/data/run1.h5  //0  dark
/data/run1.h5  //1  light
/data/run2.h5  *    light      # every frame of run2.h5
```

An event of `*` names every frame of the file. A frame listed under several
dataset names is a member of each of those states: it is stored once, drawn
into the batches of each and merged into each, so states may overlap or
contain one another (every light frame next to each delay, say). A repeated
identical row counts once. States from a split file are ordered by name,
states from `--split` in the order first given. The first state supplies the
validation crystals, which are held out of the training of every state.

Patterns the split file assigns to no state are kept by default
(`--unassigned train`): the state label is not an input to the network, so
they train it like any other pattern, and they are merged into no MTZ. Their
batches take the share of the updates that they have of the training crystals,
spread evenly over the run; the states take turns over the rest. With 400
updates, two states and a tenth of the crystals unassigned, that is 40 updates
on the unassigned patterns and 180 per state. `--unassigned drop` neither
trains on them nor merges them, and `--unassigned error` stops when there are
any. `torchsx.merge` takes the choice from the checkpoint.

The prepared store holds every crystal of the inputs once and no state; the
states are assigned each time it is opened. The same streams with other names,
another split file or another `--unassigned` therefore reuse the store, in
`torchsx.train` and in `torchsx.merge`:

```bash
torchsx.merge joint/best.pt combined.stream --split-file by_delay.split -o by_delay/
```

This merges the training data into the states of `by_delay.split` without
preparing it again. Every state has the Wilson surface of its own
observations, whether or not the network was trained with it. Because the store holds all crystals,
dropped patterns still count in what is formed from the whole store before
training: the reflection list, the gain calibration and the start values.

## probixi input

A probixi database carries what a stream cannot, and its presence switches
this on; a checkpoint keeps what it was trained with:

- the integration radii and gain of the run, from its `integration` and
  `calibration` tables; the calibration's probixi version, schema version and
  noise-model settings are recorded as provenance, and a database whose schema
  is newer than this TorchSX supports is refused;
- every predicted reflection, including the disks the stream writer drops
  because the mask, the frame edge or a neighbouring disk clipped them, with
  the background summed over the pixels actually integrated (`n_pixels`),
  which the scale network also sees;
- the noise model's background under each disk (`background_model`) in place
  of the annulus mean, with its measured variance in place of the ring's
  Poisson law and no mean correction; the intensity is re-referenced so that
  intensity plus background stays the measured count;
- the run's per-crystal diagnostics in the network's crystal head: the frame's
  fluence scale, enrichment, bright and indexed peak counts, the indexing
  rmsd, mosaicity, profile radius and peak resolution;
- when the frames' photon energies differ, the Ewald offsets at each image's
  own wavelength rather than the median one.

Without `--dmin`, a probixi database is cut at the 10th percentile of its
crystals' diffraction limits, so shells with no signal do not enter the merge
or its statistics.

A custom-split file names a database's frames as CrystFEL does, `filename //event`.

## Gain

TorchSX models the data in photons, so the gain matters: a wrong gain
misstates the counting noise. `--gain` takes:

| Value | |
|---|---|
| `auto` | Estimate the gain from the data and compare it with the gain in the stream. Keep the stream's gain unless the two differ by more than 50 %. For a probixi database, use its gain without an estimate. |
| `trust_input` | Use the stream's gain. |
| `calibrate` | Use the estimate; fail if there is none. |
| a number | Use this gain in ADU per photon. |

The estimate fits a truncated normal to the core of the negative integrated
intensities, whose spread is set by the counting noise. It is biased, hence
the 50 % tolerance. `auto` uses the stream's gain when no estimate is possible and the
estimate when the stream has no gain. The selected gain and the reason for it
are printed and recorded in `run.json`.

A probixi database records the gain probixi measured on the pixels, and its
error model is checked against the run's own spot-free boxes, so `auto` takes
that gain as it is. The estimate assumes CrystFEL's small peak mask and is
biased on probixi's wider disks. `calibrate` still forces it.

Integration radii come from `--int-radius`, else the checkpoint, else the
indexamajig command recorded in the stream. Omitted indexamajig options take
their CrystFEL defaults ([indexamajig manual](https://www.desy.de/~twhite/crystfel/manual-indexamajig.html)),
including radii `4,5,7`. Ring integration without centring is supported; other
integration modes are rejected. With `grad`, CrystFEL subtracts a background
plane fitted to the background ring instead of the ring's mean; TorchSX then
prints a warning and uses the mean-background noise model as an approximation.

## Free set

Each MTZ carries `R-free-flags` (0 = free, 1 = work). By default 5 % of the
reflections are drawn with a fixed seed, independent of `--seed`. To compare
refinements of different merges, give them the same free set with
`--free-from earlier.mtz`. Friedel mates always share a flag.

## Intensity prior

Each state has a Wilson prior whose mean intensity is a
smooth surface over reciprocal space: Chebyshev polynomials in resolution plus
the anisotropy terms of the space group. Its coefficients are the ones under
which the observations at hand are most probable, by the same marginal
likelihood the network is trained on. Every training batch solves them on its
own observations, and a merge on all observations of the state: a few Newton
steps on the reflections' likelihood curves, starting from a Wilson fit to the
data. The surface is not a trained quantity, so a merge of other data, or of
other states, has the prior of those data. With fewer than 50 observed
reflections per coefficient the surface stays at the Wilson fit.

`--prior wilson` is the only choice; the flag stays so existing scripts run.
The flat prior, `--prior none`, was removed in 0.2.4: its posterior has no
upper bound, so for weak reflections it could run off the top of the finite
integration grid ([#24](https://github.com/HatPdotS/TorchSX/issues/24)). The
Wilson prior closes the posterior off and is not affected. `torchsx.merge` refuses
a checkpoint trained with it; retrain, or merge it with torchsx 0.2.3.

## Sum-of-spots tether

The likelihood sees an observation through the product of its scale and the
reflection's intensity, so a smooth rescaling of every reflection's scale
against its intensity leaves the fit unchanged. Something has to fix it. The
raw counts do: the observations of a reflection in still images sample the
rocking curve evenly, so the mean of their scales is the rocking-curve integral,
the sum of the reflection's spots, which depends on no model. The tether holds
the model to it, as a term in the training loss computed from each batch alone.
Unlike the intensity prior it does not weaken as the data grow; at its minimum
every term is where the counts put it.

| Term | Holds |
|---|---|
| `gauge` | The rocking-curve integral of the scale is the same at every resolution and in every direction. The merged intensities keep the fall-off of the integrated intensities. |

With `--tether none` the smooth common mode of the log scale is projected out of
every batch instead, which pins its geometric rather than its arithmetic mean.

With `--tether-report`, `merged.metrics.json` reports every term over each
state's merged observations (`tether`), whichever terms the network was trained
with. The report is a check only; the merged intensities do not depend on it.
It fits all of a state's observations at once, at about 100 bytes of device
memory each, so it is off by default. `torchsx.merge` takes the terms from the
checkpoint.

## Model

Each observation's scale and scatter distribution are predicted from its own
geometry and from the other observations of its crystal. The crystal's
observations are split into five folds, and the crystal is encoded once per
fold with the measurements of that fold hidden: its observations attend to
each other, the crystal's orientation and photon energy are corrected from
them, and every hidden observation is read out from the encoding in which it
is hidden. For every observation whose measurement it sees, the network reads
its intensity relative to the mean of its reflection over the whole input, and
the log of that mean. The scatter distribution is a mixture of four Gaussians in
log scale. The detector term is
Poisson counting on the spot and the background estimate.

## Pseudo-translation

For crystals with translational NCS, a lattice translocation defect or
stacking faults. A translation `t` relating parts of the crystal makes a
reflection's mean intensity, and how it is recorded, depend on its phase `h·t`.
In each resolution shell the reflections then form classes: some much stronger
than the shell's mean and some much weaker, some recorded as sharp spots and
some spread along the fault direction.

By default (`--pseudo-translation auto`) training first looks for such
translations in the data: the Patterson function of the normalised plain
means, its significant off-origin peaks refined, harmonics `n·t` of a stronger
translation placed exactly. The run log lists each translation with the
amplitude of the intensity modulation it implies. A translation is used when it
dominates: an amplitude of at least 0.1 and three times that of any other
translation that is not one of its harmonics; its harmonics with an amplitude
of at least 0.1 are used with it. A copy of the whole structure gives such a
peak; the interatomic vectors of a small structure give several peaks of
similar height, and none is used. Data with fewer than 1,000 observed
reflections are not searched.

With a translation in use, three things follow the classes it makes, with
`c(h) = cos 2π h·R t` averaged over the point group:

- **The prior.** The Wilson prior's mean is the smooth surface times a
  modulation `g(h)`, fitted to the plain means before training: per resolution
  shell, the amplitude of each translation's `c(h)`, then a non-decreasing
  link.
- **The network.** The scale model reads each observation's `c(h)`, so each
  class can have its own rocking curve, and each crystal its own class pattern.
- **The tether.** A `phase` term holds the arithmetic mean of K in every class
  (equal-count bins of the `c(h)`) and along low-order trends in resolution, so
  the brightness of every class is its sum of spots, whatever the network makes
  of the features.

The three belong together: with class features, a prior whose mean ignores the
classes pulls every class toward the shell's mean through the scatter shape,
and the tether's phase term needs the tether (`--tether none` is refused for
such data). Without a translation the model is unchanged. `torchsx.merge` takes
the modulation and the classes from the checkpoint.

## Cache and reproducibility

The prepared observations are stored in `--cache` (default `RUN/prepared`;
`torchsx.merge` uses the checkpoint's directory, and so does
`torchsx.train --resume` when a store is there). A later run with the same
inputs and preparation settings reuses it: the store records the input
contents and settings, and a mismatch is an error rather than a silent reparse.
Moved but identical files are accepted. For changed inputs, give a new
`--cache` path; other states or split assignments reuse the store (see
[States](#states)).

The store holds the observations on disk; host memory holds the crystal and
reflection tables and a few batches. Preparation reads the streams in blocks
into a temporary file next to the store, and training and merging read one
batch of crystals at a time, the next while the current one is computed. The
store needs about 56 bytes per observation of disk space, and the temporary
file about 50 more while it is written.

A merge keeps each crystal's predictions for its later passes, at about 100
bytes per observation: in host memory up to 1.5 GiB
(`TORCHSX_MERGE_CACHE_RAM_MB`), beyond that in an unlinked temporary file in
`/scratch/$USER`, else `$TMPDIR` or the system's temporary directory, which
needs that much free space while the merge runs.

While it is built, the store stages in `CACHE.raw` and `CACHE.partial` next to
it. A directory of either name that an interrupted build left behind is
replaced; any other directory of that name stops the run before parsing, and
its contents are left as they are.

`run.json` records the resolved settings: inputs, measurement, gain and its
reason, model, learning rates and schedule. `--seed` fixes network
initialization and batch sampling; `torchsx.merge` reuses the run's seed for
the halves unless `--seed` is given. Parsing uses up to eight CPU workers
within the allocation.
