<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/HatPdotS/TorchSX/master/assets/torchsx-banner-dark.png">
    <img src="https://raw.githubusercontent.com/HatPdotS/TorchSX/master/assets/torchsx-banner-light.png" alt="TorchSX" width="100%">
  </picture>
</p>

<h1 align="center">A Py<ins>Torch</ins>-based scaling and merging library for serial crystallography (<ins>SX</ins>)</h1>

<div align="center">

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7+-ee4c2c.svg)](https://pytorch.org/)
[![TorchRef](https://img.shields.io/badge/TorchRef-0.8-f97316.svg)](https://github.com/HatPdotS/TorchRef)
[![CUDA](https://img.shields.io/badge/CUDA-supported-76b900.svg)](https://developer.nvidia.com/cuda-zone)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

</div>

TorchSX is a PyTorch library for scaling and merging serial crystallography
data. It trains a shared neural network to predict a scale and an asymmetric
scatter distribution for every observation from the other observations on the
same crystal, and merges each reflection by numerical posterior integration
under an empirical-Bayes Wilson prior.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/HatPdotS/TorchSX/master/assets/torchsx-overview-dark.webp">
    <img src="https://raw.githubusercontent.com/HatPdotS/TorchSX/master/assets/torchsx-overview.webp" alt="TorchSX overview: raw reflection scatter, amortized latent-scale merging (ALSM), merged noise across three systems, and tubulin light-minus-dark difference maps" width="100%">
  </picture>
</p>

**Overview of amortized latent-scale merging (ALSM).** **(1)** Raw observations
of a single reflection span orders of magnitude across crystals, with a skewed
intensity distribution described by a latent scale distribution and detection
noise. **(2)** A shared scale network predicts a scale *K* and an asymmetric
log-space scatter distribution for each observation from its crystal context
with the observation's own intensity masked; each observation's likelihood is
integrated against detection noise and combined with a Wilson prior to yield
the reflection's posterior and marginal likelihood. **(3)** Relative
noise-to-signal after merging across three datasets (small molecule, tubulin
and bacteriorhodopsin). **(4)** Light-minus-dark difference maps of
azo-combretastatin unbinding from tubulin, 1 ns after light activation
(Wranik et al.<sup>[1](#references)</sup>; 62,000 images per state, ±3–6σ),
and correlation with true ΔF against images per state.

## What it does

- **Learns an error model per observation.** One network per dataset predicts,
  for every observation, a scale *K* (partiality, pulse intensity, crystal
  volume) and an asymmetric scatter distribution describing how far the
  measurement may plausibly fall from it.
- **Never uses an observation to predict itself.** Each crystal's observations
  are split into five folds. The network reads the whole crystal once per
  fold, with that fold's measurements hidden, and predicts the hidden ones
  from their geometry and the rest of the crystal. On the way it refines the
  crystal's orientation and photon energy.
- **Merges by numerical posterior integration.** Each reflection's intensity is
  integrated out under an empirical-Bayes Wilson prior. `F-obs` and `SIGF-obs`
  are the mean and standard deviation of the posterior of |F| given all its
  observations.
- **Shares one scale network across states.** The scale network receives no
  state, delay or timepoint labels, and each state is merged strictly from its
  own crystals (architectural exclusion is a safeguard rather than a proof; see
  the [FAQ](https://github.com/HatPdotS/TorchSX/blob/master/docs/faq.md#can-a-joint-multi-state-network-leak-signal-between-light-and-dark)
  for null checks).
- **Holds the merge at the sum of the spots.** A tether keeps the mean scale
  free of trends in resolution and direction, so partiality stays in *K* and
  the fall-off of the integrated intensities stays in the merged data.
- **Handles pseudo-translation.** Translational NCS, lattice translocation
  defects and stacking faults are found in the data and modelled in the prior
  and the scale model.

TorchSX reads integrated CrystFEL `.stream` files and probixi `.duckdb` runs
and writes merged MTZs. DIALS input is in progress. TorchSX is under active
development: if something behaves unexpectedly, please open an issue on GitHub.

The output works with any refinement or map program. Refinement and difference
maps in this repo were done with [TorchRef](https://github.com/HatPdotS/TorchRef)<sup>[2](#references)</sup>.

## Documentation

The documentation lives in `docs/` and builds as a Sphinx site (`pip install -e ".[docs]"` and `make -C docs html`):

- [Getting started](https://github.com/HatPdotS/TorchSX/blob/master/docs/getting_started.md) — installation, quick start, output MTZ columns, multi-state runs and resuming.
- [How TorchSX works](https://github.com/HatPdotS/TorchSX/blob/master/docs/how_it_works.md) — conceptual overview of the generative model, fold transformer and sum-of-spots tether.
- [The Wilson prior and prior shrinkage](https://github.com/HatPdotS/TorchSX/blob/master/docs/prior_and_shrinkage.md) — posterior regimes, consequences for CC<sub>1/2</sub>, calibration, ΔF and R<sub>free</sub>, and the empirical-Bayes prior solve.
- [Evaluating merges and diagnostics](https://github.com/HatPdotS/TorchSX/blob/master/docs/evaluation.md) — internal vs independent halves, run logs and downstream checks.
- [Data sources](https://github.com/HatPdotS/TorchSX/blob/master/docs/datasources/index.md) — input requirements, [CrystFEL (`.stream`)](https://github.com/HatPdotS/TorchSX/blob/master/docs/datasources/crystfel.md) and [probixi (`.duckdb`)](https://github.com/HatPdotS/TorchSX/blob/master/docs/datasources/probixi.md).
- [FAQ](https://github.com/HatPdotS/TorchSX/blob/master/docs/faq.md) — practical questions on `ambigator`, dataset size, gain, memory and caches.
- [Model reference](https://github.com/HatPdotS/TorchSX/blob/master/docs/model_reference.md) — full generative equations, network channels, gauge tether and numerical quadrature.
- [Command-line reference](https://github.com/HatPdotS/TorchSX/blob/master/docs/cli.md) — all options for `torchsx.train` and `torchsx.merge`, states, `probixi` input, gain and caching.
- [Merge statistics](https://github.com/HatPdotS/TorchSX/blob/master/docs/merge_stats.md) — `torchsx.merge-stats`.
- [Raw observation plots](https://github.com/HatPdotS/TorchSX/blob/master/docs/stats.md) — `torchsx.observation-stats`.

## Install

```bash
pip install torchsx
```

Python ≥ 3.10. This brings TorchRef 0.8, torch, triton, gemmi and
`torchsx-native`, the compiled `.stream` reader for your platform.

- **GPU.** TorchSX is meant to run on a GPU: its core algorithms are Triton
  kernels, and CPU runtime, or whether it runs on a CPU at all, has not been
  investigated.
- **GPU memory** should stay below 10 GB. It scales with the redundancy
  requested for training (default 100) and the number of unique reflections,
  not with the amount of data.
- **Host memory** does not scale with the amount of data either. The inputs
  are prepared block by block into an on-disk store of 56 bytes per
  observation, and training and merging read it one batch at a time, the next
  batch while the current one is computed.

From a checkout, build the native package first (needs Rust, see
[native/README.md](https://github.com/HatPdotS/TorchSX/blob/master/native/README.md)):
`pip install ./native`, then `pip install -e .`.

## Quick start

```bash
torchsx.train indexed.stream --spacegroup 'P 63' --dmin 2.0 -o run/
```

This trains the network (400 updates by default) and merges the data with it.
`run/` then contains:

```
run/
├── merged.mtz              merged amplitudes from all crystals
├── merged_half1.mtz        the same from one half of the crystals
├── merged_half2.mtz        ... and from the other half
├── merged.metrics.json     in-run precision: CC1/2 and R_split between the halves
├── best.pt                 the network at the lowest validation loss; it made the merges
├── last.pt                 the network at the end of training
├── prepared/               the prepared observations on disk, reused by later runs on the same input
├── run.json                the resolved settings
├── training_summary.json   updates, best step, run time; time and GPU memory by phase
└── metrics.jsonl           training log: one line per update and per validation
```

Each MTZ holds:

| Column | MTZ type | Content |
|---|---|---|
| `H`, `K`, `L` | H | Miller index; Friedel mates merged |
| `F-obs` | F | posterior mean of the amplitude \|F\| |
| `SIGF-obs` | Q | posterior standard deviation of the amplitude |
| `R-free-flags` | I | refinement free set: 0 = free (5 %), 1 = work |
| `MULTIPLICITY` | I | observations merged into the reflection; `MULTIPLICITY(+)` and `MULTIPLICITY(-)` with `--no-merge-friedel` |

There are no intensity columns. `F-obs` is already the posterior estimate of
the amplitude, so it must not go through French–Wilson again; refinement
programs use it as it is. With `--no-merge-friedel` the mates stay apart and the
files carry `F-obs(+)`, `SIGF-obs(+)`, `F-obs(-)` and `SIGF-obs(-)`.
`--free-from earlier.mtz` takes the free set from an existing file.

The two halves split the crystals, not the training: both are merged with the
same network, so the CC1/2 and R_split in `merged.metrics.json` measure the
in-run precision, not the agreement of independent merges. For independent
halves, train two runs on disjoint sets of patterns.

### Light and dark

```bash
torchsx.train --split dark=dark.stream --split light=light.stream \
  --spacegroup 'P 63' --dmin 2.0 -o run/
```

One network is trained on both states, and each state is merged on its own:
`merged_dark.mtz` and `merged_light.mtz`, each with its two halves. A state
can come from several streams (repeat its name), and streams with a CrystFEL
custom-split file work too (`--split-file`); patterns the file assigns to no
state still train the network. See
[States](https://github.com/HatPdotS/TorchSX/blob/master/docs/cli.md#states).

## The model

The signal that reached the detector aperture of observation *j* of
reflection *h* is

    S_j = K_j · I_h · exp(ε_j)

where I_h is the reflection's true intensity, a latent variable with a Wilson
prior; K_j is the predicted scale of this observation; and ε_j is a random
multiplicative scatter, with E[exp(ε_j)] = 1, whose distribution is also
predicted for this observation: a mixture of four Gaussians in log space, each
of which may be wider below its centre than above it, as the scatter of
partial observations is. The detector then records Poisson counts of S_j on
top of the background.

The network is trained on random batches of whole crystals, sized to a given
multiplicity (`--redundancy`, default 100), by maximising the marginal
likelihood of their observations with every I_h integrated out. No point
estimate of the intensity enters the loss, so the quantity that is scored is
the quantity that is merged. Like a weather forecaster scored on its
forecasts, the network is rewarded for confidence where the data agree and
penalised for it where they do not; a wider scatter costs likelihood, so
agreement cannot be bought by widening it. The integrals over I_h and ε_j run
in Triton kernels that never hold the full integrand in memory.

See [How TorchSX works](https://github.com/HatPdotS/TorchSX/blob/master/docs/how_it_works.md)
and [The Wilson prior and prior shrinkage](https://github.com/HatPdotS/TorchSX/blob/master/docs/prior_and_shrinkage.md)
for the model and prior in detail.

## Other commands

- `torchsx.merge run/best.pt more.stream -o more/` merges new or additional
  data with a trained network into `more/merged.mtz`, as in a run directory.
- `torchsx.train indexed.stream --resume run/last.pt -o run2/` trains a network
  further, starting from a checkpoint
  ([Continuing a run](https://github.com/HatPdotS/TorchSX/blob/master/docs/cli.md#continuing-a-run)).
- `torchsx.merge-stats A/merged.mtz B/merged.mtz -o stats/` compares merges:
  completeness, CC1/2, R_split and, for light/dark pairs, the information in
  ΔF ([docs/merge_stats.md](https://github.com/HatPdotS/TorchSX/blob/master/docs/merge_stats.md)).
  `torchsx.merge-stats run/` finds the merges of each state in a run directory
  and writes `run/merge_stats/`.
- `torchsx.observation-stats indexed.stream --spacegroup 'P 63' -o figures/`
  plots the raw observations: intensity distributions, skewness, examples
  ([docs/stats.md](https://github.com/HatPdotS/TorchSX/blob/master/docs/stats.md)).

All options, gain and measurement settings, caching and reproducibility are in
the [command-line reference](https://github.com/HatPdotS/TorchSX/blob/master/docs/cli.md).

In Python, `torchsx.SFXStream.read('indexed.stream', spacegroup='P 63')` reads a
stream with its geometry and measurement settings.

## References

1. Wranik, M. et al. Watching the release of a photopharmacological drug from
   tubulin using time-resolved serial crystallography. *Nat. Commun.* **14**,
   903 (2023). [doi:10.1038/s41467-023-36481-5](https://doi.org/10.1038/s41467-023-36481-5)
2. Seidel, H.-P., Standfuss, J. & Weinert, T. TorchRef: an open-source PyTorch
   framework for crystallographic refinement. *J. Appl. Cryst.*, accepted (2026).

## License

MIT. See [LICENSE](https://github.com/HatPdotS/TorchSX/blob/master/LICENSE).
