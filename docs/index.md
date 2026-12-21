---
hide-toc: true
---

# TorchSX

TorchSX is a PyTorch library for scaling and merging serial crystallography data.
Instead of fitting a few scale parameters per crystal and averaging, it trains a
shared neural network to predict a scale and an asymmetric scatter distribution
for every observation from the other observations on the same crystal, and
merges each reflection by numerical posterior integration under a Wilson prior.
The outputs are merged MTZ files carrying posterior amplitudes and their
uncertainties, ready for refinement or difference-map calculation.

![TorchSX overview: fold transformer scale model and tubulin difference-map comparison](../assets/readme-tubulin-overview.webp)

*Top: a fold transformer reads each crystal's observations together (geometry,
intensity, uncertainty and observed scale for visible peers; geometry only for
the masked fold being predicted) and outputs a scale $K$ and a four-component
log-space scatter distribution for each observation. Bottom: light-minus-dark
difference maps of azo-combretastatin unbinding from tubulin (1 ns, Wranik et
al., 2023) against images per state, scored as $\sqrt{\mathrm{CC}}$ between
two independently trained merges of disjoint images.*

## Guides

- [Getting started](getting_started.md) — installation, first merge, output MTZ columns, multi-state runs and reusing checkpoints.
- [How TorchSX works](how_it_works.md) — the generative model, fold transformer, comparison with Partialator and Careless, and the sum-of-spots tether.
- [The Wilson prior and prior shrinkage](prior_and_shrinkage.md) — what the prior is, when observations dominate or shrink toward it, and what that means for $\mathrm{CC}_{1/2}$, calibration, $\Delta F$ and $R_{\mathrm{free}}$.
- [Evaluating merges and diagnostics](evaluation.md) — internal versus independent halves, reading run logs, and downstream checks.
- [Frequently asked questions](faq.md) — practical guidance on dataset size, gain, `ambigator`, compute requirements and cache reuse.

## Data sources

- [Data sources overview](datasources/index.md) — measurement requirements, precedence rules, `.sfx` working caches and the Python `SFXStream` interface.
- [CrystFEL (`.stream`)](datasources/crystfel.md) — supported ring recipes, `grad` background warnings, gain declarations and custom-split files.
- [probixi (`.duckdb`)](datasources/probixi.md) — clipped disks, recorded pixel counts, noise-model backgrounds, per-crystal diagnostics and unit mapping.

## Reference

- [Command-line reference](cli.md) — all options for `torchsx.train` and `torchsx.merge`, states, `probixi` input, gain, tether and caching.
- [Merge statistics](merge_stats.md) — `torchsx.merge-stats` for completeness, flat $\mathrm{CC}_{1/2}$, $R_{\mathrm{split}}$ and $\Delta F$ information.
- [Raw observation plots](stats.md) — `torchsx.observation-stats` for unmerged intensity distributions and skewness.
- [Changelog](changelog.md) — release history.

```{toctree}
:maxdepth: 2
:caption: User Guide
:hidden:

getting_started
how_it_works
prior_and_shrinkage
evaluation
faq
```

```{toctree}
:maxdepth: 2
:caption: Data sources
:hidden:

datasources/index
datasources/crystfel
datasources/probixi
```

```{toctree}
:maxdepth: 2
:caption: Reference
:hidden:

cli
merge_stats
stats
changelog
```
