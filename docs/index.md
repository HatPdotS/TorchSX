---
hide-toc: true
---

# TorchSX

TorchSX is a PyTorch library for scaling and merging serial crystallography data.
It trains a shared neural network to predict a scale and an asymmetric scatter
distribution for every observation from the other observations on the same
crystal, and merges each reflection by numerical posterior integration under an
empirical-Bayes Wilson prior. The outputs are merged MTZ files carrying
posterior amplitudes and their uncertainties, ready for refinement or
difference-map calculation.

::::{container} doc-figure

```{image} ../assets/torchsx-overview.webp
:alt: TorchSX overview: raw reflection scatter, amortized latent-scale merging (ALSM), merged noise across three systems, and tubulin light-minus-dark difference maps
:class: only-light
```

```{image} ../assets/torchsx-overview-dark.webp
:alt: TorchSX overview: raw reflection scatter, amortized latent-scale merging (ALSM), merged noise across three systems, and tubulin light-minus-dark difference maps
:class: only-dark
```

:::{container} doc-caption
Overview of amortized latent-scale merging (ALSM) in TorchSX. **(1)** Raw
observations of a single reflection span orders of magnitude across crystals,
with a skewed intensity distribution described by a latent scale distribution
and detection noise. **(2)** A shared scale network predicts a scale $K$ and an
asymmetric log-space scatter distribution for each observation from its crystal
context with the observation's own intensity masked; each observation's
likelihood is integrated against detection noise and combined with a Wilson
prior to yield the reflection's posterior and marginal likelihood.
**(3)** Relative noise-to-signal after merging across three datasets (small
molecule, tubulin and bacteriorhodopsin). **(4)** Light-minus-dark difference
maps of azo-combretastatin unbinding from tubulin (all 62,000 images per state,
$\pm 3\text{–}6\sigma$) and correlation with true $\Delta F$ against images per
state.
:::

::::

## Guides

- [Getting started](getting_started.md) — installation, first merge, output MTZ columns, multi-state runs and reusing checkpoints.
- [How TorchSX works](how_it_works.md) — conceptual overview of the generative model, fold transformer, sum-of-spots tether and transfer across states.
- [The Wilson prior and prior shrinkage](prior_and_shrinkage.md) — posterior regimes, consequences for $\mathrm{CC}_{1/2}$, calibration, $\Delta F$ and $R_{\mathrm{free}}$, and the empirical-Bayes prior solve.
- [Evaluating merges and diagnostics](evaluation.md) — internal versus independent halves, reading run logs and downstream checks.
- [Frequently asked questions](faq.md) — quick answers and pointers on `ambigator`, dataset size, gain, memory and caches.

## Data sources

- [Data sources overview](datasources/index.md) — measurement requirements, precedence rules, `.sfx` working caches and the Python `SFXStream` interface.
- [CrystFEL (`.stream`)](datasources/crystfel.md) — supported ring recipes, `grad` background warnings, gain declarations and custom-split files.
- [probixi (`.duckdb`)](datasources/probixi.md) — clipped disks, recorded pixel counts, noise-model backgrounds, per-crystal diagnostics and unit mapping.

## Reference

- [Model reference](model_reference.md) — full generative equations, scatter mixture, input feature channels, gauge tether and numerical quadrature.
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

model_reference
cli
merge_stats
stats
changelog
```
