# Evaluating merges and diagnostics

This page covers how to judge whether a TorchSX run succeeded, how to separate
in-run precision from independent-merge precision, and what to check in the run
logs.

## Internal halves versus independent halves

Every `torchsx.train` or `torchsx.merge` run writes `merged.mtz` together with
`merged_half1.mtz`, `merged_half2.mtz` and `merged.metrics.json`. Those two
halves split the crystals at merge time using the **same** trained network
(`best.pt`), so they measure in-run precision rather than the agreement of
independent merges.

Strict 5-fold self-exclusion keeps internal half-dataset agreement close to
independent merges, because no per-crystal or per-reflection parameters are
fitted. Even so, any systematic error shared by the trained network cancels
between internal halves. For publication tables, program comparisons or
validating weak difference features, split the data by **image identity**
(keeping all lattices from a multi-lattice image in the same half) into two
disjoint sets and train two separate runs from scratch:

```bash
torchsx.train --split dark=dark_A.stream --split light=light_A.stream \
  --spacegroup 'P 63' --dmin 2.0 --seed 0 -o run_A/

torchsx.train --split dark=dark_B.stream --split light=light_B.stream \
  --spacegroup 'P 63' --dmin 2.0 --seed 1 -o run_B/

torchsx.merge-stats run_A/merged_dark.mtz run_B/merged_dark.mtz --name dark \
  --dataset light run_A/merged_light.mtz run_B/merged_light.mtz -o stats_AB/
```

For time-resolved work, match light and dark crystal counts when scoring
$\Delta F$ statistics (see
[Prior shrinkage — light-minus-dark differences](prior_and_shrinkage.md#light-minus-dark-differences)),
and run a dark-vs-dark null split at the same crystal count and contour level
to verify that background maps are flat.

## Metrics and what they measure

| Metric | Where it comes from | Notes |
|---|---|---|
| Flat $\mathrm{CC}_{1/2}$ | `torchsx.merge-stats` | Preferred over ordinary $\mathrm{CC}_{1/2}$ for Bayesian merges; removes smooth local trends including resolution fall-off, anisotropy and prior shrinkage ([Prior shrinkage](prior_and_shrinkage.md#ordinary-cc12-versus-flat-cc12)). |
| $R_{\mathrm{split}}$ | `merged.metrics.json`, `torchsx.merge-stats` | $\sqrt{2}\,\sum |I_A - I_B| / \sum |I_A + I_B|$. Compare between independent halves at identical cutoffs. |
| Per-shell $R_{\mathrm{free}}$ | Downstream refinement | Use `--free-from` for a shared free set and inspect per-shell values alongside overall $R_{\mathrm{free}}$. |
| $\mathrm{CC}(\Delta F)$ and bits | `torchsx.merge-stats` | Computed within $\sigma(\Delta F)$ quantile bins per shell so re-weighting noisy reflections cannot inflate the score. Compare at fixed `--shells` and `--sigma-bins`. |
| Calibration $z$-scores | Independent halves | Evaluate $(F_A - k_h F_B)/\sqrt{\sigma_A^2 + k_h^2\sigma_B^2}$ on well-measured reflections chosen by an independent criterion (e.g. resolution and $|F_c|$); expect $\mathrm{sd}(z) < 1$ in weak prior-dominated shells. |
| Model-independent checks | Anomalous peaks, PanDDA $Z$-maps | Peak heights at known heavy-atom/sulfur sites or ligand recovery test accuracy independently of refinement protocol. |

## Reading a run log

### Preparation and gain

Preparation logs the resolved integration radii and gain policy (also recorded
in `run.json`):

```text
  measurement: radii=(4, 5, 7) [stream], gain=auto [default], disks=nominal, background=annulus
```

Under `--gain auto`, TorchSX keeps the stream's declared gain unless its
data-driven estimate differs by more than 50 %. If `auto` replaces a gain you
expected to be right, inspect the raw observations with
`torchsx.observation-stats` and check whether `grad` background subtraction or
corrupted frames affected the negative-intensity tail. Override with
`--gain <value>` or `--gain trust_input` when the true detector gain is known.

### Pseudo-translation search

With `--pseudo-translation auto`, TorchSX logs Patterson peaks of the
normalized plain means and whether a dominant translation was used. When none
dominates (including small structures with many comparable interatomic
vectors), the model is unchanged. When one is used, the log lists the
translation, phase-class cell counts and modulation quantiles.

### Training (`metrics.jsonl` and `training_summary.json`)

Training logs `nll`, `tether_penalty` and gradient norms every 25 updates, and
scores the held-out 5 % validation crystals of state 0 every 100 updates and at
the end:

- Validation NLL should drop from `heldout_init` and level off; `best.pt` keeps
  the lowest validation NLL and `last.pt` the endpoint.
- When the last `--average-last` updates oscillate around the optimum,
  validation, checkpoints and merges use their mean weights (logged on the
  validation line).
- If validation NLL is still decreasing steadily at the end of `--steps`,
  continue with `torchsx.train ... --resume run/last.pt -o run2/ --steps 400`.
- An unusable-update error (`Update N ... was unusable`) indicates non-finite
  loss or gradients — check gain, integration radii and input streams.

### Merge readout

For each merged state, TorchSX prints a readout summary (illustrative values):

```text
merge [dark]: 80,229 crystals
  F           median 12.345   <F> 18.901
  F/sigF      median 8.42  q10 2.15  q90 24.60
  outer grid  sd med 0.142  q90 0.410  frac at clamp 0.0000
  edge split  low 1.20e-06  high 3.40e-07  | frac low>0.01 0.0002  frac high>0.01 0.0000
  edge_mass   median 2.10e-06  q99 4.50e-04  max 8.90e-03  | frac>0.01 0.020 %
```

- **`edge split` (`edge_low`, `edge_high`)** reports posterior weight on the
  single lowest and single highest grid node.
- **`edge_mass`** reports total posterior weight in the outermost 5 % of grid
  nodes on each side (node-count independent).
- Significant mass at the **high** edge (`frac high>0.01` noticeably above 0)
  means real peaks are clipped by the upper grid boundary; check gain, extreme
  outliers or resolution cuts. A small fraction clipped at the **low** edge in
  weak shells reflects intensities indistinguishable from zero.
- **`n_nonfinite_rows`** is printed only when non-zero (reflection-batch rows
  dropped for NaN/Inf); if it appears, check inputs and gain.
- **`--tether-report`** (opt-in; holds all of a state's observations on GPU at
  once) writes the gauge tether RMS in nats and per-shell drift into
  `merged.metrics.json`.

## Built-in diagnostic tools

- `torchsx.observation-stats indexed.stream --spacegroup 'P 63' -o figures/`
  plots raw unmerged intensity histograms, skewness vs resolution and
  individual reflection tails before merging ([docs/stats.md](stats.md)).
- `torchsx.merge-stats run/` discovers all states and halves in a run directory
  and writes completeness, Wilson fall-off, ordinary and flat
  $\mathrm{CC}_{1/2}$, $R_{\mathrm{split}}$ and $\Delta F$ statistics to
  `run/merge_stats/`. It also reads CrystFEL `.hkl`/`.hkl1`/`.hkl2` and mmCIF
  files ([docs/merge_stats.md](merge_stats.md)).

## Downstream notes

- Use `F-obs`, `SIGF-obs` and `R-free-flags` directly in refinement and map
  programs (see [Getting started](getting_started.md#output-mtz-columns)).
- Pass `--dmax` (for example `--dmax 9.0`) if low-resolution reflections next
  to the beamstop shadow suffer severe background over-subtraction.
- For anomalous work, train with `--no-merge-friedel`; `torchsx.merge` inherits
  that setting from the checkpoint.
