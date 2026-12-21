# The Wilson prior and prior shrinkage

Every Bayesian amplitude merge — and any pipeline that converts merged
intensities to amplitudes with French–Wilson — combines the reflection's
observations with a Wilson prior. (Intensity-based refinement and
`--amplitudes sqrt` do not.) Because posterior shrinkage affects weak shells,
$\mathrm{CC}_{1/2}$, uncertainty calibration, $\Delta F$ and $R_{\mathrm{free}}$
in ways that are easy to misstate, this page spells out what TorchSX's prior is,
when shrinkage occurs, and how it enters each downstream quantity.

To avoid mixing unrelated concepts, this page reserves **flat** for **flat
$\mathrm{CC}_{1/2}$** (and the literal API name `estimator="flat"`). It calls a
constant-$\Sigma$ prior a **resolution-independent Wilson prior**, the removed
`--prior none` option a **uniform prior on $I$**, and a likelihood that varies
little across the prior support an **uninformative** or **broad** likelihood.

## 1. What the prior is

For each reflection $h$ in the state being merged, TorchSX places the Wilson
distribution on the true intensity $I_h > 0$, using the space group's centric
flags (`is_centric`):

$$p_W(I \mid h) = \begin{cases}
\displaystyle \frac{1}{\Sigma_h} \exp\!\left(-\frac{I}{\Sigma_h}\right) & h \text{ acentric}, \\[10pt]
\displaystyle \frac{1}{\sqrt{2\pi\,\Sigma_h\,I}} \exp\!\left(-\frac{I}{2\Sigma_h}\right) & h \text{ centric}.
\end{cases}$$

Both forms have mean $\mathbb{E}[I] = \Sigma_h$, but they differ sharply near
zero: the centric form carries an extra $I^{-1/2}$ factor and half the
exponential rate, placing more probability near zero. For an unconstrained
reflection, the prior expectation and standard deviation of $\sqrt{I}$ are:

| Reflection type | $\mathbb{E}[\sqrt{I}] / \sqrt{\Sigma_h}$ | $\mathrm{sd}[\sqrt{I}] / \sqrt{\Sigma_h}$ |
|---|---|---|
| Acentric | $\sqrt{\pi} / 2 \approx 0.886$ | $\sqrt{1 - \pi / 4} \approx 0.463$ |
| Centric | $\sqrt{2 / \pi} \approx 0.798$ | $\sqrt{1 - 2 / \pi} \approx 0.603$ |

Applying the acentric form to centric reflections under-shrinks them, which
affects principal zones in orthorhombic and higher symmetries. TorchSX sets
`is_centric` from the space group on every run.

### Smooth surface and $\epsilon_h$

The log mean intensity $\log \Sigma_h$ is represented on a low-dimensional,
symmetry-adapted reciprocal-space basis $\mathbf{t}_h$:

$$\log \Sigma_h = \mathbf{t}_h^{\!\top}\boldsymbol{\omega} + \log m_h.$$

- **Radial basis:** Chebyshev polynomials $T_0$–$T_4$ in
  $x = 2(d_{\min}/d_h)^2 - 1$. $T_1$ captures the isotropic Wilson $B$; higher
  orders capture curvature such as the 4–6 Å solvent/secondary-structure bump.
- **Anisotropy basis:** quadratic forms
  $\mathbf{s}_h^{\!\top}\mathbf{A}_k\mathbf{s}_h$ over an orthonormal basis of
  point-group-invariant traceless symmetric tensors (0 for cubic, 1 for $P6_3$,
  2 for orthorhombic, 3 for $P2_1$, 5 for $P1$). All columns except $T_0$ are
  standardized over the reflection set.
- **Symmetry factor $\epsilon_h$ and pseudo-translation:** when no dominant
  pseudo-translation is active, $\log m_h = 0$ — the space-group symmetry
  enhancement factor $\epsilon_h$ for special zones is **not** applied
  separately to $\Sigma_h$ (centricity is still applied). When
  `--pseudo-translation auto` detects a dominant translation, TorchSX installs
  $m_h = \epsilon_h\,g(h)$, combining $\epsilon_h$ with the fitted phase
  modulation $g(h)$ alongside phase features in the scale network and a `phase`
  term in the tether (see [Pseudo-translation](cli.md#pseudo-translation)).

### Solved by empirical Bayes, not trained

The surface coefficients $\boldsymbol{\omega}$ are not trained parameters of
the network. On each training batch, and again on the full accumulated
log-likelihood curves of each state at merge readout, TorchSX solves the
empirical-Bayes (type-II maximum likelihood) problem

$$\hat{\boldsymbol{\omega}} = \arg\max_{\boldsymbol{\omega}} \sum_h \log Z_h(\boldsymbol{\omega})$$

by damped Newton steps in double precision (stopping when
$\max_h |\mathbf{t}_h^{\!\top}\Delta\boldsymbol{\omega}| < 10^{-4}$ nats, or
staying at the initial Wilson fit when fewer than 50 observed reflections per
coefficient are present). Because the marginal likelihood is stationary at
$\hat{\boldsymbol{\omega}}$, the gradient with respect to the network weights
does not differentiate through the Newton solve.

As a result, nothing of the prior is learned across batches or stored as fixed
targets for new data: merging a different state or dataset with `torchsx.merge`
solves the Wilson surface of that state's own observations.

## 2. Three regimes of one reflection's posterior

Whether a reflection is shrunk toward the prior depends on how sharply its
**combined** observation likelihood constrains $I_h$ over the support of
$p_W(I \mid h)$. In serial crystallography that depends on three things
together: multiplicity, counting noise, and the predicted scales $K_j$ and
low-scale tails of the observations.

```{image} _static/prior_regimes.svg
:alt: Three regimes of one reflection's posterior under the TorchSX observation model and Wilson prior
:class: only-light
```

```{image} _static/prior_regimes_dark.svg
:alt: Three regimes of one reflection's posterior under the TorchSX observation model and Wilson prior
:class: only-dark
```

*Computed by numerical 2D quadrature of TorchSX's overdispersed Poisson
quasi-likelihood ($r = 0.5$) marginalized over a centred two-width lognormal
scatter distribution ($\mathbb{E}[e^{\varepsilon}] = 1$) and multiplied by the
Wilson prior. **(a)** Data-dominated ($N=20$, $y=40$, $b=15$, $K=1$, $\Sigma=50$):
$\sigma(F)/\sigma_{\mathrm{prior}} = 0.08$. **(b)** Bounded from above ($N=6$
zero-count observations, $b=4$, $\Sigma=50$): well-positioned quiet hits
($K=1$, $a_{\mathrm{lo}}=0.4$) rule out large $I$ ($\mathbb{E}[I]=0.79$),
whereas grazing hits ($K=0.15$, heavy low-scale tail $a_{\mathrm{lo}}=2.0$)
flatten at high $I$ and leave more of the prior intact ($\mathbb{E}[I]=5.20$).
**(c)** Prior-dominated ($N=3$, $y=0$, $b=120$, $K=1$, $\Sigma=2$): the broad
likelihood leaves the posterior close to the acentric ($\sigma/\sigma_{\mathrm{prior}}=0.92$)
or centric ($\sigma/\sigma_{\mathrm{prior}}=0.83$) Wilson prior.*

1. **Data-dominated (panel a).** Many informative observations produce a narrow
   likelihood peak. The prior varies slowly across that peak, so the posterior
   mean and width are set almost entirely by the data
   ($\sigma(F)/\sigma_{\mathrm{prior}} \ll 1$).
2. **Bounded from above — weak or zero counts (panel b).** A common
   misstatement is that any weak or negative reflection simply returns the
   prior mean. Repeated weak or zero counts can strongly rule out large $I_h$,
   producing a one-sided likelihood cliff that pushes $\mathbb{E}[I_h]$ far
   below $\Sigma_h$. How strongly they do so depends on the predicted scale
   distribution: well-positioned observations (higher $K_j$, narrow lower tail)
   cut off large $I_h$ sharply, whereas grazing observations (small $K_j$,
   heavy lower tail) flatten out at high $I_h$ — the same mechanism that keeps
   a grazing hit from vetoing well-measured peers of a strong reflection
   ([How TorchSX works](how_it_works.md)).
3. **Prior-dominated (panel c).** When multiplicity is low and background noise
   is large relative to $K_j \Sigma_h$, the combined likelihood is broad over
   the appreciable support of $p_W(I \mid h)$. The posterior then approaches
   the Wilson prior: `F-obs` moves toward the prior mean of $\sqrt{I}$ and
   `SIGF-obs` approaches the prior standard deviation. Even at moderate
   signal-to-noise, $\mathbb{E}[\sqrt{I}] < \sqrt{\mathbb{E}[I]}$ whenever the
   relative posterior width is non-negligible.

## 3. Consequences for downstream statistics

```{image} _static/prior_consequences.svg
:alt: Simulated independent halves comparing ordinary vs flat CC1/2 and calibration sd(z) against prior dominance
:class: only-light
```

```{image} _static/prior_consequences_dark.svg
:alt: Simulated independent halves comparing ordinary vs flat CC1/2 and calibration sd(z) against prior dominance
:class: only-dark
```

*Exact 1D Poisson–Wilson posteriors for two simulated independent halves on a
31,056-reflection orthorhombic reciprocal lattice ($56 \times 64 \times 74$ Å,
$d \ge 1.68$ Å) with an anisotropic Wilson surface ($B_{\mathrm{iso}} = 34$ Å²,
$\Delta B_{\mathrm{aniso}} = 18$ Å², $N = 8$ per half, $b = 65$ photons).
**(a)** Ordinary $\mathrm{CC}_{1/2}$ on $F^2$ turns back up at high resolution
as both halves shrink toward the shared anisotropic prior; flat $\mathrm{CC}_{1/2}$
(32-neighbour local plane fit, as in `torchsx.merge-stats`) removes the smooth
shared trend. **(b)** Half-set calibration $\mathrm{sd}(z)$ sits near 1.0 where
data dominate ($\sigma(F)/\sigma_{\mathrm{prior}} \ll 1$) and falls toward 0 as
prior dominance approaches 1.*

### Ordinary CC1/2 versus flat CC1/2

When two halves A and B are merged independently, both estimate nearly the same
smooth anisotropic Wilson surface $\Sigma_h$. In weak outer shells, reflections
in both halves shrink toward that surface. Because the anisotropic component
varies systematically with direction within a resolution shell, ordinary
Pearson $\mathrm{CC}_{1/2}$ correlates two copies of the shared prior and turns
back up at the weak end (panel a above).

`torchsx.merge-stats` therefore reports **flat $\mathrm{CC}_{1/2}$** alongside
ordinary $\mathrm{CC}_{1/2}$ (see [Merge statistics](merge_stats.md#statistics)):
in each half, a local plane is fitted through the 32 nearest symmetry-expanded
neighbours in reciprocal space and subtracted before standardizing.
`torchsx.merge-stats` applies this to intensities ($I$ when present, else $F^2$);
the TorchSX manuscript evaluates flat $\mathrm{CC}_{1/2}$ on amplitudes. A local
plane removes any smooth shared trend — fall-off, anisotropy, or prior
shrinkage — though discrete steps between neighbouring reflections (such as the
~20 % difference in $\mathbb{E}[\sqrt{I}]^2$ between centric and acentric
reflections when prior-dominated) are not smooth and remain.

### Uncertainty calibration ($z$-scores)

Comparing two independent merges A and B (after putting B on A's scale) via

$$z_h = \frac{F_{h,A} - k_h F_{h,B}}{\sqrt{\sigma_{h,A}^2 + (k_h\,\sigma_{h,B})^2}}$$

gives $\mathrm{sd}(z) \approx 1$ when $F_A$ and $F_B$ carry independent noise
with accurate uncertainties. On prior-dominated reflections, however, both
halves shrink toward the same prior mean, so $F_A - k_h F_B$ shrinks toward
zero while $\sigma_A$ and $\sigma_B$ stay near the prior width — driving
$\mathrm{sd}(z)$ well below 1 (panel b above). That is expected Bayesian
shrinkage, not overestimated $\sigma(F)$: relative to the unknown true
amplitude, the posterior width is calibrated provided the Wilson prior matches
the reflection population.

Calibration checks must therefore be restricted to well-measured reflections
selected by an independent criterion (such as resolution and model $|F_c|$, not
observed $F$, which would bias $z$).

### Light-minus-dark differences

Approximating each state's posterior amplitude as a blend of data and prior,
$\hat F_s \approx w_s F_{s,\mathrm{data}} + (1 - w_s) F_{s,\mathrm{prior}}$
with data weight $w_s \in [0, 1]$ increasing with multiplicity and
signal-to-noise, the light-minus-dark difference is approximately

$$\Delta \hat F = \hat F_L - \hat F_D \approx w_L\,\Delta F_{\mathrm{true}} + (w_L - w_D)\,(F_D - F_{\mathrm{prior}}) + (1 - w_L)\,\Delta F_{\mathrm{prior}}.$$

Three practical points follow:

1. **Attenuation in weak shells.** Where $w_L < 1$, true amplitude differences
   $\Delta F_{\mathrm{true}}$ are shrunk toward zero along with noise. That
   reduces noise in $q$-weighted difference maps, but attenuates weak-shell
   signal when estimating occupancies or constructing extrapolated structure
   factors (for example in `Xtrapol8`).
2. **Unequal image counts per state.** When light and dark have very different
   multiplicities ($w_L \neq w_D$), the middle term
   $(w_L - w_D)(F_D - F_{\mathrm{prior}})$ leaks a non-smooth fraction of the
   dark structure itself into $\Delta \hat F$. Because that term is reproducible
   between independent half-merges, it can inflate $\mathrm{CC}(\Delta F)$ if
   states are not count-matched. When comparing $\Delta F$ statistics across
   programs or series, match the light and dark crystal counts per state.
3. **Separate state surfaces.** Each state solves its own smooth $\Sigma_h$, so
   $(1 - w_L)\,\Delta F_{\mathrm{prior}}$ contributes only a smooth
   reciprocal-space difference in prior-dominated shells. It cannot synthesize
   localized real-space difference density on a chromophore or ligand, and
   within-shell $\sigma$-binned $\mathrm{CC}(\Delta F)$ in `torchsx.merge-stats`
   is insensitive to a constant shell offset, though checking strong and
   intermediate shells alongside dark-vs-dark null maps remains good practice.

### R-free and resolution-independent priors

A resolution-independent Wilson prior ($\Sigma_h = \text{const}$, as in
Careless) tells the model that high-resolution reflections have the same mean
intensity as low-resolution ones. Because the likelihood sees only $K_j I_h$,
the scale network absorbs the crystal's natural Wilson $B$ fall-off into $K_j$,
sharpening the merged amplitudes so noisier high-resolution shells carry more
weight in overall $R_{\mathrm{free}}$. Pairing TorchSX's empirical-Bayes
surface $\Sigma_h$ with the sum-of-spots gauge tether
([How TorchSX works](how_it_works.md#gauge-freedom-and-the-sum-of-spots-tether))
keeps physical fall-off in $I_h$ rather than $K_j$.

When comparing $R_{\mathrm{free}}$ across merging programs, inspect per-shell
values as well as overall $R_{\mathrm{free}}$, use identical free sets
(`--free-from`), and do not run French–Wilson a second time on TorchSX MTZs
([Getting started](getting_started.md#output-mtz-columns)).

## 4. Why the prior cannot simply be dropped (`--prior none` and `estimator="ml"`)

The CLI option `--prior none` (a uniform prior on $I \ge 0$) was removed in
v0.2.4 ([#24](https://github.com/HatPdotS/TorchSX/issues/24)). In log intensity
$v = \ln I$, the measure $\mathrm{d}I = e^v\,\mathrm{d}v$ grows exponentially
with $v$. When a weak reflection's combined likelihood does not fall off fast
enough within the finite quadrature window, the uniform-prior posterior has no
upper bound on the grid and runs off onto the top node, returning $F$ at the
grid ceiling with a standard deviation near zero. The Wilson prior closes off
the upper tail and keeps every reflection well-behaved.

For research or diagnostic checks that compare against prior-free summaries on
the already-located grid, `AmortizedTrainer.merge` in the Python API supports
`estimator="flat"` (posterior moments weighted by $\mathrm{d}I$ alone, without
the Wilson prior) and `estimator="ml"` (grid maximum of the log-likelihood
curve), while `torchsx.train` and `torchsx.merge` always export the Wilson
posterior (`estimator="posterior"`).

## 5. Measuring prior dominance on your own data

`AmortizedTrainer.merge(..., return_likelihood=True)` returns the evaluated
log-likelihood curve alongside the solved Wilson surface so you can measure
directly where a merge transitions from data-dominated to prior-dominated:

```python
import torch

res = tr.merge(condition=0, estimator="posterior", return_likelihood=True)

sigma_w = res["wilson_sigma"]      # (n_hkl,) solved Wilson surface Sigma_h
centric = res["centric"]           # (n_hkl,) bool
F_sd = res["F_sd"]                 # (n_hkl,) posterior sd[sqrt(I)]

prior_sd = torch.where(
    centric,
    (1.0 - 2.0 / torch.pi) ** 0.5 * sigma_w.sqrt(),
    (1.0 - torch.pi / 4.0) ** 0.5 * sigma_w.sqrt(),
)
prior_dominance = (F_sd / prior_sd.clamp(min=1e-12)).clamp(0.0, 1.0)
```

Values of `prior_dominance` near 0 indicate reflections constrained tightly by
the observations; values approaching 1 indicate reflections where the posterior
width approaches the Wilson prior.
