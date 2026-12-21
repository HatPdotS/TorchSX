# The Wilson prior and prior shrinkage

TorchSX merges each reflection by integrating its observation likelihoods
against a Wilson prior whose mean intensity $\Sigma_h$ is a smooth
empirical-Bayes surface over resolution and direction, using the space group's
centric flags (`is_centric`). Because every merged amplitude is a posterior
expectation under that prior, well-measured reflections follow the data while
weakly measured reflections shrink smoothly toward the prior.

This page explains the three regimes of a reflection's posterior, what prior
shrinkage does to $\mathrm{CC}_{1/2}$, $z$-scores, $\Delta F$ and
$R_{\mathrm{free}}$, how to measure prior dominance on your own merge, and the
exact prior parameterization and solver.

## 1. Three regimes of one reflection's posterior

Whether a reflection is shrunk toward the prior depends on how sharply its
**combined** observation likelihood constrains $I_h$ over the support of the
Wilson prior $p_W(I \mid h)$. In serial crystallography that depends on three
things together: multiplicity, counting noise, and the predicted scales $K_j$
and low-scale tails of the observations.

::::{container} doc-figure

```{image} _static/prior_regimes.svg
:alt: Three regimes of one reflection's posterior under the TorchSX observation model and Wilson prior
:class: only-light
```

```{image} _static/prior_regimes_dark.svg
:alt: Three regimes of one reflection's posterior under the TorchSX observation model and Wilson prior
:class: only-dark
```

:::{container} doc-caption
Computed by numerical 2D quadrature of TorchSX's overdispersed Poisson
quasi-likelihood ($r = 0.5$) for $N$ identical observations marginalized over a
single centred two-width lognormal scatter component ($\mathbb{E}[e^{\varepsilon}] = 1$)
and multiplied by the Wilson prior; grey likelihood curves are peak-normalized
for display. **(a)** Data-dominated ($N=20$, $y=40$, $b=15$, $K=1$, $\Sigma=50$):
$\sigma(F)/\sigma_{\mathrm{prior}} = 0.08$. **(b)** Bounded from above ($N=6$
observations with zero net counts, $y=0$ from $n=b=4$, $\Sigma=50$):
well-positioned quiet hits ($K=1$, $a_{\mathrm{lo}}=0.4$) rule out large $I$
($\mathbb{E}[I]=0.78$), whereas grazing hits ($K=0.15$, heavy low-scale tail
$a_{\mathrm{lo}}=2.0$) flatten at high $I$ and leave more of the prior intact
($\mathbb{E}[I]=5.19$). **(c)** Prior-dominated ($N=3$, $y=0$, $b=120$, $K=1$,
$\Sigma=2$): the broad likelihood leaves the posterior close to the acentric
($\sigma/\sigma_{\mathrm{prior}}=0.92$) or centric
($\sigma/\sigma_{\mathrm{prior}}=0.85$) Wilson prior.
:::

::::

1. **Data-dominated (panel a).** Many informative observations produce a narrow
   likelihood peak. The prior varies slowly across that peak, so the posterior
   mean and width are set almost entirely by the data
   ($\sigma(F)/\sigma_{\mathrm{prior}} \ll 1$).
2. **Bounded from above — weak or zero net counts (panel b).** Weak or zero net
   counts do not automatically return the prior mean. Repeated weak
   measurements rule out large $I_h$, producing a one-sided likelihood cliff
   that pushes $\mathbb{E}[I_h]$ below $\Sigma_h$. How strongly they do so
   depends on the predicted scale distribution: well-positioned observations
   (higher $K_j$, narrow lower tail) cut off large $I_h$ sharply, whereas
   grazing observations (small $K_j$, heavy lower tail) flatten out at high
   $I_h$ — the same mechanism that keeps a grazing hit from overriding
   well-measured peers of a strong reflection ([How TorchSX works](how_it_works.md)).
3. **Prior-dominated (panel c).** When multiplicity is low and background noise
   is large relative to $K_j \Sigma_h$, the combined likelihood is broad over
   the appreciable support of $p_W(I \mid h)$. The posterior then approaches
   the Wilson prior: `F-obs` moves toward the prior mean of $\sqrt{I}$ and
   `SIGF-obs` approaches the prior standard deviation. Even at moderate
   signal-to-noise, $\mathbb{E}[\sqrt{I}] < \sqrt{\mathbb{E}[I]}$ whenever the
   relative posterior width is non-negligible.

## 2. Consequences for downstream statistics

::::{container} doc-figure

```{image} _static/prior_consequences.svg
:alt: Simulated independent halves comparing ordinary vs flat CC1/2 and calibration sd(z) against prior dominance
:class: only-light
```

```{image} _static/prior_consequences_dark.svg
:alt: Simulated independent halves comparing ordinary vs flat CC1/2 and calibration sd(z) against prior dominance
:class: only-dark
```

:::{container} doc-caption
Toy Monte Carlo simulation using exact 1D Poisson–Wilson posteriors (plain
Poisson with known background $b = 65$ photons, $N = 8$ per half, all
reflections treated as acentric) on a 31,056-reflection orthorhombic reciprocal
lattice ($56 \times 64 \times 74$ Å, $d \ge 1.68$ Å). Each half is supplied a
Wilson surface perturbed by up to 4 % around the true anisotropic surface
($B_{\mathrm{iso}} = 34$ Å², $\Delta B_{\mathrm{aniso}} = 18$ Å²) rather than
solving it from data. **(a)** Ordinary $\mathrm{CC}_{1/2}$ on $F^2$ turns back
up at high resolution as both halves shrink toward the shared prior; flat
$\mathrm{CC}_{1/2}$ (32-neighbour local plane fit, as in `torchsx.merge-stats`)
removes the locally linear trend, while the dotted null control (independent
true intensities sharing only the prior) shows the residual curvature
correlation in the outermost prior-dominated shell. **(b)** Half-set
calibration $\mathrm{sd}(z)$ sits near 1.0 where data dominate
($\sigma(F)/\sigma_{\mathrm{prior}} \ll 1$) and falls toward 0 as prior
dominance approaches 1.
:::

::::

### Ordinary CC1/2 versus flat CC1/2

When two halves A and B are merged independently, both estimate nearly the same
smooth anisotropic Wilson surface $\Sigma_h$. In weak outer shells, reflections
in both halves shrink toward that surface. Because $\Sigma_h$ varies
systematically across each shell — both with resolution fall-off across the
shell width and with direction under anisotropy — ordinary Pearson
$\mathrm{CC}_{1/2}$ correlates two copies of the shared prior and turns back up
at the weak end (panel a above).

`torchsx.merge-stats` therefore reports **flat $\mathrm{CC}_{1/2}$** alongside
ordinary $\mathrm{CC}_{1/2}$ (see [Merge statistics](merge_stats.md#statistics)):
in each half, a local plane is fitted through the 32 nearest symmetry-expanded
neighbours in reciprocal space and subtracted before standardizing (using $I$
when present, else $F^2$). A local plane removes the **locally linear** part of
any shared smooth trend (fall-off, anisotropy, or prior shrinkage), suppressing
most of the upturn. Flat $\mathrm{CC}_{1/2}$ need not reach zero in fully
prior-dominated shells, however: once neighbour spread collapses onto the prior,
surface curvature that a linear plane does not capture — as well as discrete
steps between centric and acentric reflections (~20 % in $\mathbb{E}[\sqrt{I}]^2$)
— leaves residual correlation (dotted null control in panel a).

### Uncertainty calibration ($z$-scores)

Comparing two independent merges A and B (after putting B on A's scale) via

$$z_h = \frac{F_{h,A} - k_h F_{h,B}}{\sqrt{\sigma_{h,A}^2 + (k_h\,\sigma_{h,B})^2}}$$

gives $\mathrm{sd}(z) \approx 1$ when $F_A$ and $F_B$ carry independent noise
with accurate uncertainties. On prior-dominated reflections, both halves shrink
toward the same prior mean, so $F_A - k_h F_B$ shrinks toward zero while
$\sigma_A$ and $\sigma_B$ stay near the prior width, bringing $\mathrm{sd}(z)$
below 1 (panel b above). Relative to the unknown true amplitude, the posterior
width remains calibrated provided the Wilson prior describes the reflection
population.

Calibration checks must therefore be restricted to well-measured reflections
selected by an independent criterion (such as resolution and model $|F_c|$, not
observed $F$, which would bias $z$).

### Light-minus-dark differences

Writing each state's posterior amplitude schematically as a blend of data and
prior, $\hat F_s \approx w_s F_{s,\mathrm{data}} + (1 - w_s) F_{s,\mathrm{prior}}$
with data weight $w_s \in [0, 1]$ increasing with multiplicity and
signal-to-noise, the light-minus-dark difference behaves roughly as

$$\Delta \hat F = \hat F_L - \hat F_D \approx w_L\,\Delta F_{\mathrm{true}} + (w_L - w_D)\,(F_D - F_{D,\mathrm{prior}}) + (1 - w_L)\,\Delta F_{\mathrm{prior}}.$$

Three practical points follow:

1. **Attenuation in weak shells.** Where $w_L < 1$, true amplitude differences
   $\Delta F_{\mathrm{true}}$ are shrunk toward zero along with noise. That
   reduces noise in difference maps, but attenuates weak-shell signal when
   estimating occupancies or constructing extrapolated structure factors (for
   example in `Xtrapol8`).
2. **Unequal image counts per state.** When light and dark have very different
   multiplicities ($w_L \neq w_D$), the middle term
   $(w_L - w_D)(F_D - F_{D,\mathrm{prior}})$ leaks a non-smooth fraction of the
   dark structure itself into $\Delta \hat F$. Because that term is reproducible
   between independent half-merges, it can inflate $\mathrm{CC}(\Delta F)$ if
   states are not count-matched. When comparing $\Delta F$ statistics across
   series, match the light and dark crystal counts per state.
3. **Separate state surfaces.** Each state solves its own smooth $\Sigma_h$, so
   $(1 - w_L)\,\Delta F_{\mathrm{prior}}$ adds a smooth reciprocal-space term
   in prior-dominated shells. Inspecting strong and intermediate shells
   alongside dark-vs-dark null maps separates localized structural signal from
   any smooth state difference.

### Resolution fall-off and R-free

TorchSX represents $\Sigma_h$ as a smooth surface over resolution and direction
and pairs it with the sum-of-spots gauge tether
([How TorchSX works](how_it_works.md#gauge-freedom-and-the-sum-of-spots-tether))
so that the crystal's Wilson $B$ fall-off stays in the merged intensities $I_h$
rather than entering the predicted scales $K_j$. When evaluating
$R_{\mathrm{free}}$, inspect per-shell values alongside overall
$R_{\mathrm{free}}$, use a shared free set (`--free-from`), and pass
TorchSX's `F-obs` and `SIGF-obs` directly to refinement
([Getting started](getting_started.md#output-mtz-columns)).

## 3. Why the prior is kept (`--prior none` and Python estimators)

The CLI option `--prior none` (a uniform prior on $I \ge 0$) was removed in
v0.2.4 ([#24](https://github.com/HatPdotS/TorchSX/issues/24)). In log intensity
$v = \ln I$, the measure $\mathrm{d}I = e^v\,\mathrm{d}v$ grows exponentially
with $v$. When a weak reflection's combined likelihood does not fall off fast
enough within the finite quadrature window, the uniform-prior posterior has no
upper bound on the grid and runs off onto the top node, returning $F$ at the
grid ceiling with a standard deviation near zero. The Wilson prior closes off
the upper tail and keeps every reflection well-behaved.

For diagnostic comparisons on the already-located grid in Python,
`AmortizedTrainer.merge` supports `estimator="flat"` (posterior moments
weighted by $\mathrm{d}I$ alone, without the Wilson prior) and
`estimator="ml"` (grid maximum of the log-likelihood curve). `torchsx.train`
and `torchsx.merge` always export the Wilson posterior (`estimator="posterior"`).

## 4. Measuring prior dominance on your own data

`AmortizedTrainer.merge(..., return_likelihood=True)` returns the solved Wilson
surface alongside the posterior standard deviation so you can measure directly
where a merge transitions from data-dominated to prior-dominated:

```python
import torch
from torchsx.cli import _pipeline as P
from torchsx.cli.merge_nn import _build_parser
from torchsx.nn.train_amortized import AmortizedTrainer

args = _build_parser().parse_args(
    ["run/best.pt", "indexed.stream", "--cache", "run/prepared", "-o", "run/"]
)
ckpt = P.load_checkpoint(args.ckpt)
bundle = P.load_prep(args, recipe_defaults=ckpt.get("data") or {})
prep, params, scale, obj, S = P.build_stack(bundle, args, ckpt=ckpt)
cfg = P.trainer_config(
    S,
    max_obs_per_batch=P.READOUT_MAX_OBS,
    posterior_k_coarse=S["k_coarse"],
    posterior_m_fine=S["m_fine"],
    posterior_n_sigma=S["n_sigma"],
)
tr = AmortizedTrainer(prep, scale, obj, params, config=cfg)
tr.set_reciprocal_basis(S["basis"])
P.restore_checkpoint(tr, prep, ckpt, names=bundle.split_names)
scale.eval()

try:
    res = tr.merge(condition=None, estimator="posterior", return_likelihood=True)
finally:
    tr.close()

seen = res["seen"]
sigma_w = res["wilson_sigma"][seen]   # solved Wilson surface Sigma_h
centric = res["centric"][seen]        # bool
F_sd = res["F_sd"][seen]              # posterior sd[sqrt(I)]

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

## 5. Details: prior forms, basis and empirical-Bayes solve

### Wilson distributions

For each reflection $h$ in the state being merged, TorchSX places the Wilson
distribution on $I_h > 0$ using the space group's centric flags (`is_centric`):

$$p_W(I \mid h) = \begin{cases}
\displaystyle \frac{1}{\Sigma_h} \exp\!\left(-\frac{I}{\Sigma_h}\right) & h \text{ acentric}, \\[10pt]
\displaystyle \frac{1}{\sqrt{2\pi\,\Sigma_h\,I}} \exp\!\left(-\frac{I}{2\Sigma_h}\right) & h \text{ centric}.
\end{cases}$$

Both forms have mean $\mathbb{E}[I] = \Sigma_h$, while the centric form carries
an extra $I^{-1/2}$ factor and half the exponential rate, placing more
probability near zero. For an unconstrained reflection, the prior moments of
$\sqrt{I}$ are:

| Reflection type | $\mathbb{E}[\sqrt{I}] / \sqrt{\Sigma_h}$ | $\mathrm{sd}[\sqrt{I}] / \sqrt{\Sigma_h}$ |
|---|---|---|
| Acentric | $\sqrt{\pi} / 2 \approx 0.886$ | $\sqrt{1 - \pi / 4} \approx 0.463$ |
| Centric | $\sqrt{2 / \pi} \approx 0.798$ | $\sqrt{1 - 2 / \pi} \approx 0.603$ |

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

### Empirical-Bayes solve

The surface coefficients $\boldsymbol{\omega}$ are solved by empirical Bayes
(type-II maximum likelihood) rather than trained as network weights. On each
training batch, and again on the full accumulated log-likelihood curves of each
state at merge readout, TorchSX maximizes $\sum_h \log Z_h(\boldsymbol{\omega})$
by damped Newton steps in double precision. When fewer than 50 observed
reflections per coefficient are present, the surface stays at its starting
surface (the initial Wilson fit during training, or the checkpoint's stored
surface during `torchsx.merge`). Because the marginal likelihood is stationary
at $\hat{\boldsymbol{\omega}}$, the gradient with respect to the network
weights does not differentiate through the Newton solve.
