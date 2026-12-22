# How TorchSX works

TorchSX implements **amortized latent-scale merging (ALSM)**. This page
explains the physical model and architecture at a conceptual level. For the
full equations, network channels and quadrature specification, see the
[Model reference](model_reference.md); for the Wilson prior and prior
shrinkage, see [The Wilson prior and prior shrinkage](prior_and_shrinkage.md).

## Multiplicative scale variation and detection noise

In serial crystallography, each crystal is recorded as a single still image.
Repeated observations of the same reflection $h$ vary over orders of magnitude
with partiality, crystal volume, mosaicity and shot-to-shot beam spectrum. On
strongly diffracting reflections, this multiplicative scale variation is much
larger than photon-counting noise and strongly skewed: a small fraction of
well-positioned observations carries most of the photons, while grazing
observations sit near zero and can become negative after background
subtraction.

TorchSX models multiplicative scale variation and additive detection noise
separately. For observation $j$ of reflection $h$, the latent signal reaching
the detector aperture is

$$S_j = K_j\,e^{\varepsilon_j}\,I_{h(j)}, \qquad \mathbb{E}[e^{\varepsilon_j}] = 1,$$

where $I_h > 0$ is the reflection's unknown true intensity, $K_j$ is the
predicted mean scale of observation $j$, and $\varepsilon_j$ is a random
multiplicative scatter in log space drawn from a four-component asymmetric
Gaussian mixture predicted for that observation. Detection noise (photon
counting plus annulus or noise-model background uncertainty) acts on $S_j$,
keeping negative background-subtracted intensities without clipping or
truncation.

## Peer context and five-fold self-exclusion

A single observation's indexed excitation error is only approximate because the
crystal's refined orientation carries small errors and, at SASE XFELs, the
pulse spectrum fluctuates from shot to shot. The other reflections recorded on
the same crystal measure that crystal's actual state: which peers came out
strong or weak relative to their dataset-wide averages constrains both the
misorientation and the beam spectrum.

A shared fold-transformer network predicts $K_j$ and the scatter distribution
for every observation from the other observations on the same crystal:

1. Partition the crystal's reflections into five folds and mask one fold at a
   time.
2. Give the network the remaining four fifths with their geometry and their
   observed scales $y_i / \bar y_{h(i)}$ (dividing out each reflection's
   state-pooled plain mean removes intrinsic brightness).
3. Infer small corrections to the crystal's 3D orientation and photon energy,
   recompute excitation errors and scattering directions, and read out $K_j$
   and the scatter distribution for the masked fold.

Because each observation is predicted only from the pass in which its fold is
masked, its predicted scale and scatter are independent of its own measured
intensity in both value and gradient. The network also receives no state,
delay or timepoint labels, and no Miller indices $(h, k, l)$ or crystal-frame
directions.

Where the peers pin down the diffraction condition, the predicted scatter
distribution is narrow and the observation carries high weight. Where small
orientation or spectral uncertainties cause large partiality swings, the
predicted distribution widens and develops a lower tail, so a grazing
observation flattens out at high candidate intensities instead of overriding
well-measured observations of the same reflection.

## Marginal likelihood and posterior merging

Integrating out $\varepsilon_j$ against the photon-counting model produces a
per-observation likelihood $p(n_j \mid I, \theta_j)$ as a function of candidate
true intensity $I$. Combining all observations $\mathcal{O}_h$ of reflection
$h$ in one state with its Wilson prior $p_W(I \mid h)$ gives the marginal
likelihood $Z_h$ and posterior:

$$Z_h = \int_0^{\infty} p_W(I \mid h) \prod_{j \in \mathcal{O}_h} p(n_j \mid I, \theta_j)\,\mathrm{d}I, \qquad p(I \mid \{n_j\}_{j \in \mathcal{O}_h}) = \frac{p_W(I \mid h)}{Z_h} \prod_{j \in \mathcal{O}_h} p(n_j \mid I, \theta_j).$$

The network is trained on random batches of whole crystals by maximizing
$\sum_h \log Z_h$ (with the Wilson surface solved on each batch by empirical
Bayes). No point estimate of $I_h$ enters the loss, so training scores the same
marginal integral used at merge time. Because the scatter distribution is
normalized, widening it flattens the likelihood and lowers $\log Z_h$, while
narrowing it too far causes discordant observations to clash and lowers
$\log Z_h$.

At merge readout, integrating the same 1D posterior over all crystals of a
state yields the output MTZ columns directly:

$$F_h = \mathbb{E}\!\left[\sqrt{I_h}\right], \qquad \sigma(F_h) = \mathrm{sd}\!\left[\sqrt{I_h}\right].$$

## Gauge freedom and the sum-of-spots tether

The likelihood depends on scale and intensity only through their product
$K_j I_h$. Multiplying every scale by a smooth function $g(h)$ of reciprocal
space and dividing every $I_h$ by $g(h)$ leaves the likelihood unchanged, and
because the empirical-Bayes Wilson surface $\Sigma_h$ moves with $I_h$, it
cannot anchor that direction on its own.

The raw counts do. Across random still orientations, observations of a
reflection sample its rocking curve evenly, so the arithmetic mean of their
scales is the rocking-curve integral — the sum of the reflection's spots.
With `--tether gauge` (the default), a penalty on each batch keeps the mean of
$K$ free of smooth trends in resolution and direction (and across phase classes
when pseudo-translation is active). At its minimum the tether introduces no
bias while keeping physical resolution fall-off and anisotropy in $I_h$ and
partiality in $K_j$. See [Sum-of-spots tether](cli.md#sum-of-spots-tether) and
[Model reference](model_reference.md#gauge-tether).

## Transfer across data and states

No parameters are tied to individual reflections, crystals or observations.
Once trained, a checkpoint can merge new streams, additional delays or new
ligand soaks directly with `torchsx.merge` — solving the empirical-Bayes Wilson
surface of each new state on its own observations — or continue training with
`--resume`.
