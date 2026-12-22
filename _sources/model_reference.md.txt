# Model reference

This page gives the full generative equations, network input channels, gauge
tether and numerical quadrature used by TorchSX. For a conceptual overview, see
[How TorchSX works](how_it_works.md); for the Wilson prior and empirical-Bayes
surface solve, see [The Wilson prior and prior shrinkage](prior_and_shrinkage.md).

## Units and photon counts

Each observation $j$ of canonical reflection $h(j)$ on crystal $c(j)$ enters as
a background-subtracted intensity $I_j^{\mathrm{ADU}}$, an uncertainty
$\sigma_j^{\mathrm{ADU}}$, a per-pixel annulus background $\bar b_j$, and the
integration radii ($N_{\mathrm{peak}}$ aperture pixels, $N_{\mathrm{bg}}$
annulus pixels, area ratio $r = N_{\mathrm{peak}} / N_{\mathrm{bg}}$). Dividing
by the detector gain $g$ (ADU per photon; see [Gain](cli.md#gain)) puts all
counts in photons:

$$y_j = \frac{I_j^{\mathrm{ADU}}}{g}, \qquad b_j = \frac{N_{\mathrm{peak}}\,\bar b_j}{g}, \qquad n_j = \max(y_j + b_j,\, 0).$$

Negative values ($y_j < 0$) occur whenever the aperture count falls below the
background estimate and are kept. For `probixi` `.duckdb` inputs, recorded disk
pixel counts and the per-disk `background_model` with its measured variance
replace the uniform ring formula (see [probixi](datasources/probixi.md)).

## Latent scale and scatter mixture

Each reflection $h$ in a state has an unknown positive true intensity $I_h > 0$
with a Wilson prior $p_W(I_h \mid h)$. Given the predicted parameters
$\theta_j$ of observation $j$, the latent signal reaching the aperture is

$$S_j = K_j\,e^{\varepsilon_j}\,I_{h(j)}, \qquad \varepsilon_j \sim p(\varepsilon \mid \theta_j), \qquad \mathbb{E}[e^{\varepsilon_j}] = 1.$$

Without scale scatter ($\varepsilon_j \equiv 0$), this reduces to the
multiplicative model $S_j = K_j I_h$.

The scatter $\varepsilon_j$ in log space is a mixture of $M = 4$ continuous
two-width Gaussians:

$$\mathcal{G}(\varepsilon;\,\varepsilon_0, a_{\mathrm{lo}}, a_{\mathrm{hi}}) = \frac{2}{\sqrt{\pi}\,(a_{\mathrm{lo}} + a_{\mathrm{hi}})} \exp\!\left[-\left(\frac{\varepsilon - \varepsilon_0}{a(\varepsilon)}\right)^2\right], \qquad a(\varepsilon) = \begin{cases} a_{\mathrm{lo}} & \varepsilon < \varepsilon_0, \\ a_{\mathrm{hi}} & \varepsilon \ge \varepsilon_0, \end{cases}$$

$$p(\varepsilon_j) = \sum_{k=0}^{M-1} \pi_{jk}\,\mathcal{G}(\varepsilon_j;\,\delta_j + o_{jk},\, a_{\mathrm{lo},jk},\, a_{\mathrm{hi},jk}).$$

Component 0 is anchored as a symmetric Gaussian at offset 0 with base width
$w_{0,j}$; components 1–3 carry predicted offsets and lower/upper log-width
shifts. Gaussian tails give a finite closed-form $\mathbb{E}[e^{\varepsilon}]$
at any width (so $\delta_j$ enforces $\mathbb{E}[e^{\varepsilon_j}] = 1$
analytically, keeping $K_j$ the mean scale) and provide an analytic cumulative
distribution function for the lower tail of the inner integral.

## Detection quasi-likelihood and inner integral

The true aperture background $\beta_j$ is unknown and estimated from an annulus
count $m_j \sim \mathrm{Pois}(\beta_j / r)$ as $b_j = r\,m_j$. Marginalizing
over $\beta_j$ gives a posterior background mean $b_j + r$ and leading-order
variance $r\,b_j$. TorchSX models the aperture photon count with an
overdispersed Poisson quasi-likelihood:

$$\log L(n \mid S, b) = -\frac{D(n, \mu)}{2\phi} - \frac{\log\phi}{2} + \log\mathrm{Pois}(n \mid n), \qquad \mu = S + b + r, \qquad \phi = \frac{\mu + r\,b}{\mu},$$

where $D(n, \mu) = 2[n\log(n/\mu) - (n - \mu)]$ is the Poisson deviance. For
known background ($r = 0$) this reduces to exact Poisson counting; for $r > 0$,
$\phi$ accounts for annulus background noise. Optional `--detector-noise` adds
global or per-panel variance terms $A + B(\lambda + \sigma_b^2)$.

Integrating out $\varepsilon_j$ yields the per-observation likelihood as a
function of candidate true intensity $I$:

$$p(n_j \mid I, \theta_j) = \int_{-\infty}^{\infty} L\!\left(n_j\,\middle|\,K_j I e^{\varepsilon},\, b_j\right) p(\varepsilon \mid \theta_j)\,\mathrm{d}\varepsilon.$$

## Outer marginalization, training loss and readout

Combining all observations $\mathcal{O}_h$ of reflection $h$ in one state with
the Wilson prior gives the marginal likelihood $Z_h$ and posterior over $I_h$:

$$Z_h = \int_0^{\infty} p_W(I \mid h) \prod_{j \in \mathcal{O}_h} p(n_j \mid I, \theta_j)\,\mathrm{d}I, \qquad p(I \mid \{n_j\}_{j \in \mathcal{O}_h}) = \frac{p_W(I \mid h)}{Z_h} \prod_{j \in \mathcal{O}_h} p(n_j \mid I, \theta_j).$$

Training minimizes the negative log marginal likelihood per observation plus
the gauge tether penalty, with the Wilson surface coefficients
$\hat{\boldsymbol\omega}$ solved on each batch:

$$\mathcal{L}(\psi) = -\frac{1}{N_{\mathrm{obs}}} \sum_{h \in \text{batch}} \log Z_h(\psi, \hat{\boldsymbol\omega}) + \lambda_{\mathcal{T}}\,\mathcal{T}(\psi), \qquad \hat{\boldsymbol\omega} = \arg\max_{\boldsymbol\omega} \sum_{h \in \text{batch}} \log Z_h(\psi, \boldsymbol\omega).$$

At merge readout, the same 1D posterior integral over all crystals of a state
gives

$$\hat I_h = \mathbb{E}[I_h], \qquad \sigma(\hat I_h) = \mathrm{sd}[I_h], \qquad F_h = \mathbb{E}\!\left[\sqrt{I_h}\right], \qquad \sigma(F_h) = \mathrm{sd}\!\left[\sqrt{I_h}\right].$$

## Network architecture and input channels

All continuous inputs are robustly standardized once over the dataset and
stored in the checkpoint:

- **Self geometry (10 channels):** $(\sin\theta / \lambda)^2$, signed
  excitation error, lab-frame scattering unit vector $(q_x, q_y, q_z)$, photon
  energy, crystal diffraction limit, detector fast/slow pixel coordinates and
  panel index (plus `disk_pix` for `probixi` runs, and phase cosines
  `phase_c0..` when pseudo-translation is active).
- **Peer context (7 measurement channels, visible peers only):**
  $\mathrm{sign}(y)\log(1+|y|)$, $\log\sigma$, $y/\sigma$ (clipped to
  $[-50, 50]$), $\log(1 + \max(b, 0))$, $\log\bar y_h$, observed scale
  $y / \bar y_h$ (clipped to $[-20, 20]$), and a bounded ratio
  $(y/\sigma)_{\mathrm{clip}}(\sigma/\bar y_h)_{\mathrm{clip}}$, where
  $\bar y_h$ is the state-pooled plain mean count of reflection $h$.
- **Crystal metadata (12 channels):** unit cell $(a, b, c, \alpha, \beta, \gamma)$,
  photon energy, crystal diffraction limit, $\log(1 + n_{\mathrm{refl}})$,
  detector shifts $(x, y)$ and peak count (plus $\log n_{\mathrm{vis}}$ and
  extra per-crystal diagnostics for `probixi` runs).

`ObsFeatureSpec` enforces the input exclusions in code: requesting any
context-only channel in self features, or any condition/state field in any
tier, raises `ValueError`. Miller indices $(h, k, l)$ and crystal-frame
directions are not exposed as features.

Each crystal's observations are partitioned round-robin (by canonical reflection
index) into five folds. The crystal is encoded once per fold: masked tokens
carry geometry plus a learned mask embedding, visible peers carry geometry and
context, and a crystal token carries crystal metadata. Two self-attention
blocks (width 128, 8 heads) mix all tokens; after each block, a zero-initialized
head on the crystal token predicts an incremental 3D rotation and relative
photon-energy shift, recomputing excitation errors and scattering directions. A
cross-attention block then reads out the masked fold's tokens into linear heads
predicting $\log K_j$ and the scatter mixture.

## Gauge tether

With `--tether gauge` (the default), each batch fits a log-link model
$K_j \approx \exp[\kappa_{c(j)} + \mathbf{t}_{h(j)}^{\!\top}\boldsymbol\tau]$
over the smooth reciprocal-space basis $\mathbf{t}_h$ (without $T_0$, which the
per-crystal constants $\kappa$ absorb) via one Newton step from
$\boldsymbol\tau = 0$, penalizes
$\mathcal{T} = \langle (\mathbf{t}_{h(j)}^{\!\top}\boldsymbol\tau)^2 \rangle$,
and fixes the scalar gauge via the batch median of $\log K$. When
pseudo-translation is active, a `phase` term holds the mean of $K$ in each
phase class as well (see [Pseudo-translation](cli.md#pseudo-translation)).

## Numerical quadrature

Individual observation log-likelihood curves $\log p(n_j \mid \log I, \theta_j)$
are broad (single-observation width), whereas their sum over many observations
is narrow. TorchSX evaluates the inner 192-node integral (plus analytic lower
tail) at a coarse set of outer $\log I$ nodes (31 in training, 63 at readout),
accumulates the sum over observations on that coarse grid, and linearly
interpolates the summed curve onto a fine grid (129 nodes in training, 257 at
readout). Because linear interpolation commutes with summation, the
$(N_{\mathrm{obs}}, M_{\mathrm{fine}})$ tensor is never materialized, and fused
Triton kernels run the inner quadrature without storing its integrand in memory.
Grid placement is detached; at readout, three progressively narrowed locating
passes (half-widths 8.0, 1.0 and 0.125 nats) centre the grid before the final
accumulation.
