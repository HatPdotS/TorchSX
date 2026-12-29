"""Training objective of the amortised scale model.

:class:`MarginalNLL` is the marginal likelihood of each observation, with the
multiplicative scatter integrated out of the detection likelihood::

    log p_j = log INT p_det(n_j | S, bg_j) . p_scatter(log S - log_mean_j) d log S

evaluated by the quadrature stack.  On CUDA the quadrature dispatches to Triton
kernels that take the per-observation scatter parameters, never materialise the
``(M, K)`` integrand and return analytic gradients, so the marginal costs tens
of MB per million observations against several GB of network activations.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from torchsx.merging.scatter.mixture import PredictedMixtureScatter

__all__ = ["MarginalNLL"]


class MarginalNLL(nn.Module):
    """Per-observation ``-log p`` via the existing quadrature stack.

    Parameters
    ----------
    quadrature
        Any :class:`~torchsx.merging.quadrature.base.Quadrature`.
    likelihood
        Detection likelihood; ``Poisson`` for counts.
    chunk_size
        Observations per quadrature call, or ``None`` for one call.  Chunk
        boundaries must not split a crystal if the caller is also pooling — but
        the pooling happens upstream in the encoder, so any split is safe here.
    checkpoint_chunks
        Recompute each chunk's ``(M, K)`` integrand in the backward pass rather
        than storing it.  **Chunking alone saves nothing**: concatenating the
        chunk outputs keeps every chunk's graph alive until backward, so peak
        memory is the same as one call, which exceeds a 40 GB card at ~1e6
        observations with a per-observation grid.
    """

    def __init__(
        self, quadrature, likelihood, *,
        chunk_size: int | None = None,
        checkpoint_chunks: bool = True,
        detector_noise=None,
    ) -> None:
        super().__init__()
        self.quadrature = quadrature
        self.likelihood = likelihood
        self.chunk_size = chunk_size
        self.checkpoint_chunks = bool(checkpoint_chunks)
        #: Learned detector noise (:class:`~torchsx.merging.likelihood.detector_noise.DetectorNoise`):
        #: the counting variance becomes ``A + B (lam + sig_b2)`` per panel,
        #: fitted with the network, or ``A + B S`` per observation as the source
        #: recorded it (:class:`~torchsx.merging.likelihood.detector_noise.ProbixiNoise`).
        #: ``None`` is the plain detection model.
        self.detector_noise = detector_noise
        self._noise_cache: tuple | None = None

    def noise_terms(self, meta) -> tuple[Tensor, Tensor] | None:
        """``(A, B)`` per observation of ``meta`` (gathered by panel), ``(A', B)`` for the
        source's own variance, or ``None``.

        Cached on the batch object (held, so its id cannot be reused), the grad
        mode and the parameters' versions: the locate scans and outer nodes of one
        step share one gather and one graph, and a no-grad gather is never reused
        by the loss pass.
        """
        dn = self.detector_noise
        if dn is None:
            return None
        if getattr(dn, "kind", None) == "probixi" and (
                float(getattr(self.likelihood, "bg_var_factor", 0.0) or 0.0)
                or getattr(self.likelihood, "bg_var_per_obs", False)):
            # A' = A - B bg assumes sig_b2 = 0: A already holds the background estimate's variance
            raise ValueError("probixi detector noise needs a likelihood without bg_var_factor "
                             "or bg_var_per_obs")
        versions = tuple(p._version for p in dn.parameters())
        c = self._noise_cache
        if (c is not None and c[0] is meta and c[1] == torch.is_grad_enabled()
                and c[2] == versions):
            return c[3]
        terms = dn.obs_terms(meta)
        self._noise_cache = (meta, torch.is_grad_enabled(), versions, terms)
        return terms

    def _marginal(self, scatter, params, log_mean, n_ph, bg, meta, obs_range, noise=None) -> Tensor:
        """``log p(n | log_mean)`` with the scatter integrated out.

        The quadrature owns mixture integration, including any fused path.
        ``noise`` (detector noise terms) is passed only when present, so
        quadratures that do not implement it refuse rather than drop it.
        """
        kw = {} if noise is None else {"noise": noise}
        if isinstance(scatter, PredictedMixtureScatter):
            return self.quadrature.marginalize_mixture(
                scatter, self.likelihood, log_mean, n_ph, bg, params, meta,
                obs_range=obs_range, **kw,
            )
        return self.quadrature.marginalize_signal(
            scatter, self.likelihood, log_mean, n_ph, bg, params, meta, obs_range=obs_range, **kw,
        )

    def log_prob(
        self, scatter, params, log_mean: Tensor, n_ph: Tensor, bg: Tensor, meta
    ) -> Tensor:
        n = log_mean.shape[0]
        cs = self.chunk_size or n
        if cs >= n:
            noise = self.noise_terms(meta)
            return self._marginal(scatter, params, log_mean, n_ph, bg, meta, (0, n), noise)
        parts = []
        for s in range(0, n, cs):
            e = min(s + cs, n)
            sub = meta.slice(s, e)

            def _chunk(lm, nn, bb, _sub=sub, _s=s, _e=e):
                noise = self.noise_terms(_sub)
                return self._marginal(scatter, params, lm, nn, bb, _sub, (_s, _e), noise)

            args = (log_mean[s:e], n_ph[s:e], bg[s:e])
            if self.checkpoint_chunks and torch.is_grad_enabled():
                lp = torch.utils.checkpoint.checkpoint(
                    _chunk, *args, use_reentrant=False
                )
            else:
                lp = _chunk(*args)
            parts.append(lp)
        return torch.cat(parts)

    def forward(
        self, scatter, params, log_mean: Tensor, n_ph: Tensor, bg: Tensor, meta,
        *, mask: Tensor | None = None,
    ) -> Tensor:
        lp = self.log_prob(scatter, params, log_mean, n_ph, bg, meta)
        if mask is not None:
            lp = lp[mask]
        return -lp.sum()
