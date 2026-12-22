"""Generate monochrome + single-accent SVG figures (light and dark) for TorchSX docs."""

from __future__ import annotations

import math
import random
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "_static"
OUT.mkdir(parents=True, exist_ok=True)

THEMES = {
    "": {
        "BG": "#ffffff",
        "INK": "#1f2328",
        "MUTED": "#656d76",
        "LIGHT": "#9aa4b2",
        "GRID": "#e6e8ec",
        "ACCENT": "#ec3013",
    },
    "_dark": {
        "BG": "#131416",
        "INK": "#e6edf3",
        "MUTED": "#9ca3af",
        "LIGHT": "#6e7681",
        "GRID": "#2a2e35",
        "ACCENT": "#f2553a",
    },
}


def logsumexp(xs: list[float]) -> float:
    m = max(xs)
    if not math.isfinite(m):
        return float("-inf")
    return m + math.log(sum(math.exp(x - m) for x in xs))


def split_normal_centering(a_lo: float, a_hi: float) -> float:
    t_lo = (a_lo / (a_lo + a_hi)) * math.exp(0.25 * a_lo * a_lo) * math.erfc(0.5 * a_lo)
    t_hi = (a_hi / (a_lo + a_hi)) * math.exp(0.25 * a_hi * a_hi) * math.erfc(-0.5 * a_hi)
    return -math.log(t_lo + t_hi)


def overdispersed_poisson_loglik(n: float, S: float, b: float, r: float = 0.5) -> float:
    mu = max(S + b + r, 1e-6)
    phi = (mu + r * max(b, 0.0)) / mu
    if n > 0:
        dev = 2.0 * (n * math.log(n / mu) - (n - mu))
    else:
        dev = 2.0 * mu
    return -dev / (2.0 * phi) - 0.5 * math.log(phi)


def obs_loglik_curve(
    v_grid: list[float], n: float, b: float, K: float, a_lo: float, a_hi: float, r: float = 0.5
) -> list[float]:
    delta = split_normal_centering(a_lo, a_hi)
    e_lo = delta - 6.0 * a_lo
    e_hi = delta + 6.0 * a_hi
    n_e = 141
    de = (e_hi - e_lo) / (n_e - 1)
    eps = [e_lo + i * de for i in range(n_e)]
    norm_c = math.log(2.0 / (math.sqrt(math.pi) * (a_lo + a_hi)))
    log_pe = []
    for e in eps:
        a = a_lo if e < delta else a_hi
        log_pe.append(norm_c - ((e - delta) / a) ** 2 + math.log(de))
    log_pe[0] -= math.log(2.0)
    log_pe[-1] -= math.log(2.0)

    out = []
    for v in v_grid:
        I = math.exp(v)
        terms = [
            log_pe[i] + overdispersed_poisson_loglik(n, K * I * math.exp(eps[i]), b, r=r)
            for i in range(n_e)
        ]
        out.append(logsumexp(terms))
    return out


def wilson_posterior(
    v_grid: list[float], log_lik: list[float], sigma: float, centric: bool = False
):
    dv = v_grid[1] - v_grid[0]
    rate = 0.5 / sigma if centric else 1.0 / sigma
    log_prior = []
    log_post = []
    n_pts = len(v_grid)
    for i, (v, ll) in enumerate(zip(v_grid, log_lik)):
        I = math.exp(v)
        lp = (
            0.5 * v - I * rate - 0.5 * math.log(2.0 * math.pi * sigma)
            if centric
            else v - I * rate - math.log(sigma)
        )
        w_end = -math.log(2.0) if (i == 0 or i == n_pts - 1) else 0.0
        log_prior.append(lp + w_end)
        log_post.append(ll + lp + w_end)
    lse_pr = logsumexp(log_prior)
    lse_po = logsumexp(log_post)
    # Undo endpoint weight when returning continuous density in ln I
    pr_pdf = []
    po_pdf = []
    for i in range(n_pts):
        corr = 2.0 if (i == 0 or i == n_pts - 1) else 1.0
        pr_pdf.append(corr * math.exp(log_prior[i] - lse_pr) / dv)
        po_pdf.append(corr * math.exp(log_post[i] - lse_po) / dv)
    w = [math.exp(x - lse_po) for x in log_post]
    mean_I = sum(wi * math.exp(v) for wi, v in zip(w, v_grid))
    mean_F = sum(wi * math.exp(0.5 * v) for wi, v in zip(w, v_grid))
    sd_F = math.sqrt(max(mean_I - mean_F * mean_F, 0.0))
    sd_prior = math.sqrt((1.0 - 2.0 / math.pi) if centric else (1.0 - math.pi / 4.0)) * math.sqrt(sigma)
    return pr_pdf, po_pdf, mean_I, mean_F, sd_F, sd_F / sd_prior


def make_prior_regimes_svgs() -> None:
    # Wide integration grid (1e-6 to 1e4) avoids clipping the lower centric tail;
    # plot the display window [1e-2, 1e3].
    v_int_min, v_int_max = math.log(1e-6), math.log(1e4)
    n_int = 521
    dv = (v_int_max - v_int_min) / (n_int - 1)
    v_int = [v_int_min + i * dv for i in range(n_int)]

    v_min, v_max = math.log(1e-2), math.log(1e3)
    vis = [i for i, v in enumerate(v_int) if v_min - 1e-9 <= v <= v_max + 1e-9]
    v_vis = [v_int[i] for i in vis]

    ll_1a = obs_loglik_curve(v_int, n=55.0, b=15.0, K=1.0, a_lo=0.55, a_hi=0.35)
    ll_a = [20.0 * x for x in ll_1a]
    pr_a, po_a, mI_a, mF_a, sF_a, dom_a = wilson_posterior(v_int, ll_a, sigma=50.0, centric=False)

    ll_1b_sharp = obs_loglik_curve(v_int, n=4.0, b=4.0, K=1.0, a_lo=0.40, a_hi=0.30)
    ll_b_sharp = [6.0 * x for x in ll_1b_sharp]
    pr_b, po_bs, mI_bs, mF_bs, sF_bs, dom_bs = wilson_posterior(v_int, ll_b_sharp, sigma=50.0, centric=False)

    ll_1b_graze = obs_loglik_curve(v_int, n=4.0, b=4.0, K=0.15, a_lo=2.0, a_hi=0.40)
    ll_b_graze = [6.0 * x for x in ll_1b_graze]
    _, po_bg, mI_bg, mF_bg, sF_bg, dom_bg = wilson_posterior(v_int, ll_b_graze, sigma=50.0, centric=False)

    ll_1c = obs_loglik_curve(v_int, n=120.0, b=120.0, K=1.0, a_lo=0.80, a_hi=0.40)
    ll_c = [3.0 * x for x in ll_1c]
    pr_ca, po_ca, mI_ca, mF_ca, sF_ca, dom_ca = wilson_posterior(v_int, ll_c, sigma=2.0, centric=False)
    pr_cc, po_cc, mI_cc, mF_cc, sF_cc, dom_cc = wilson_posterior(v_int, ll_c, sigma=2.0, centric=True)

    print("Figure 1 exact values (wide grid [1e-6, 1e4]):")
    print(f"  (a) Data-dominated:            E[I]={mI_a:.2f}, F={mF_a:.2f}+/-{sF_a:.2f}, sigma/sigma_prior={dom_a:.2f}")
    print(f"  (b) Zero net counts K=1:       E[I]={mI_bs:.2f}, F={mF_bs:.2f}+/-{sF_bs:.2f}, sigma/sigma_prior={dom_bs:.2f}")
    print(f"  (b) Zero net counts K=0.15:    E[I]={mI_bg:.2f}, F={mF_bg:.2f}+/-{sF_bg:.2f}, sigma/sigma_prior={dom_bg:.2f}")
    print(f"  (c) Prior-dom acentric:        E[I]={mI_ca:.2f}, F={mF_ca:.2f}+/-{sF_ca:.2f}, sigma/sigma_prior={dom_ca:.2f}")
    print(f"  (c) Prior-dom centric:         E[I]={mI_cc:.2f}, F={mF_cc:.2f}+/-{sF_cc:.2f}, sigma/sigma_prior={dom_cc:.2f}")

    def sl(arr: list[float]) -> list[float]:
        return [arr[i] for i in vis]

    def norm_lik(ll: list[float]) -> list[float]:
        m = max(ll)
        return [math.exp(x - m) for x in ll]

    W, H = 780, 252
    pw, ph = 216, 148
    gap = 36
    x0s = [34, 34 + pw + gap, 34 + 2 * (pw + gap)]
    y0 = 40

    def polyline(xs: list[float], ys: list[float], x0: float, ymax: float) -> str:
        pts = []
        for vx, yv in zip(xs, ys):
            px = x0 + (vx - v_min) / (v_max - v_min) * pw
            py = y0 + ph - (yv / ymax) * ph
            pts.append(f"{px:.1f},{py:.1f}")
        return "M" + "L".join(pts)

    panels = [
        ("a", "Data-dominated", "N=20, y=40, b=15, Σ=50", x0s[0]),
        ("b", "Bounded from above", "N=6, y=0 (n=b=4), Σ=50", x0s[1]),
        ("c", "Prior-dominated", "N=3, y=0, b=120, Σ=2", x0s[2]),
    ]

    for suffix, c in THEMES.items():
        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, sans-serif">',
            f'<rect width="{W}" height="{H}" fill="{c["BG"]}"/>',
        ]
        for idx, (letter, title, sub, x0) in enumerate(panels):
            parts.append(f'<text x="{x0}" y="17" font-size="11.5" font-weight="700" fill="{c["INK"]}">{letter}  <tspan font-weight="600">{title}</tspan></text>')
            parts.append(f'<text x="{x0}" y="31" font-size="9.5" fill="{c["MUTED"]}">{sub}</text>')
            for p in (-2, -1, 0, 1, 2, 3):
                vx = math.log(10.0 ** p)
                px = x0 + (vx - v_min) / (v_max - v_min) * pw
                parts.append(f'<line x1="{px:.1f}" y1="{y0}" x2="{px:.1f}" y2="{y0 + ph}" stroke="{c["GRID"]}" stroke-width="0.9"/>')
                lbl = "10⁻²" if p == -2 else ("10⁻¹" if p == -1 else str(10 ** p))
                parts.append(f'<text x="{px:.1f}" y="{y0 + ph + 14}" text-anchor="middle" font-size="9" fill="{c["MUTED"]}">{lbl}</text>')
            parts.append(f'<line x1="{x0}" y1="{y0 + ph}" x2="{x0 + pw}" y2="{y0 + ph}" stroke="{c["INK"]}" stroke-width="1"/>')
            parts.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + ph}" stroke="{c["INK"]}" stroke-width="1"/>')
            parts.append(f'<text x="{x0 + pw / 2:.1f}" y="{y0 + ph + 28}" text-anchor="middle" font-size="9.5" fill="{c["MUTED"]}">True intensity I (photons)</text>')

            if idx == 0:
                pr_v, po_v, ll_v = sl(pr_a), sl(po_a), sl(ll_a)
                ymax = max(max(po_v), max(pr_v)) * 1.15
                lik_a = [x * ymax * 0.85 for x in norm_lik(ll_v)]
                parts.append(f'<path d="{polyline(v_vis, pr_v, x0, ymax)}" fill="none" stroke="{c["LIGHT"]}" stroke-width="1.4" stroke-dasharray="4 3"/>')
                parts.append(f'<path d="{polyline(v_vis, lik_a, x0, ymax)}" fill="none" stroke="{c["MUTED"]}" stroke-width="1.4"/>')
                parts.append(f'<path d="{polyline(v_vis, po_v, x0, ymax)}" fill="none" stroke="{c["ACCENT"]}" stroke-width="2.1"/>')
                parts.append(f'<text x="{x0 + 6}" y="{y0 + 14}" font-size="8.7" fill="{c["ACCENT"]}" font-weight="600">posterior (σ/σ_prior = {dom_a:.2f})</text>')
                parts.append(f'<text x="{x0 + 6}" y="{y0 + 26}" font-size="8.4" fill="{c["MUTED"]}">likelihood (peak-norm.)</text>')
                parts.append(f'<text x="{x0 + 6}" y="{y0 + 38}" font-size="8.4" fill="{c["LIGHT"]}">Wilson prior (dashed)</text>')
            elif idx == 1:
                pr_v, pbs_v, pbg_v = sl(pr_b), sl(po_bs), sl(po_bg)
                ymax = max(max(pbs_v), max(pbg_v), max(pr_v)) * 1.15
                parts.append(f'<path d="{polyline(v_vis, pr_v, x0, ymax)}" fill="none" stroke="{c["LIGHT"]}" stroke-width="1.4" stroke-dasharray="4 3"/>')
                parts.append(f'<path d="{polyline(v_vis, pbg_v, x0, ymax)}" fill="none" stroke="{c["INK"]}" stroke-width="1.7"/>')
                parts.append(f'<path d="{polyline(v_vis, pbs_v, x0, ymax)}" fill="none" stroke="{c["ACCENT"]}" stroke-width="2.1"/>')
                parts.append(f'<text x="{x0 + 6}" y="{y0 + 14}" font-size="8.6" fill="{c["ACCENT"]}" font-weight="600">K=1, narrow (E[I]={mI_bs:.2f})</text>')
                parts.append(f'<text x="{x0 + 6}" y="{y0 + 26}" font-size="8.4" fill="{c["INK"]}">K=0.15, heavy tail (E[I]={mI_bg:.2f})</text>')
                parts.append(f'<text x="{x0 + 6}" y="{y0 + 38}" font-size="8.4" fill="{c["LIGHT"]}">Wilson prior (Σ=50)</text>')
            else:
                pr_v, pca_v, pcc_v, ll_v = sl(pr_ca), sl(po_ca), sl(po_cc), sl(ll_c)
                ymax = max(max(pca_v), max(pcc_v), max(pr_v)) * 1.15
                lik_c = [x * ymax * 0.88 for x in norm_lik(ll_v)]
                parts.append(f'<path d="{polyline(v_vis, lik_c, x0, ymax)}" fill="none" stroke="{c["LIGHT"]}" stroke-width="1.3"/>')
                parts.append(f'<path d="{polyline(v_vis, pr_v, x0, ymax)}" fill="none" stroke="{c["MUTED"]}" stroke-width="1.4" stroke-dasharray="4 3"/>')
                parts.append(f'<path d="{polyline(v_vis, pca_v, x0, ymax)}" fill="none" stroke="{c["ACCENT"]}" stroke-width="2.1"/>')
                parts.append(f'<path d="{polyline(v_vis, pcc_v, x0, ymax)}" fill="none" stroke="{c["INK"]}" stroke-width="1.7"/>')
                parts.append(f'<text x="{x0 + 6}" y="{y0 + 14}" font-size="8.6" fill="{c["ACCENT"]}" font-weight="600">acentric (σ/σ_prior={dom_ca:.2f})</text>')
                parts.append(f'<text x="{x0 + 6}" y="{y0 + 26}" font-size="8.4" fill="{c["INK"]}">centric (σ/σ_prior={dom_cc:.2f})</text>')
                parts.append(f'<text x="{x0 + 6}" y="{y0 + 38}" font-size="8.4" fill="{c["LIGHT"]}">likelihood (peak-norm.)</text>')

        parts.append(f'<text x="12" y="{y0 + ph / 2:.1f}" transform="rotate(-90 12 {y0 + ph / 2:.1f})" text-anchor="middle" font-size="9.5" fill="{c["MUTED"]}">Density in ln I</text>')
        parts.append("</svg>")
        (OUT / f"prior_regimes{suffix}.svg").write_text("\n".join(parts) + "\n", encoding="utf-8")


def poisson_sample(lam: float, rng: random.Random) -> float:
    if lam <= 0:
        return 0.0
    if lam < 30.0:
        L = math.exp(-lam)
        k = 0
        p = 1.0
        while p > L:
            k += 1
            p *= rng.random()
        return float(k - 1)
    return max(0.0, round(rng.gauss(lam, math.sqrt(lam))))


def pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy) if dx > 0 and dy > 0 else 0.0


def solve4(A: list[list[float]], b: list[float]) -> list[float]:
    M = [list(A[i]) + [b[i]] for i in range(4)]
    for col in range(4):
        piv = max(range(col, 4), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        if abs(M[col][col]) < 1e-12:
            return [0.0] * 4
        inv = 1.0 / M[col][col]
        for j in range(col, 5):
            M[col][j] *= inv
        for r in range(4):
            if r != col:
                f = M[r][col]
                for j in range(col, 5):
                    M[r][j] -= f * M[col][j]
    return [M[i][4] for i in range(4)]


def make_prior_consequences_svgs() -> None:
    rng = random.Random(19)
    # 3D reciprocal lattice (56 x 64 x 74 A orthorhombic octant, d >= 1.68 A: 31,056 reflections)
    a, b, c = 56.0, 64.0, 74.0
    d_min = 1.68
    s_max = 1.0 / d_min
    hkls = []
    for h in range(int(a * s_max) + 1):
        for k in range(int(b * s_max) + 1):
            for l in range(int(c * s_max) + 1):
                if h == 0 and k == 0 and l == 0:
                    continue
                sx, sy, sz = h / a, k / b, l / c
                s2 = 0.25 * (sx * sx + sy * sy + sz * sz)
                d = 1.0 / (2.0 * math.sqrt(s2))
                if d >= d_min:
                    hkls.append((h, k, l, sx, sy, sz, s2, d))
    hkls.sort(key=lambda t: t[6])
    n_hkl = len(hkls)

    def post_moments(n_tot: float, N: int, bg: float, sig: float):
        I_mle = max(n_tot / N - bg, 0.0)
        sd_est = math.sqrt(max(n_tot, 1.0)) / N
        n_pts = 101
        if I_mle > 6.0 * sd_est and sd_est < 0.5 * sig:
            I_lo = max(1e-6, I_mle - 8.0 * sd_est)
            I_hi = I_mle + 8.0 * sd_est
            dI = (I_hi - I_lo) / (n_pts - 1)
            Is = [I_lo + i * dI for i in range(n_pts)]
            lw = []
            for i, I in enumerate(Is):
                mu = N * (I + bg)
                ll = n_tot * math.log(mu) - mu if n_tot > 0 else -mu
                w_end = -math.log(2.0) if (i == 0 or i == n_pts - 1) else 0.0
                lw.append(ll - I / sig - math.log(sig) + w_end)
        else:
            I_hi = max(sig * 14.0, I_mle + 8.0 * sd_est + 0.5)
            I_lo = max(1e-6, min(sig * 1e-4, I_hi * 1e-5))
            v_lo, v_hi = math.log(I_lo), math.log(I_hi)
            dv = (v_hi - v_lo) / (n_pts - 1)
            vs = [v_lo + i * dv for i in range(n_pts)]
            Is = [math.exp(v) for v in vs]
            lw = []
            for i, (v, I) in enumerate(zip(vs, Is)):
                mu = N * (I + bg)
                ll = n_tot * math.log(mu) - mu if n_tot > 0 else -mu
                w_end = -math.log(2.0) if (i == 0 or i == n_pts - 1) else 0.0
                lw.append(ll + v - I / sig - math.log(sig) + w_end)
        lse = logsumexp(lw)
        mI = mF = 0.0
        for x, I in zip(lw, Is):
            w = math.exp(x - lse)
            mI += w * I
            mF += w * math.sqrt(I)
        sdF = math.sqrt(max(mI - mF * mF, 0.0))
        sd_pr = math.sqrt(1.0 - math.pi / 4.0) * math.sqrt(sig)
        return mF, max(sdF, 1e-9), sdF / sd_pr

    I0, B_iso, dB = 110.0, 34.0, 18.0
    N_half, bg = 8, 65.0

    FA, sA, FB, sB, FB_null, dom = [], [], [], [], [], []
    idx_map = {}
    for idx, (h, k, l, sx, sy, sz, s2, d) in enumerate(hkls):
        idx_map[(h, k, l)] = idx
        uz2 = (sz * sz) / max(4.0 * s2, 1e-12)
        aniso = (uz2 - 1.0 / 3.0) * s2
        sig_true = I0 * math.exp(-2.0 * B_iso * s2 - 2.0 * dB * aniso)
        sig_A = sig_true * math.exp(-2.0 * 0.25 * s2 - 2.0 * 0.3 * aniso)
        sig_B = sig_true * math.exp(+2.0 * 0.25 * s2 + 2.0 * 0.3 * aniso)
        I_true = -sig_true * math.log(max(1.0 - rng.random(), 1e-12))
        I_null = -sig_true * math.log(max(1.0 - rng.random(), 1e-12))
        fA, sdA, dA = post_moments(poisson_sample(N_half * (I_true + bg), rng), N_half, bg, sig_A)
        fB, sdB, dB_ = post_moments(poisson_sample(N_half * (I_true + bg), rng), N_half, bg, sig_B)
        fBn, _, _ = post_moments(poisson_sample(N_half * (I_null + bg), rng), N_half, bg, sig_B)
        FA.append(fA); sA.append(sdA); FB.append(fB); sB.append(sdB); FB_null.append(fBn)
        dom.append(0.5 * (dA + dB_))

    IA = [f * f for f in FA]
    IB = [f * f for f in FB]
    IB_null = [f * f for f in FB_null]
    zA = [0.0] * n_hkl
    zB = [0.0] * n_hkl
    zB_null = [0.0] * n_hkl

    offsets = [
        (dh, dk, dl)
        for dh in range(-3, 4)
        for dk in range(-3, 4)
        for dl in range(-3, 4)
        if not (dh == 0 and dk == 0 and dl == 0)
    ]
    for i, (h, k, l, sx, sy, sz, s2, d) in enumerate(hkls):
        cands = []
        for dh, dk, dl in offsets:
            nh, nk, nl = h + dh, k + dk, l + dl
            key = (abs(nh), abs(nk), abs(nl))
            if key == (h, k, l):
                continue
            j = idx_map.get(key)
            if j is not None:
                dx, dy, dz = dh / a, dk / b, dl / c
                cands.append((dx * dx + dy * dy + dz * dz, dx, dy, dz, j))
        cands.sort(key=lambda t: t[0])
        nbrs = cands[:32]
        m_n = len(nbrs)
        if m_n < 4:
            continue
        sc = max(max(abs(t[1]), abs(t[2]), abs(t[3])) for t in nbrs) or 1.0
        X = [[1.0, t[1] / sc, t[2] / sc, t[3] / sc] for t in nbrs]
        XtX = [[sum(X[q][u] * X[q][v] for q in range(m_n)) for v in range(4)] for u in range(4)]
        for u in range(4):
            XtX[u][u] += 1e-12
        for vals, out in ((IA, zA), (IB, zB), (IB_null, zB_null)):
            Xty = [sum(X[q][u] * vals[nbrs[q][4]] for q in range(m_n)) for u in range(4)]
            coef = solve4(XtX, Xty)
            res = [vals[nbrs[q][4]] - sum(X[q][u] * coef[u] for u in range(4)) for q in range(m_n)]
            sd = math.sqrt(sum(r * r for r in res) / max(m_n - 4, 1))
            out[i] = (vals[i] - coef[0]) / max(sd, 1e-12)

    n_shells = 10
    chunk = n_hkl // n_shells
    shell_stats = []
    print(f"\nFigure 2 Monte Carlo simulation ({n_hkl:,} reflections, exact 1D Poisson-Wilson posteriors):")
    for sh in range(n_shells):
        sl = range(sh * chunk, (sh + 1) * chunk if sh < n_shells - 1 else n_hkl)
        d_mid = hkls[sl.start + len(sl) // 2][7]
        cc_o = pearson([IA[i] for i in sl], [IB[i] for i in sl])
        cc_f = pearson([zA[i] for i in sl], [zB[i] for i in sl])
        cc_fn = pearson([zA[i] for i in sl], [zB_null[i] for i in sl])
        zs = [(FA[i] - FB[i]) / math.hypot(sA[i], sB[i]) for i in sl]
        mz = sum(zs) / len(zs)
        sdz = math.sqrt(sum((z - mz) ** 2 for z in zs) / len(zs))
        ds = sorted(dom[i] for i in sl)
        med_dom = ds[len(ds) // 2]
        shell_stats.append((sh, d_mid, cc_o, cc_f, cc_fn, sdz, med_dom))
        print(
            f"  shell {sh:2d} (d={d_mid:.2f} A): ord_CC={cc_o:+.3f}  flat_CC={cc_f:+.3f}"
            f"  flat_null={cc_fn:+.3f}  sd(z)={sdz:.3f}  med_dom={med_dom:.2f}"
        )

    W, H = 760, 258
    pw, ph = 316, 152
    x0s = [46, 46 + pw + 66]
    y0 = 40

    def sx_of(k: int, x0: float) -> float:
        return x0 + (k / (n_shells - 1)) * pw

    def sy_of(val: float, ymax: float = 1.0) -> float:
        v = max(0.0, min(ymax, val))
        return y0 + ph - (v / ymax) * ph

    for suffix, c in THEMES.items():
        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, sans-serif">',
            f'<rect width="{W}" height="{H}" fill="{c["BG"]}"/>',
        ]

        # Panel a
        x0 = x0s[0]
        parts.append(f'<text x="{x0}" y="17" font-size="11.5" font-weight="700" fill="{c["INK"]}">a  <tspan font-weight="600">Ordinary vs flat CC₁/₂</tspan></text>')
        parts.append(f'<text x="{x0}" y="31" font-size="9.5" fill="{c["MUTED"]}">Simulated halves ({n_hkl:,} acentric reflections, anisotropic Σ)</text>')
        for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
            py = y0 + ph - tick * ph
            parts.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x0 + pw}" y2="{py:.1f}" stroke="{c["GRID"]}" stroke-width="0.9"/>')
            parts.append(f'<text x="{x0 - 6}" y="{py + 3:.1f}" text-anchor="end" font-size="9" fill="{c["MUTED"]}">{tick:.2f}</text>')
        parts.append(f'<line x1="{x0}" y1="{y0 + ph}" x2="{x0 + pw}" y2="{y0 + ph}" stroke="{c["INK"]}" stroke-width="1"/>')
        parts.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + ph}" stroke="{c["INK"]}" stroke-width="1"/>')

        for k in (0, 3, 6, 9):
            px = sx_of(k, x0)
            parts.append(f'<text x="{px:.1f}" y="{y0 + ph + 15}" text-anchor="middle" font-size="9" fill="{c["MUTED"]}">{shell_stats[k][1]:.1f} Å</text>')
        parts.append(f'<text x="{x0 + pw / 2:.1f}" y="{y0 + ph + 30}" text-anchor="middle" font-size="9.5" fill="{c["MUTED"]}">Equal-count resolution shell (low → high)</text>')

        p_ord = "M" + "L".join(f"{sx_of(s[0], x0):.1f},{sy_of(s[2]):.1f}" for s in shell_stats)
        p_flt = "M" + "L".join(f"{sx_of(s[0], x0):.1f},{sy_of(s[3]):.1f}" for s in shell_stats)
        p_nul = "M" + "L".join(f"{sx_of(s[0], x0):.1f},{sy_of(s[4]):.1f}" for s in shell_stats)
        parts.append(f'<path d="{p_nul}" fill="none" stroke="{c["LIGHT"]}" stroke-width="1.5" stroke-dasharray="2 3"/>')
        parts.append(f'<path d="{p_ord}" fill="none" stroke="{c["ACCENT"]}" stroke-width="2" stroke-dasharray="5 3"/>')
        parts.append(f'<path d="{p_flt}" fill="none" stroke="{c["INK"]}" stroke-width="2.1"/>')
        for s in shell_stats:
            parts.append(f'<circle cx="{sx_of(s[0], x0):.1f}" cy="{sy_of(s[2]):.1f}" r="2.5" fill="{c["ACCENT"]}"/>')
            parts.append(f'<circle cx="{sx_of(s[0], x0):.1f}" cy="{sy_of(s[3]):.1f}" r="2.5" fill="{c["INK"]}"/>')
        parts.append(f'<line x1="{x0 + 10}" y1="{y0 + ph - 38}" x2="{x0 + 30}" y2="{y0 + ph - 38}" stroke="{c["ACCENT"]}" stroke-width="2" stroke-dasharray="5 3"/>')
        parts.append(f'<text x="{x0 + 35}" y="{y0 + ph - 35}" font-size="8.6" fill="{c["ACCENT"]}" font-weight="600">ordinary CC₁/₂</text>')
        parts.append(f'<line x1="{x0 + 10}" y1="{y0 + ph - 25}" x2="{x0 + 30}" y2="{y0 + ph - 25}" stroke="{c["INK"]}" stroke-width="2.1"/>')
        parts.append(f'<text x="{x0 + 35}" y="{y0 + ph - 22}" font-size="8.6" fill="{c["INK"]}" font-weight="600">flat CC₁/₂ (32-neighbour plane)</text>')
        parts.append(f'<line x1="{x0 + 10}" y1="{y0 + ph - 12}" x2="{x0 + 30}" y2="{y0 + ph - 12}" stroke="{c["LIGHT"]}" stroke-width="1.5" stroke-dasharray="2 3"/>')
        parts.append(f'<text x="{x0 + 35}" y="{y0 + ph - 9}" font-size="8.4" fill="{c["MUTED"]}">flat CC₁/₂ null (shared prior only)</text>')

        # Panel b
        x0 = x0s[1]
        parts.append(f'<text x="{x0}" y="17" font-size="11.5" font-weight="700" fill="{c["INK"]}">b  <tspan font-weight="600">Half-set sd(z) and prior dominance</tspan></text>')
        parts.append(f'<text x="{x0}" y="31" font-size="9.5" fill="{c["MUTED"]}">Same halves; exact posterior σ(F)</text>')
        ymax_b = 1.2
        for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
            py = y0 + ph - (tick / ymax_b) * ph
            parts.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x0 + pw}" y2="{py:.1f}" stroke="{c["GRID"]}" stroke-width="0.9"/>')
            parts.append(f'<text x="{x0 - 6}" y="{py + 3:.1f}" text-anchor="end" font-size="9" fill="{c["MUTED"]}">{tick:.2f}</text>')
        py1 = y0 + ph - (1.0 / ymax_b) * ph
        parts.append(f'<line x1="{x0}" y1="{py1:.1f}" x2="{x0 + pw}" y2="{py1:.1f}" stroke="{c["LIGHT"]}" stroke-width="1.2" stroke-dasharray="3 3"/>')
        parts.append(f'<line x1="{x0}" y1="{y0 + ph}" x2="{x0 + pw}" y2="{y0 + ph}" stroke="{c["INK"]}" stroke-width="1"/>')
        parts.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + ph}" stroke="{c["INK"]}" stroke-width="1"/>')

        for k in (0, 3, 6, 9):
            px = sx_of(k, x0)
            parts.append(f'<text x="{px:.1f}" y="{y0 + ph + 15}" text-anchor="middle" font-size="9" fill="{c["MUTED"]}">{shell_stats[k][1]:.1f} Å</text>')
        parts.append(f'<text x="{x0 + pw / 2:.1f}" y="{y0 + ph + 30}" text-anchor="middle" font-size="9.5" fill="{c["MUTED"]}">Equal-count resolution shell (low → high)</text>')

        p_z = "M" + "L".join(f"{sx_of(s[0], x0):.1f},{sy_of(s[5], ymax_b):.1f}" for s in shell_stats)
        p_d = "M" + "L".join(f"{sx_of(s[0], x0):.1f},{sy_of(s[6], ymax_b):.1f}" for s in shell_stats)
        parts.append(f'<path d="{p_d}" fill="none" stroke="{c["ACCENT"]}" stroke-width="1.8" stroke-dasharray="5 3"/>')
        parts.append(f'<path d="{p_z}" fill="none" stroke="{c["INK"]}" stroke-width="2.1"/>')
        for s in shell_stats:
            parts.append(f'<circle cx="{sx_of(s[0], x0):.1f}" cy="{sy_of(s[5], ymax_b):.1f}" r="2.5" fill="{c["INK"]}"/>')
            parts.append(f'<circle cx="{sx_of(s[0], x0):.1f}" cy="{sy_of(s[6], ymax_b):.1f}" r="2.5" fill="{c["ACCENT"]}"/>')

        parts.append(f'<line x1="{x0 + 10}" y1="{y0 + ph - 26}" x2="{x0 + 30}" y2="{y0 + ph - 26}" stroke="{c["INK"]}" stroke-width="2.1"/>')
        parts.append(f'<text x="{x0 + 35}" y="{y0 + ph - 23}" font-size="8.7" fill="{c["INK"]}" font-weight="600">half-set sd(z)</text>')
        parts.append(f'<line x1="{x0 + 10}" y1="{y0 + ph - 12}" x2="{x0 + 30}" y2="{y0 + ph - 12}" stroke="{c["ACCENT"]}" stroke-width="1.8" stroke-dasharray="5 3"/>')
        parts.append(f'<text x="{x0 + 35}" y="{y0 + ph - 9}" font-size="8.7" fill="{c["ACCENT"]}" font-weight="600">median σ(F)/σ_prior</text>')

        parts.append("</svg>")
        (OUT / f"prior_consequences{suffix}.svg").write_text("\n".join(parts) + "\n", encoding="utf-8")


if __name__ == "__main__":
    make_prior_regimes_svgs()
    make_prior_consequences_svgs()
    print("\nWrote light & dark SVGs to", OUT)
