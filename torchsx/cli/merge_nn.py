"""Export raw posterior amplitudes and their own uncertainties for every state and half.

Model and likelihood settings come from the checkpoint.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from torchsx.cli import _pipeline as P
from torchsx.merge_stats import r_split


def _build_parser():
    p = argparse.ArgumentParser(prog="torchsx.merge", description="Export raw posterior full/half MTZs for every supplied state.")
    p.add_argument("ckpt", type=Path, help="checkpoint from torchsx.train")
    P.add_shared_args(p, out="output directory, created if needed, as -o of torchsx.train: it gets "
                             "merged.mtz, or with several states merged_STATE.mtz, each with its "
                             "_half1/_half2 companions, merged.metrics.json, and the time and GPU "
                             "memory by phase in merged.resources.json")
    return p


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    import torch

    P.configure_torch()
    from torchsx.nn.train_amortized import AmortizedTrainer

    probe = P.ResourceProbe(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    probe.begin("prepare")
    ckpt = P.load_checkpoint(args.ckpt)
    args.out.create()
    if args.seed is None:
        args.seed = P.checkpoint_seed(ckpt)
    bundle = P.load_prep(args, recipe_defaults=ckpt.get("data") or {})
    prep, params, scale, obj, S = P.build_stack(bundle, args, ckpt=ckpt)

    cfg = P.trainer_config(
        S, max_obs_per_batch=P.READOUT_MAX_OBS, posterior_k_coarse=S["k_coarse"],
        posterior_m_fine=S["m_fine"], posterior_n_sigma=S["n_sigma"], outdir=str(args.out.path),
    )
    tr = AmortizedTrainer(prep, scale, obj, params, config=cfg)
    tr.set_reciprocal_basis(S["basis"])
    # The network weights, the fitted feature standardisation and the Wilson
    # surface come from the checkpoint; everything per reflection is formed
    # from the supplied data, as in training.
    P.restore_checkpoint(tr, prep, ckpt, names=bundle.split_names)
    scale.eval()

    names = bundle.split_names or [""]
    if tr.n_conditions != max(len(names), 1) and tr.n_conditions > 1:
        names = [str(i) for i in range(tr.n_conditions)]
    try:
        probe.begin("readout")
        merge_products(tr, prep, args, names, P.merged_states(names, tr.n_conditions),
                       spacegroup=bundle.spacegroup, merge_friedel=bundle.merge_friedel)
        probe.end()
        args.out.merge_resources.write_text(json.dumps(probe.summary(), indent=2) + "\n")
    finally:
        tr.close()
    print(probe.report(), flush=True)


def _export_crystals(tr, k: int):
    """Crystals of condition ``k`` that the export merges: all of them, less an
    external held-out set (``--heldout-stream``), which is scored, never merged."""
    import torch

    in_cond = tr.member[:, k].nonzero(as_tuple=True)[0]
    ext = getattr(tr, "external_heldout", None)
    if ext is not None:
        in_cond = in_cond[~torch.isin(in_cond, ext.cpu())]
    return in_cond


def _split_halves(tr, k: int, seed: int):
    """Disjoint crystal subsets for the shared-network internal CC1/2 statistic."""
    import torch

    in_cond = _export_crystals(tr, k)
    g = torch.Generator().manual_seed(seed)
    perm = in_cond[torch.randperm(in_cond.numel(), generator=g)]
    return perm[: perm.numel() // 2], perm[perm.numel() // 2:]


def _agree(I1, I2) -> tuple[float, float]:
    import torch

    if len(I1) < 3:
        return float("nan"), float("nan")
    return float(torch.corrcoef(torch.stack([I1, I2]))[0, 1]), r_split(I1, I2)


def _split_half_stats(a: dict, b: dict, d, *, key: str = "I0", rank=None) -> dict | None:
    """CC1/2 and R_split of two half merges on ``key``."""
    import torch

    both = (a["seen"] & b["seen"]).cpu()
    I1 = a[key].detach().cpu().double(); I2 = b[key].detach().cpu().double()
    I1, I2 = I1[both], I2[both]
    ok = torch.isfinite(I1) & torch.isfinite(I2)
    if int(ok.sum()) < 3:
        return None
    I1, I2 = I1[ok], I2[ok]
    cc, rs = _agree(I1, I2)
    dd = torch.as_tensor(d)[both][ok]
    outer = dd <= float(dd.quantile(0.10))
    cc_o, _ = _agree(I1[outer], I2[outer])
    by_shell = []
    order = torch.argsort(dd, descending=True)
    for chunk in torch.tensor_split(order, 10):
        c, r = _agree(I1[chunk], I2[chunk])
        by_shell.append({"d_lo": float(dd[chunk].max()), "d_hi": float(dd[chunk].min()),
                         "cc_half": c, "r_split": r, "n": int(chunk.numel())})
    # quintiles ranked by the full merge, so neither half is favoured
    score = (0.5 * (I1 + I2) if rank is None
             else rank.detach().cpu().double()[both][ok])
    by_quintile = []
    for chunk in torch.tensor_split(torch.argsort(score), 5):
        c, r = _agree(I1[chunk], I2[chunk])
        by_quintile.append({"cc_half": c, "r_split": r, "n": int(chunk.numel())})
    return {"cc_half": cc, "r_split": rs, "cc_half_outer": cc_o,
            "d_outer": float(dd[outer].max()), "n": int(ok.sum()),
            "by_shell": by_shell, "by_quintile": by_quintile}


def merge_products(tr, prep, args, names, wanted, *, spacegroup: str,
                   merge_friedel: bool = True, verbose: bool = True) -> dict:
    """Write raw posterior amplitudes for each requested split and its halves,
    and their CC1/2 and R_split, into the output directory ``args.out``
    (:class:`~torchsx.cli._pipeline.OutputDir`), for torchsx.train and
    torchsx.merge alike."""
    hkl = prep.hkl_valid.detach().cpu().numpy().astype(int)
    d = prep.d_spacing.detach().cpu().numpy()
    cell = prep.median_cell.detach().cpu().tolist()
    summary = {}
    for k in wanted:
        cond = k if tr.n_conditions > 1 else None
        sets = [(0, _export_crystals(tr, k) if getattr(tr, "external_heldout", None) is not None else None)]
        h1, h2 = _split_halves(tr, k, args.seed + 1000000007)
        sets += [(1, h1), (2, h2)]
        merges = {half: tr.merge(crystals=crystals, condition=cond, estimator="posterior",
                                 tether_readout=half == 0 and args.tether_report)
                  for half, crystals in sets}
        post = merges[0]
        label = names[k] if k < len(names) else str(k)
        print(f"\nmerge [{label or 'all'}]: {post['n_crystals']:,} crystals", flush=True)
        P.report_merge(post, verbose=verbose)
        if not post["n_crystals"] or not int(post["seen"].sum()):
            print(f"  [{label or 'all'}] nothing written for this split", flush=True)
            continue
        state = None if len(wanted) == 1 else label
        work = P.work_mask(hkl, args, verbose=verbose)
        for half, po in merges.items():
            F = po["F"].detach().cpu(); F_sd = po["F_sd"].detach().cpu()
            keep = po["seen"].cpu().numpy() & np.isfinite(F.numpy())
            if keep.any():
                P.write_mtz(args.out.merged_mtz(state, half), hkl, F, F_sd,
                            cell=cell, spacegroup=spacegroup, work=work, keep=keep,
                            merge_friedel=merge_friedel, n_meas=po["n_meas"].cpu().numpy(),
                            verbose=verbose and half == 0)
        rec = {"split": label, "products": ["posterior"], "prior": post["prior"]}
        tether = post.get("tether")
        if tether and tether.get("n_obs"):
            rec["tether"] = tether
            print("  " + P.tether_summary(tether), flush=True)
        stats = _split_half_stats(merges[1], merges[2], d, rank=merges[0]["I0"])
        if stats is not None:
            rec["split_half_posterior"] = stats
            print(f"  half-datasets  posterior  CC1/2 {stats['cc_half']:.4f}  "
                  f"R_split {stats['r_split']:.4f} on {stats['n']:,} reflections", flush=True)
            print("  R_split by intensity quintile, weak to strong: "
                  + "  ".join(f"{100 * q['r_split']:.1f}%" for q in stats["by_quintile"])
                  + f"; outer shell {100 * stats['by_shell'][-1]['r_split']:.1f}% "
                  f"(CC1/2 {stats['by_shell'][-1]['cc_half']:.3f})", flush=True)
        summary[label] = rec
    store = getattr(tr, "_store", None)
    if verbose and store is not None:
        print(f"read from {store.path} in this run: {store.store.bytes_read / 2**30:.1f} GiB, "
              f"{store.store.wait_s:.0f} s waited", flush=True)
    args.out.create().merge_metrics.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    main()
