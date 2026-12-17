"""Pick APT-2D thresholds: tokens per sample for pairs (tau8, tau4), base patch 2 (sizes 2, 4, 8 px).

    python scripts/apt_stats.py                       # 20% fold I train, 300 batches
    python scripts/apt_stats.py --synthetic           # code check only
    python scripts/apt_stats.py --rlt-tau 0.2         # 3D: APT in space + RLT in time
    python scripts/apt_stats.py --spectral perband --tgroups 6 --tagg mean --budget 2160 --fold-run II
                                                      # new entropy options; fit taus to a token budget

Prints entropy percentiles per region size, then for each (tau8, tau4) pair: tokens per sample and
the share of the image covered by 8, 4 and 2 px tokens. Reference budgets with 60 dates:
patch 4 = 2,160 tokens, patch 3 = 3,840, patch 6 = 960 (fewer real dates -> fewer tokens).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

from core.config import resolve_run
from core.models.apt import quadtree, region_score
from core.models.rlt import find_runs
from core.training.train import build_loaders

QS = [0.1, 0.25, 0.5, 0.75, 0.9]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fraction", type=float, default=0.2)
    ap.add_argument("--max-batches", type=int, default=300)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--rlt-tau", type=float, default=0.0, help="also merge repeated dates (3D)")
    ap.add_argument("--fold-run", default="I", help="taus come from the TRAIN split of this run only")
    ap.add_argument("--spectral", default="pooled", choices=["pooled", "perband"])
    ap.add_argument("--tgroups", type=int, default=0, help="temporal groups, 0 = all dates (old)")
    ap.add_argument("--tmode", default="season", choices=["season", "count"])
    ap.add_argument("--tagg", default="mean", choices=["mean", "max"])
    ap.add_argument("--budget", type=float, default=0, help="fit (tau8, tau4) to this many tokens per sample")
    a = ap.parse_args()
    cfg, _ = resolve_run(None, extra_overrides={
        "data.subset_fraction": a.fraction, "data.num_workers": 4, "train.loss": "ce", "train.augment": False,
        "data.fold_run": a.fold_run})
    score = lambda img, mask, doy, s: region_score(img, mask, doy, s, a.spectral, a.tgroups, a.tmode, a.tagg)
    train_dl, _, _ = build_loaders(cfg, synthetic=a.synthetic)

    batches, e8, e4 = [], [], []
    for i, batch in enumerate(train_dl):
        if i >= a.max_batches:
            break
        img, mask = batch["img"], batch["mask"]
        runs = None
        if a.rlt_tau > 0:                                   # run starts per token size: 2, 4, 8 px
            runs = [find_runs(img, batch["doy"], mask, 2 * 2 ** l, a.rlt_tau)[0] for l in range(3)]
        s8, s4 = score(img, mask, batch["doy"], 8), score(img, mask, batch["doy"], 4)
        batches.append((img, mask, runs, s8, s4))
        e8.append(s8.flatten())
        e4.append(s4.flatten())
    e8, e4 = torch.cat(e8), torch.cat(e4)
    q8 = [torch.quantile(e8, q).item() for q in QS]
    q4 = [torch.quantile(e4, q).item() for q in QS]
    print(f"\n{len(batches) * cfg['train']['batch_size']} samples, {a.fraction:g} of fold {a.fold_run} train, "
          f"entropy {a.spectral}, tgroups {a.tgroups} ({a.tmode}, {a.tagg})"
          + (f", RLT in time with tau {a.rlt_tau:g} (3D)" if a.rlt_tau > 0 else ""))
    print("entropy (bits) of 8 px regions: " + "  ".join(f"p{int(q*100)} {v:.2f}" for q, v in zip(QS, q8)))
    print("entropy (bits) of 4 px regions: " + "  ".join(f"p{int(q*100)} {v:.2f}" for q, v in zip(QS, q4)))
    def count(t8, t4):
        tok, area, n = 0.0, torch.zeros(3), 0
        for img, mask, runs, s8, s4 in batches:
            sel = quadtree(img, mask, 2, [t4, t8], lambda s: s8 if s == 8 else s4)   # finest first: 2, 4, 8 px
            base_cells = sel[0][0].numel()                          # 2 px cells in the image (144)
            if runs is None:
                per_date = sum(s.flatten(1).sum(1).float() for s in sel)
                tok += (per_date * mask.sum(1)).sum().item()
            else:                                           # kept = selected size and first date of a run
                tok += sum((s.flatten(1)[:, None, :] & r.flatten(2)).sum().item() for s, r in zip(sel, runs))
            for l, s in enumerate(sel):                              # a level-l token covers 4**l cells
                area[l] += (s.flatten(1).sum(1).float() * 4 ** l / base_cells).sum()
            n += img.shape[0]
        return tok / n, 100 * area / n

    print(f"\n{'tau8':>6} {'tau4':>6} {'tokens/sample':>14} {'8px area':>9} {'4px area':>9} {'2px area':>9}")
    for t8 in q8:
        for t4 in q4:
            tok, area = count(t8, t4)
            print(f"{t8:6.2f} {t4:6.2f} {tok:14.0f} {area[2]:8.0f}% {area[1]:8.0f}% {area[0]:8.0f}%")
    if a.budget > 0:                     # one knob q: tau8 = q-quantile of 8 px scores, tau4 = q-quantile of 4 px
        lo, hi = 0.0, 1.0
        for _ in range(25):
            q = (lo + hi) / 2
            tok, _ = count(torch.quantile(e8, q).item(), torch.quantile(e4, q).item())
            lo, hi = (lo, q) if tok < a.budget else (q, hi)
        q = (lo + hi) / 2
        t8, t4 = torch.quantile(e8, q).item(), torch.quantile(e4, q).item()
        tok, area = count(t8, t4)
        print(f"\nBudget fit (q = {q:.3f}): {tok:.0f} tokens/sample, area 8/4/2 px = "
              f"{area[2]:.0f}/{area[1]:.0f}/{area[0]:.0f} %")
        print(f"  model.apt_tau: [{t4:.3f}, {t8:.3f}]      # [tau4, tau8], fold run {a.fold_run}")
    print("\nArea = share of the image covered by tokens of that size. "
          "Pick a pair near 2,160 tokens (= patch 4 budget).")


if __name__ == "__main__":
    main()
