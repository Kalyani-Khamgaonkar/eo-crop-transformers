"""Explain one patch of one sample after training: how each temporal group saw it.

    python scripts/apt_group_viz.py --run-name <run folder>                 # val sample 0, busiest region
    python scripts/apt_group_viz.py --run-name <run> --sample 12 --region 1,2
    python scripts/apt_group_viz.py --run-name <run> --synthetic             # code check without PASTIS

Uses best.pt of the run and the validation split of its fold run (the test split is not used).
Region = one 8 x 8 px cell of the 3 x 3 grid of a 24 x 24 crop; "auto" picks the region whose
group entropies differ most.

Figure
    row 1  RGB of each temporal group (mean over its real dates), region boxed
    row 2  H_g at 4 px for each group (mean per-band entropy, same colour scale)
    row 3  a) H_g(P) of the 8 px region per group, with tau8 and the mean / max over groups
           b) per-band entropy H_{g,b}(P): which band and season make the region busy
           c) NDVI of the region over time (B8, B4 de-normalised), group windows shaded
    row 4  d) patch layout the model used, over the label
           e) prediction
           f) last-layer attention of the region's tokens: share of attention from each query
              group (row) to keys in each group (column), heads averaged, rows sum to 1
"""
import argparse
import os
import sys
from datetime import date, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch

from core.config import get_paths
from core.models.apt import DOY_SPAN, aggregate, group_entropy, temporal_groups
from core.models.builder import build_model

BAND_NAMES = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
START = date(2018, 9, 1)


def group_labels(G, mode):
    if mode != "season":
        return [f"G{g + 1}" for g in range(G)]
    out = []
    for g in range(G):
        a = START + timedelta(days=round(DOY_SPAN * g / G))
        b = START + timedelta(days=round(DOY_SPAN * (g + 1) / G) - 1)
        out.append(f"G{g + 1} {a:%d %b %y}-{b:%d %b %y}")
    return out


def last_layer_attention(model, run):
    """Run the model once, return logits and head-averaged attention probs (L, L) of the last block."""
    cap = {}
    attn = model.encoder.blocks[-1].attn

    def hook(mod, args):
        cap["x"], cap["key_mask"] = args[0], args[1] if len(args) > 1 else None

    h = attn.register_forward_pre_hook(hook)
    with torch.no_grad():
        logits = run()
    h.remove()
    x, km = cap["x"].detach(), cap["key_mask"]
    b, n, d = x.shape
    with torch.no_grad():
        qkv = attn.qkv(x)
    q, k, _ = qkv.reshape(b, n, 3, attn.heads, d // attn.heads).permute(2, 0, 3, 1, 4)
    s = q @ k.transpose(-1, -2) / (d // attn.heads) ** 0.5
    if km is not None:
        s = s.masked_fill(~km[:, None, None, :], float("-inf"))
    return logits, s.softmax(-1).mean(1)[0]                                   # (L, L)


def token_table(dbg, p0):
    """For every kept token: date index, pixel box (r0, c0, size)."""
    order, n_keep, n_tot, sizes = dbg["order"][0], int(dbg["n_keep"][0]), dbg["n_tot"], dbg["sizes"]
    offs = np.cumsum([0] + [gh * gw for gh, gw in sizes])
    rows = []
    for idx in order[:n_keep].tolist():
        t, j = divmod(idx, n_tot)
        lvl = int(np.searchsorted(offs, j, side="right") - 1)
        gh, gw = sizes[lvl]
        r, c = divmod(j - offs[lvl], gw)
        s = p0 * 2 ** lvl
        rows.append((t, r * s, c * s, s))
    return np.array(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--region", default="auto", help="row,col of the 8 px region (0..2), or auto")
    ap.add_argument("--groups", type=int, default=6, help="groups to show if the run used none")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    run_dir = get_paths().output_dir / "checkpoints" / a.run_name
    ck = run_dir / "best.pt" if (run_dir / "best.pt").exists() else run_dir / "last.pt"
    state = torch.load(ck, map_location="cpu", weights_only=False)
    cfg = state["config"]
    model = build_model(cfg).eval()
    model.load_state_dict(state["model"])
    m, d = cfg["model"], cfg["data"]
    assert m.get("apt_tau"), "this view is for APT runs"
    spectral = m.get("apt_spectral") or "pooled"
    G = int(m.get("apt_tgroups") or 0) or a.groups
    mode = m.get("apt_tgroup_mode") or "season"
    how = m.get("apt_tagg") or "mean"
    tau4, tau8 = [float(v) for v in m["apt_tau"]]
    p0 = m["patch_size"]

    # ---- one validation sample (same normalisation as training)
    if a.synthetic:
        from core.data.pastis import SyntheticSITS
        ds = SyntheticSITS(n=8, seed=1, max_dates=d["max_dates"], bands=d["bands"], img_size=d["img_size"],
                           num_classes=d["num_classes"], ignore_index=d["ignore_index"])
        mean = std = None
    else:
        from core.training.train import build_loaders
        _, val_dl, _ = build_loaders(cfg)
        ds = val_dl.dataset
        mean, std = ds.mean, ds.std
    s = ds[a.sample]
    img, doy, mask, label = s["img"][None], s["doy"][None], s["mask"][None], s["label"]

    # ---- entropy per group (recomputed from pixels at 8 and 4 px)
    Hg8, Hgb8, n_g = group_entropy(img, mask, doy, 8, spectral, G, mode)
    Hg4, _, _ = group_entropy(img, mask, doy, 4, spectral, G, mode)
    ok = (n_g[0] > 0).numpy()
    if a.region == "auto":
        hg = Hg8[0][torch.from_numpy(ok)]
        rr, cc = divmod(int((hg.amax(0) - hg.amin(0)).argmax()), Hg8.shape[-1])
    else:
        rr, cc = (int(v) for v in a.region.split(","))
    H_mean = aggregate(Hg8, n_g, "mean")[0, rr, cc].item()
    H_max = aggregate(Hg8, n_g, "max")[0, rr, cc].item()

    # ---- model: layout, prediction, attention
    model.apt_debug = {}
    logits, A = last_layer_attention(model, lambda: model(img, doy, mask))
    pred = logits[0].argmax(0).numpy()
    tok = token_table(model.apt_debug, p0)
    gidx = temporal_groups(doy, mask, G, mode)[0].numpy()
    tg = gidx[tok[:, 0]]
    R0, C0 = rr * 8, cc * 8
    inside = (tok[:, 1] < R0 + 8) & (tok[:, 1] + tok[:, 3] > R0) & (tok[:, 2] < C0 + 8) & (tok[:, 2] + tok[:, 3] > C0)
    Am = np.full((G, G), np.nan)
    An = A.numpy()
    for gq in range(G):
        qi = np.where(inside & (tg == gq))[0]
        if len(qi):
            Am[gq] = [An[qi][:, tg == gk].sum(1).mean() for gk in range(G)]

    # ---- pictures
    x = img[0].numpy()                                                    # (T, C, H, W) normalised
    raw = x * std[0] + mean[0] if mean is not None else None
    labels = group_labels(G, mode)
    fig = plt.figure(figsize=(19, 13.5))
    gs = fig.add_gridspec(4, 6, hspace=0.55, wspace=0.35)
    box = lambda ax, s=8, r=R0, c=C0: ax.add_patch(Rectangle((c - .5, r - .5), s, s, fill=False, ec="cyan", lw=2))
    vmax = float(Hg4[0][torch.from_numpy(ok)].max()) if ok.any() else 1
    for g in range(G):
        sel_t = np.where(gidx == g)[0]
        ax = fig.add_subplot(gs[0, g])
        if len(sel_t):
            src = raw if raw is not None else x
            rgb = src[sel_t][:, [2, 1, 0]].mean(0).transpose(1, 2, 0)
            lo, hi = np.percentile(rgb, 2), np.percentile(rgb, 98)
            ax.imshow(np.clip((rgb - lo) / (hi - lo + 1e-6), 0, 1)); box(ax)
        else:
            ax.text(.5, .5, "no dates", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(f"{labels[g]}\n{len(sel_t)} real dates", fontsize=8); ax.axis("off")
        ax = fig.add_subplot(gs[1, g])
        if len(sel_t):
            im = ax.imshow(Hg4[0, g].numpy(), cmap="magma", vmin=0, vmax=vmax,
                           extent=(-.5, d["img_size"] - .5, d["img_size"] - .5, -.5)); box(ax)
        ax.set_title(f"H_g at 4 px ({spectral})", fontsize=8); ax.axis("off")
    fig.colorbar(im, ax=fig.axes[-1], fraction=.046, pad=.03, label="bits")

    ax = fig.add_subplot(gs[2, 0:2])
    hv = Hg8[0, :, rr, cc].numpy()
    ax.bar(range(G), np.where(ok, hv, 0), color=["#2471a3" if o else "#cccccc" for o in ok])
    ax.axhline(tau8, color="k", ls="--", lw=1, label=f"tau8 = {tau8:.2f}")
    ax.axhline(H_mean, color="#1e8449", lw=1.5, label=f"mean over groups = {H_mean:.2f}")
    ax.axhline(H_max, color="#c0392b", lw=1.5, label=f"max over groups = {H_max:.2f}")
    ax.set_xticks(range(G)); ax.set_xticklabels([f"G{g + 1}" for g in range(G)])
    keep = (H_mean if how == "mean" else H_max) < tau8
    ax.set_title(f"8 px region ({rr},{cc}): H_g(P) per group\nrun uses {how}: "
                 f"{'kept as one 8 px token' if keep else 'split (checked again at 4 px)'}", fontsize=9)
    ax.set_ylabel("bits"); ax.legend(fontsize=7)

    ax = fig.add_subplot(gs[2, 2:4])
    hb = Hgb8[0, :, :, rr, cc].numpy().T                                  # (C', G)
    hb[:, ~ok] = np.nan
    im2 = ax.imshow(hb, cmap="viridis", aspect="auto")
    ax.set_xticks(range(G)); ax.set_xticklabels([f"G{g + 1}" for g in range(G)])
    ax.set_yticks(range(hb.shape[0])); ax.set_yticklabels(BAND_NAMES if hb.shape[0] == 10 else ["all bands"], fontsize=7)
    ax.set_title("H_{g,b}(P) in bits: per band and group (8 px region)", fontsize=9)
    fig.colorbar(im2, ax=ax, fraction=.046, pad=.03)

    ax = fig.add_subplot(gs[2, 4:6])
    real = np.where(mask[0].numpy())[0]
    if raw is not None:
        b8, b4 = raw[real, 6, R0:R0 + 8, C0:C0 + 8], raw[real, 2, R0:R0 + 8, C0:C0 + 8]
        v = (b8 - b4) / (b8 + b4 + 1e-6); ylab = "NDVI"
    else:
        v = x[real, 6, R0:R0 + 8, C0:C0 + 8]; ylab = "B8 (normalised)"
    dd = doy[0, real].numpy()
    ax.plot(dd, v.reshape(len(real), -1).mean(1), "k.-", lw=1)
    ax.fill_between(dd, v.reshape(len(real), -1).min(1), v.reshape(len(real), -1).max(1), color="k", alpha=.15,
                    label="min-max over the 64 px")
    for g in range(G):
        if mode == "season":
            ax.axvspan(DOY_SPAN * g / G, DOY_SPAN * (g + 1) / G, color=plt.cm.tab10(g), alpha=.08)
            ax.text(DOY_SPAN * (g + .5) / G, .97, f"G{g + 1}", ha="center", va="top", fontsize=7,
                    transform=ax.get_xaxis_transform())
    ax.set_xlabel("days since 1 Sep 2018"); ax.set_ylabel(ylab); ax.legend(fontsize=7)
    ax.set_title("region over time: spread inside the patch shows when it is busy", fontsize=9)

    ax = fig.add_subplot(gs[3, 0:2])
    lab = label.numpy().astype(float)
    lab[lab == d["ignore_index"]] = np.nan
    ax.imshow(lab, cmap="tab20", vmin=0, vmax=19, alpha=.5)
    sel = model.apt_debug["sel"]
    ntok = 0
    for lvl, sl in enumerate(sel):
        sz = p0 * 2 ** lvl
        for r, c in zip(*np.where(sl[0].numpy())):
            ax.add_patch(Rectangle((c * sz - .5, r * sz - .5), sz, sz, fill=False, lw=.8,
                                   ec={0: "#c0392b", 1: "#2471a3", 2: "#1e8449"}.get(lvl, "k")))
            ntok += 1
    box(ax)
    ax.set_title(f"layout used ({ntok} tokens/date x {len(real)} dates)\ngreen 8 px, blue 4 px, red 2 px, over label",
                 fontsize=9); ax.axis("off")
    ax = fig.add_subplot(gs[3, 2:4])
    ax.imshow(pred, cmap="tab20", vmin=0, vmax=19); box(ax)
    ax.set_title("prediction", fontsize=9); ax.axis("off")
    ax = fig.add_subplot(gs[3, 4:6])
    im3 = ax.imshow(Am, cmap="Blues", vmin=0)
    for i in range(G):
        for j in range(G):
            if not np.isnan(Am[i, j]):
                ax.text(j, i, f"{Am[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(G)); ax.set_xticklabels([f"G{g + 1}" for g in range(G)])
    ax.set_yticks(range(G)); ax.set_yticklabels([f"G{g + 1}" for g in range(G)])
    ax.set_xlabel("key group (attended to)"); ax.set_ylabel("query group (region's tokens)")
    ax.set_title("last-layer attention of the region's tokens", fontsize=9)
    fig.colorbar(im3, ax=ax, fraction=.046, pad=.03)

    fig.suptitle(f"{a.run_name} | sample {a.sample} | entropy {spectral}, {G} groups ({mode}), {how}, "
                 f"tau4 {tau4:.2f}, tau8 {tau8:.2f}", fontsize=11)
    out = a.out or str(get_paths().output_dir / "figures" / f"apt_groups_{a.run_name}_s{a.sample}_r{rr}{cc}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.savefig(out, dpi=130, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
