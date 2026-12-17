"""Adaptive Patch Transformer in space (APT-2D) for satellite image time series.

Choudhury et al., "Accelerating Vision Transformers with Adaptive Patch Sizes" (APT), arXiv 2510.18091.
APT splits an image coarse to fine (quadtree): a region whose pixel entropy is below the threshold
of its scale becomes one big token, otherwise it is split into 4 smaller regions.

Our version for time series:
    sizes    p0, 2 p0, 4 p0, ... (model.patch_size = p0, one threshold per larger size)
    one partition per sample, shared by all dates: entropy is averaged over the real dates
             (field borders do not move during a season; time is handled separately, e.g. RLT)
    entropy  Shannon entropy of the normalised band values in the region (all bands and pixels,
             clipped to [-3, 3], 32 bins), as in APT's H(P) = -sum p_i log2 p_i
    embed    E(big) = E(avgpool(big) to p0 x p0) + ZeroLinear(conv-merged p0 embeddings)   (APT eq.)
    position base-grid encoding averaged over the cells a big token covers
    output   each token is copied to every p0 x p0 cell it covers, then the usual pixel head
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

BINS, LO, HI = 32, -3.0, 3.0


@torch.no_grad()
def region_entropy(img: torch.Tensor, mask: torch.Tensor, size: int) -> torch.Tensor:
    """img (B, T, C, H, W) normalised, mask (B, T). Returns (B, H/size, W/size): entropy in bits
    of each size x size region, averaged over the real dates."""
    b, t, c, h, w = img.shape
    gh, gw = h // size, w // size
    q = ((img.float().clamp(LO, HI - 1e-6) - LO) / (HI - LO) * BINS).long()          # (B, T, C, H, W)
    q = q.reshape(b, t, c, gh, size, gw, size).permute(0, 1, 3, 5, 2, 4, 6).reshape(b, t, gh * gw, -1)
    counts = torch.zeros(b, t, gh * gw, BINS, device=img.device).scatter_add_(3, q, torch.ones_like(q, dtype=torch.float))
    p = counts / counts.sum(-1, keepdim=True)
    ent = -(p * torch.log2(p.clamp(min=1e-12))).sum(-1)                               # (B, T, R)
    m = mask.float()[:, :, None]
    ent = (ent * m).sum(1) / m.sum(1).clamp(min=1)
    return ent.view(b, gh, gw)


# ----------------------------------------------------------------------------------------------
# Spectral and temporal variants (per-band entropy, temporal groups). Defaults reproduce
# region_entropy exactly: spectral="pooled", tgroups=0.
#
#   z_{t,b}(x, y)     normalised value of band b at date t, pixel (x, y)
#   k = floor((clip(z, -3, 3) + 3) / 6 * L), L = 32 bins
#   p_{t,b,k}(P)      share of the s*s pixels of region P (one date, one band) in bin k
#   H_{t,b}(P)        = - sum_k p log2 p                         per band   (0 .. log2 min(s^2, L))
#   H_t(P)            = (1/B) sum_b H_{t,b}(P)                   mean per-band entropy
#   D_g               = real dates of temporal group g, n_g = |D_g|
#   H_g(P)            = (1/n_g) sum_{t in D_g} H_t(P)            one map per group (n_g > 0 only)
#   H(P)              = mean_g H_g(P)  or  max_g H_g(P)          over the non-empty groups
# Pooled (repo default): one histogram of all B*s*s values per date instead of B histograms.
# Entropy is recomputed from the pixels at every region size; nothing is averaged across sizes.
# ----------------------------------------------------------------------------------------------

DOY_SPAN = 456   # days since 2018-09-01 covered by PASTIS (0 .. 455)


def temporal_groups(doy: torch.Tensor, mask: torch.Tensor, G: int, mode: str = "season") -> torch.Tensor:
    """Group index per date, (B, T) long, -1 for padded dates.
    season: G equal calendar windows of DOY_SPAN days (same seasons for every sample; G = 6 gives
            ~76-day windows starting 1 Sep, 16 Nov, 31 Jan, 17 Apr, 2 Jul, 16 Sep).
    count : the real dates of each sample in time order, split into G near-equal chunks."""
    if G <= 1:
        return torch.where(mask, torch.zeros_like(doy), torch.full_like(doy, -1))
    if mode == "season":
        g = (doy.float() * G / DOY_SPAN).floor().long().clamp(0, G - 1)
    elif mode == "count":
        rank = torch.cumsum(mask.long(), 1) - 1                                  # 0 .. n_real - 1
        n = mask.sum(1, keepdim=True).clamp(min=1)
        g = (rank * G // n).clamp(0, G - 1)
    else:
        raise ValueError(f"Unknown temporal group mode '{mode}'")
    return torch.where(mask, g, torch.full_like(g, -1))


@torch.no_grad()
def band_entropy(img: torch.Tensor, size: int, spectral: str = "perband") -> torch.Tensor:
    """img (B, T, C, H, W) normalised -> per date entropy of every size x size region.
    perband: (B, T, C, R) one histogram per band;  pooled: (B, T, 1, R) one histogram of all bands."""
    b, t, c, h, w = img.shape
    gh, gw = h // size, w // size
    q = ((img.float().clamp(LO, HI - 1e-6) - LO) / (HI - LO) * BINS).long()       # (B, T, C, H, W)
    q = q.reshape(b, t, c, gh, size, gw, size).permute(0, 1, 2, 3, 5, 4, 6).reshape(b, t, c, gh * gw, size * size)
    if spectral == "pooled":
        q = q.permute(0, 1, 3, 2, 4).reshape(b, t, 1, gh * gw, c * size * size)
    elif spectral != "perband":
        raise ValueError(f"Unknown apt_spectral '{spectral}'")
    counts = torch.zeros(*q.shape[:4], BINS, device=img.device).scatter_add_(4, q, torch.ones_like(q, dtype=torch.float))
    p = counts / counts.sum(-1, keepdim=True)
    return -(p * torch.log2(p.clamp(min=1e-12))).sum(-1)                          # (B, T, C or 1, R)


@torch.no_grad()
def group_entropy(img, mask, doy, size, spectral="perband", G=6, mode="season"):
    """Returns Hg (B, G', gh, gw) = mean entropy of each temporal group (bands averaged),
    Hgb (B, G', C', gh, gw) the same per band, and n_g (B, G') real dates per group.
    G' = max(G, 1). Groups with n_g = 0 are 0 in Hg and must be skipped (see aggregate)."""
    b, t, c, h, w = img.shape
    gh, gw = h // size, w // size
    e = band_entropy(img, size, spectral)                                         # (B, T, C', R)
    gidx = temporal_groups(doy, mask, G, mode)                                    # (B, T)
    Gp = max(G, 1)
    onehot = (gidx[..., None] == torch.arange(Gp, device=img.device)).float()     # (B, T, G')
    n_g = onehot.sum(1)                                                           # (B, G')
    Hgb = torch.einsum("btg,btcr->bgcr", onehot, e) / n_g.clamp(min=1)[:, :, None, None]
    Hgb = Hgb.view(b, Gp, -1, gh, gw)
    return Hgb.mean(2), Hgb, n_g


def aggregate(Hg: torch.Tensor, n_g: torch.Tensor, how: str = "mean") -> torch.Tensor:
    """Hg (B, G, gh, gw), n_g (B, G) -> (B, gh, gw), over non-empty groups only."""
    ok = (n_g > 0)[:, :, None, None]
    if how == "mean":
        return (Hg * ok).sum(1) / ok.sum(1).clamp(min=1)
    if how == "max":
        return Hg.masked_fill(~ok, float("-inf")).amax(1).clamp(min=0)
    raise ValueError(f"Unknown apt_tagg '{how}'")


@torch.no_grad()
def region_score(img, mask, doy, size, spectral="pooled", G=0, mode="season", how="mean"):
    """Entropy score used by the quadtree. spectral="pooled", G=0 equals region_entropy."""
    Hg, _, n_g = group_entropy(img, mask, doy, size, spectral, G, mode)
    return aggregate(Hg, n_g, how)


@torch.no_grad()
def quadtree(img: torch.Tensor, mask: torch.Tensor, p0: int, taus: list[float], score=None) -> list[torch.Tensor]:
    """Coarse-to-fine split. taus[i] is the threshold for size p0 * 2**(i+1).
    Returns one bool map per level, finest first: sel[l] (B, H/(p0 2^l), W/(p0 2^l)), True = token
    of that size there. Every pixel is covered by exactly one token.
    score(size) -> (B, H/size, W/size) entropy map; default region_entropy (pooled, all dates).
    The finest size p0 is never scored: whatever is still open there becomes p0 tokens."""
    L = len(taus)
    sel = [None] * (L + 1)
    open_ = None                                          # regions not yet assigned at this level
    for lvl in range(L, 0, -1):
        s = p0 * 2 ** lvl
        ent = region_entropy(img, mask, s) if score is None else score(s)
        low = ent < taus[lvl - 1]
        if open_ is None:
            open_ = torch.ones_like(low)
        sel[lvl] = open_ & low
        open_ = (open_ & ~low).repeat_interleave(2, 1).repeat_interleave(2, 2)
    sel[0] = open_ if open_ is not None else torch.ones(img.shape[0], img.shape[-2] // p0, img.shape[-1] // p0,
                                                         dtype=torch.bool, device=img.device)
    return sel


def expand(x: torch.Tensor, f: int) -> torch.Tensor:
    """(B, gh, gw, ...) -> (B, gh f, gw f, ...): copy each cell to f x f cells."""
    return x.repeat_interleave(f, 1).repeat_interleave(f, 2)


class APTEmbed(nn.Module):
    """Token features for every level on a dense grid; the model then keeps the selected ones."""

    def __init__(self, in_ch: int, dim: int, p0: int, levels: int):
        super().__init__()
        self.p0, self.levels = p0, levels
        self.proj = nn.Conv2d(in_ch, dim, p0, p0)                                   # base embedding E
        self.merge = nn.ModuleList(nn.Conv2d(dim, dim, 2, 2) for _ in range(levels))  # 2x2 -> 1, per level
        self.zero = nn.ModuleList(nn.Linear(dim, dim) for _ in range(levels))
        for z in self.zero:                                                         # ZeroMLP (APT, ControlNet)
            nn.init.zeros_(z.weight)
            nn.init.zeros_(z.bias)

    def forward(self, img: torch.Tensor) -> list[torch.Tensor]:
        """img (B, T, C, H, W) -> list per level of (B, T, gh_l, gw_l, D), finest first."""
        b, t, c, h, w = img.shape
        x = img.reshape(b * t, c, h, w)
        base = self.proj(x)                                                         # (BT, D, h0, w0)
        out = [base]
        merged = base
        for lvl in range(1, self.levels + 1):
            f = 2 ** lvl
            resized = self.proj(F.avg_pool2d(x, f))                                 # E(Resize_p0(P))
            merged = self.merge[lvl - 1](merged)                                    # conv stack, applied lvl times
            z = self.zero[lvl - 1](merged.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            out.append(resized + z)
        return [o.permute(0, 2, 3, 1).reshape(b, t, o.shape[-2], o.shape[-1], -1) for o in out]


def pool_pe(pe: torch.Tensor | None, gh: int, gw: int, levels: int) -> list[torch.Tensor | None]:
    """Base grid encoding (gh*gw, D) -> list per level of (gh_l, gw_l, D), averaged over covered cells."""
    if pe is None:
        return [None] * (levels + 1)
    g = pe.view(gh, gw, -1).permute(2, 0, 1)[None]
    return [F.avg_pool2d(g, 2 ** l)[0].permute(1, 2, 0) if l else g[0].permute(1, 2, 0) for l in range(levels + 1)]
