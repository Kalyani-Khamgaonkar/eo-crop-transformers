"""Build a model from design choices instead of one file per model.

    model = build_model(cfg)   # cfg = resolved config (protocol + overrides)

Design axes (config keys under `model`):
    tokenizer     patch2d | tubelet | cuboid          (SO1)
    attention     temporal_first | joint              (SO1, how time is processed)
    spatial_pe    learnable | sinusoidal | relative | none   (SO2)
    temporal_enc  doy_sin | doy_learned | index_learned | index_sin | none
    pe_mode       add | concat | conv | rel3d   (how position enters; rel3d = 3D relative bias, AgriFM)

Pipeline
    tokens -> + spatial PE + temporal encoding -> encoder -> pool over time -> pixel head

    joint           one encoder over all T' x N tokens (depth_temporal + depth_spatial blocks)
    temporal_first  temporal encoder per spatial location, masked mean over time,
                    then spatial encoder over N tokens (TSViT order; TSViT itself uses class
                    tokens instead of mean pooling)

Both structures use the same total number of blocks and the same head,
so parameter counts stay close (checked against the protocol budget).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.models.blocks import Encoder
from core.models.pos_encoding import RelativeBias2D, RelativeBias3D, SpatialPE, TemporalEncoding
from core.models.tokenizers import build_tokenizer


def masked_mean(x: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    m = mask.to(x.dtype).unsqueeze(-1)
    return (x * m).sum(dim) / m.sum(dim).clamp(min=1.0)


class PixelHead(nn.Module):
    """Shared by every configuration: token -> p x p pixel logits."""

    def __init__(self, dim: int, num_classes: int, patch: int, gh: int, gw: int):
        super().__init__()
        self.num_classes, self.patch, self.gh, self.gw = num_classes, patch, gh, gw
        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, num_classes * patch * patch)

    def forward(self, x: torch.Tensor, gh: int | None = None, gw: int | None = None) -> torch.Tensor:
        # (B, N, D) -> (B, K, gh*p, gw*p); gh, gw differ from the base grid only in flex mode
        b = x.shape[0]
        p, k = self.patch, self.num_classes
        gh, gw = gh or self.gh, gw or self.gw
        y = self.fc(self.norm(x)).view(b, gh, gw, k, p, p)
        return y.permute(0, 3, 1, 4, 2, 5).reshape(b, k, gh * p, gw * p)


class SITSTransformer(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        m, d = cfg["model"], cfg["data"]
        dim, heads = m["dim"], m["heads"]
        p, pt = m["patch_size"], m["tubelet_t"] if m["tokenizer"] != "patch2d" else 1
        self.gh = self.gw = d["img_size"] // p
        n_tokens_t = d["max_dates"] // pt
        self.attention = m["attention"]

        self.pe_mode = m.get("pe_mode", "add")                      # add | concat | conv | rel3d
        self.G = 3 if m["tokenizer"] == "groups" else 1
        if m["tokenizer"] == "groups":
            from core.models.pe_variants import SpectralGroupTokenizer
            assert pt == 1, "groups uses one date per token: set tubelet_t to 1"
            self.tokenizer = SpectralGroupTokenizer(d["bands"], dim, p)
        else:
            self.tokenizer = build_tokenizer(m["tokenizer"], d["bands"], dim, p, pt)
        self.spatial_pe = SpatialPE(m["spatial_pe"], self.gh, self.gw, dim)
        self.rel_bias = RelativeBias2D(self.gh, self.gw, heads) if m["spatial_pe"] == "relative" else None
        self.temporal_enc = TemporalEncoding(m["temporal_enc"], dim, n_tokens_t)
        self.group_enc = m.get("group_enc", "learned")              # learned | sin (groups only)
        use_eg = self.G > 1 and not (self.pe_mode == "concat" and self.group_enc == "sin")
        self.group_emb = nn.Parameter(torch.zeros(self.G, dim)) if use_eg else None
        if self.group_emb is not None:
            nn.init.trunc_normal_(self.group_emb, std=0.02)
        if self.pe_mode != "add":
            assert m["spatial_pe"] == "none", f"pe_mode {self.pe_mode}: set spatial_pe none"
            ok_t = ("doy_sin", "index_sin") if self.pe_mode == "concat" else ("doy_sin", "none")
            assert m["temporal_enc"] in ok_t, f"pe_mode {self.pe_mode}: temporal_enc must be one of {ok_t}"
        self.concat_time = "index" if m["temporal_enc"] == "index_sin" else "date"
        self.rel3d = None
        if self.pe_mode == "rel3d":
            assert self.G == 1, "rel3d is implemented for one token per patch (no spectral groups)"
            assert self.attention == "joint", "rel3d is implemented for joint attention"
            self.rel3d = RelativeBias3D(n_tokens_t, self.gh, self.gw, heads)
        if self.G > 1 and self.rel_bias is not None:
            raise ValueError("relative spatial PE is not supported with spectral groups")

        common = dict(heads=heads, mlp_ratio=m["mlp_ratio"], dropout=m["dropout"], drop_path=m["drop_path"])
        if self.attention == "joint":
            self.encoder = Encoder(dim, m["depth_temporal"] + m["depth_spatial"], **common)
        elif self.attention == "temporal_first":
            self.temporal = Encoder(dim, m["depth_temporal"], **common)
            self.spatial = Encoder(dim, m["depth_spatial"], **common)
        else:
            raise ValueError(f"Unknown attention '{self.attention}'")

        if self.pe_mode == "conv":
            assert self.attention == "joint", "conv PE is implemented for joint attention"
            from core.models.pe_variants import ConvMLP
            for blk in self.encoder.blocks:
                blk.mlp = ConvMLP(dim, m["mlp_ratio"], m["dropout"])
        self.head = PixelHead(dim, d["num_classes"], p, self.gh, self.gw)
        self.apply(_init_weights)

        # FlexiViT: one model, several patch sizes (flex_patch) and / or tubelet lengths (flex_t).
        # Training picks one size per step; eval uses the base size unless a size is passed.
        self.flex_patch = [int(v) for v in (m.get("flex_patch") or [])]
        self.flex_t = [int(v) for v in (m.get("flex_t") or [])]
        self.p0, self.t0 = p, pt
        if self.flex_patch or self.flex_t:
            assert self.attention == "joint" and self.pe_mode == "add" and self.G == 1, \
                "flex mode: joint attention, pe_mode add, no spectral groups"
            assert m["spatial_pe"] in ("sinusoidal", "learnable", "none"), "flex mode: no relative spatial PE"
            assert m["temporal_enc"] != "index_learned", "flex mode: index_learned depends on the token count"
            from core.models.flex import FlexTokenizer
            self.tokenizer = FlexTokenizer(d["bands"], dim, p, pt)

        # RLT (run-length tokens over time, Choudhury et al. 2024). Off when rlt_tau is 0 / absent.
        self.rlt_tau = float(m.get("rlt_tau") or 0.0)
        self.rlt_date = m.get("rlt_date") or "start"                  # start | mid: date of a run token
        self.rlt_len = None
        if self.rlt_tau > 0:
            assert self.attention == "joint" and self.pe_mode == "add" and self.G == 1, \
                "rlt: joint attention, pe_mode add, no spectral groups"
            assert m["tokenizer"] == "patch2d" and not (self.flex_patch or self.flex_t), "rlt: patch2d, no flex"
            assert m["spatial_pe"] in ("learnable", "sinusoidal", "none"), "rlt: no relative spatial PE"
            assert m["temporal_enc"] in ("doy_sin", "doy_learned", "none"), "rlt: date-based temporal encoding"
            if (m.get("rlt_len_enc") or "learned") == "learned":      # learned | none: run length k -> vector
                self.rlt_len = nn.Embedding(d["max_dates"] + 1, dim)
                nn.init.trunc_normal_(self.rlt_len.weight, std=0.02)

        # APT-2D (adaptive patch sizes by entropy, Choudhury et al.). Off when apt_tau is empty.
        # apt_tau = [tau for 2 p0, tau for 4 p0, ...]; p0 = patch_size.
        self.apt_tau = [float(v) for v in (m.get("apt_tau") or [])]
        if self.apt_tau:
            assert self.attention == "joint" and self.pe_mode == "add" and self.G == 1, \
                "apt: joint attention, pe_mode add, no spectral groups"
            assert m["tokenizer"] == "patch2d" and not (self.flex_patch or self.flex_t), "apt: patch2d, no flex"
            assert m["spatial_pe"] in ("learnable", "sinusoidal", "none"), "apt: no relative spatial PE"
            assert m["temporal_enc"] in ("doy_sin", "doy_learned", "none"), "apt: date-based temporal encoding"
            assert d["img_size"] % (p * 2 ** len(self.apt_tau)) == 0, "apt: largest patch must divide img_size"
            from core.models.apt import APTEmbed
            self.tokenizer = APTEmbed(d["bands"], dim, p, len(self.apt_tau))
            # entropy score: spectral pooled | perband; tgroups 0 = all dates; tagg mean | max over groups
            self.apt_spectral = m.get("apt_spectral") or "pooled"
            self.apt_tgroups = int(m.get("apt_tgroups") or 0)
            self.apt_tgroup_mode = m.get("apt_tgroup_mode") or "season"
            self.apt_tagg = m.get("apt_tagg") or "mean"
            self.apt_debug = None                                            # set to {} to keep token bookkeeping
            self.tokenizer.apply(_init_weights)
            for z in self.tokenizer.zero:                                    # keep ZeroMLP at zero after init
                nn.init.zeros_(z.weight)
                nn.init.zeros_(z.bias)

    def _pick(self, opts: list[int]) -> int:
        return opts[int(torch.randint(len(opts), (1,)))]

    def _flex_spatial_pe(self, gh: int, gw: int, ref: torch.Tensor):
        kind = self.spatial_pe.kind
        if kind == "none":
            return None
        if kind == "sinusoidal":
            from core.models.pos_encoding import sincos_2d
            return sincos_2d(gh, gw, ref.shape[-1]).to(ref)
        pe = self.spatial_pe.pe.view(1, self.gh, self.gw, -1).permute(0, 3, 1, 2)      # learnable: resize the grid
        pe = F.interpolate(pe, size=(gh, gw), mode="bicubic", align_corners=False)
        return pe.permute(0, 2, 3, 1).reshape(gh * gw, -1)

    def _forward_rlt(self, img: torch.Tensor, doy: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        from core.models.rlt import compact, find_runs, weighted_pool
        tok, _, _ = self.tokenizer(img, doy, mask)                       # (B, T, N, D)
        b, t, n, dim = tok.shape
        keep, runlen, doy_tok = find_runs(img, doy, mask, self.tokenizer.patch, self.rlt_tau, self.rlt_date)
        spe = self.spatial_pe()
        if spe is not None:
            tok = tok + spe[None, None]
        tok = tok + self.temporal_enc(doy_tok.reshape(b, t * n)).reshape(b, t, n, dim)
        if self.rlt_len is not None:
            tok = tok + self.rlt_len(runlen.clamp(max=self.rlt_len.num_embeddings - 1))
        x, key_mask, loc, w = compact(tok, keep, runlen)
        self.rlt_keep = (keep.sum() / mask.sum().clamp(min=1) / n).detach()   # share of real tokens kept
        x = self.encoder(x, key_mask, None)
        return self.head(weighted_pool(x, loc, w, n))

    def _forward_apt(self, img: torch.Tensor, doy: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        from core.models.apt import expand, pool_pe, quadtree, region_score
        L, p0 = len(self.apt_tau), self.tokenizer.p0
        score = None
        if self.apt_spectral != "pooled" or self.apt_tgroups > 1:
            score = lambda s: region_score(img, mask, doy, s, self.apt_spectral, self.apt_tgroups,
                                           self.apt_tgroup_mode, self.apt_tagg)
        sel = quadtree(img, mask, p0, self.apt_tau, score)               # per level (B, g_l, g_l)
        emb = self.tokenizer(img)                                        # per level (B, T, g_l, g_l, D)
        pes = pool_pe(self.spatial_pe(), self.gh, self.gw, L)
        b, t = mask.shape
        rlt = self.rlt_tau > 0                                           # 3D: APT in space + RLT in time
        if rlt:
            from core.models.rlt import find_runs
        else:
            temp = self.temporal_enc(doy)                                # (B, T, D)
        toks, keeps, weights, sizes = [], [], [], []
        for lvl in range(L + 1):
            e = emb[lvl]                                                 # (B, T, gh, gw, D)
            gh, gw, dim = e.shape[2:]
            if pes[lvl] is not None:
                e = e + pes[lvl][None, None]
            e = e.reshape(b, t, gh * gw, dim)
            spatial = sel[lvl].reshape(b, 1, -1).expand(b, t, -1)
            if rlt:                                                      # runs of this token size over time
                run_keep, runlen, doy_tok = find_runs(img, doy, mask, p0 * 2 ** lvl, self.rlt_tau, self.rlt_date)
                e = e + self.temporal_enc(doy_tok.reshape(b, -1)).reshape(b, t, gh * gw, dim)
                if self.rlt_len is not None:
                    e = e + self.rlt_len(runlen.clamp(max=self.rlt_len.num_embeddings - 1))
                keeps.append(spatial & run_keep)
                weights.append(runlen.to(e.dtype))
            else:
                e = e + temp[:, :, None, :]
                keeps.append(spatial & mask[:, :, None])
                weights.append(mask[:, :, None].expand(b, t, gh * gw).to(e.dtype))
            toks.append(e)
            sizes.append((gh, gw))
        tok = torch.cat(toks, 2)                                         # (B, T, Ntot, D)
        n_tot = tok.shape[2]
        keep = torch.cat(keeps, 2)
        wts = torch.cat(weights, 2)                                      # dates each token stands for
        k = keep.reshape(b, t * n_tot)
        n_keep = k.sum(1)
        Lk = int(n_keep.max())
        order = torch.sort((~k).to(torch.int8), dim=1, stable=True).indices[:, :Lk]
        x = tok.reshape(b, t * n_tot, dim).gather(1, order[..., None].expand(b, Lk, dim))
        key_mask = torch.arange(Lk, device=img.device)[None] < n_keep[:, None]
        self.apt_tokens = n_keep.float().mean().detach()                 # tokens per sample actually used
        if self.apt_debug is not None:                                   # for scripts/apt_group_viz.py
            self.apt_debug.update(sel=sel, order=order, n_keep=n_keep, n_tot=n_tot, sizes=sizes, t=t)
        x = self.encoder(x, key_mask, None)
        full = torch.zeros(b, t * n_tot, dim, device=x.device, dtype=x.dtype)
        full.scatter_(1, order[..., None].expand(b, Lk, dim), x)
        full = full.view(b, t, n_tot, dim)
        w = (wts * keep).to(full.dtype)[..., None]                       # weighted mean over time
        full = (full * w).sum(1) / w.sum(1).clamp(min=1.0)               # (B, Ntot, D)
        dense, start = 0, 0
        for lvl in range(L + 1):
            gh, gw = sizes[lvl]
            f = full[:, start:start + gh * gw].view(b, gh, gw, dim)
            start += gh * gw
            dense = dense + expand(f * sel[lvl][..., None].to(f.dtype), 2 ** lvl)
        return self.head(dense.reshape(b, self.gh * self.gw, dim))

    def forward(self, img: torch.Tensor, doy: torch.Tensor, mask: torch.Tensor,
                patch: int | None = None, tlen: int | None = None) -> torch.Tensor:
        if self.apt_tau:                                                 # APT alone, or APT + RLT (3D)
            return self._forward_apt(img, doy, mask)
        if self.rlt_tau > 0:
            return self._forward_rlt(img, doy, mask)
        flex = bool(self.flex_patch or self.flex_t)
        if flex:
            p = patch or (self._pick(self.flex_patch) if self.training and self.flex_patch else self.p0)
            t = tlen or (self._pick(self.flex_t) if self.training and self.flex_t else self.t0)
            tok, doy_t, mask_t = self.tokenizer(img, doy, mask, t, p)
            gh, gw = img.shape[-2] // p, img.shape[-1] // p
        else:
            tok, doy_t, mask_t = self.tokenizer(img, doy, mask)      # (B, T', G*N, D)
            gh, gw = self.gh, self.gw
        b, t, gn, dim = tok.shape
        G = self.G
        n = gn // G
        if self.pe_mode == "add":
            spe = self.spatial_pe() if not flex or gh == self.gh else self._flex_spatial_pe(gh, gw, tok)
            if spe is not None:
                tok = tok + spe.repeat(G, 1)[None, None]
            tok = tok + self.temporal_enc(doy_t)[:, :, None, :]
        elif self.pe_mode == "concat":
            from core.models.pe_variants import concat_sincos_pe
            tok = tok + concat_sincos_pe(doy_t, self.gh, self.gw, G, dim, group_sin=(G > 1 and self.group_enc == "sin"),
                                         time=self.concat_time)
        if self.group_emb is not None:
            tok = tok + self.group_emb.repeat_interleave(n, dim=0)[None, None]
        bias = self.rel_bias() if self.rel_bias is not None else None  # (h, N, N)

        if self.attention == "joint":
            x = tok.reshape(b, t * gn, dim)                           # time-major, then group, then grid
            key_mask = mask_t[:, :, None].expand(b, t, gn).reshape(b, t * gn)
            full_bias = bias.repeat(1, t, t) if bias is not None else None
            if self.rel3d is not None:
                full_bias = self.rel3d()                                  # (h, T'N, T'N): time and space offsets
            if self.pe_mode == "conv":
                for blk in self.encoder.blocks:
                    blk.mlp.set_grid(t, G, self.gh, self.gw, mask_t)
            x = self.encoder(x, key_mask, full_bias).view(b, t, gn, dim)
            x = masked_mean(x, mask_t[:, :, None].expand(b, t, gn), dim=1)   # (B, G*N, D)
            if G > 1:
                x = x.view(b, G, n, dim).mean(1)                       # merge spectral groups before the head
        else:
            x = tok.permute(0, 2, 1, 3).reshape(b * n, t, dim)        # one sequence per location
            key_mask = mask_t[:, None, :].expand(b, n, t).reshape(b * n, t)
            x = self.temporal(x, key_mask)
            x = masked_mean(x, key_mask, dim=1).view(b, n, dim)
            x = self.spatial(x, None, bias)
        if not flex or gh == self.gh:
            return self.head(x)
        y = self.head(x, gh, gw)                                      # (B, K, gh*p0, gw*p0)
        return F.interpolate(y, size=img.shape[-2:], mode="bilinear", align_corners=False)


def _init_weights(mod: nn.Module) -> None:
    if isinstance(mod, nn.Linear):
        nn.init.trunc_normal_(mod.weight, std=0.02)
        if mod.bias is not None:
            nn.init.zeros_(mod.bias)
    elif isinstance(mod, nn.LayerNorm):
        nn.init.ones_(mod.weight)
        nn.init.zeros_(mod.bias)


def build_model(cfg: dict) -> nn.Module:
    return SITSTransformer(cfg)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def check_param_budget(model: nn.Module, cfg: dict) -> tuple[int, bool, str]:
    n = count_params(model)
    budget, tol = float(cfg["model"]["param_budget"]), float(cfg["model"]["param_tolerance"])
    ok = abs(n - budget) <= tol * budget
    msg = f"{n / 1e6:.3f}M params (budget {budget / 1e6:.2f}M +/- {tol:.0%})"
    return n, ok, msg


def tokens_per_sample(cfg: dict) -> int:
    m, d = cfg["model"], cfg["data"]
    pt = m["tubelet_t"] if m["tokenizer"] != "patch2d" else 1
    return (d["max_dates"] // pt) * (d["img_size"] // m["patch_size"]) ** 2


_tokens_per_sample_base = tokens_per_sample


def tokens_per_sample(cfg: dict) -> int:  # noqa: F811  (spectral groups: 3 tokens per date and patch)
    m = cfg["model"]
    if m["tokenizer"] == "groups":
        return 3 * _tokens_per_sample_base({**cfg, "model": {**m, "tokenizer": "patch2d", "tubelet_t": 1}})
    return _tokens_per_sample_base(cfg)
