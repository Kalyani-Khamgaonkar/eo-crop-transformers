"""APT-2D (adaptive patch sizes by entropy). Run: pytest -q tests/test_apt.py"""

import torch

from core.config import apply_overrides, config_hash, load_protocol
from core.models.apt import expand, quadtree, region_entropy
from core.models.builder import build_model

BASE = {"model.tokenizer": "patch2d", "model.patch_size": 2, "model.attention": "joint",
        "model.spatial_pe": "learnable", "model.temporal_enc": "doy_sin"}


def _batch(cfg, b=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    d = cfg["data"]
    t = 12
    img = torch.randn(b, t, d["bands"], d["img_size"], d["img_size"], generator=g)
    img[:, :, :, :8, :8] = 0.3                                   # one flat 8 x 8 block
    doy = torch.sort(torch.randint(1, 450, (b, t), generator=g), dim=1).values
    mask = torch.ones(b, t, dtype=torch.bool)
    mask[0, t // 2:] = False
    doy[~mask] = 0
    img[~mask] = 0
    return img, doy, mask


def test_entropy_of_flat_region_is_zero():
    img = torch.zeros(1, 2, 3, 8, 8)
    img[..., 4:, 4:] = torch.randn(1, 2, 3, 4, 4)
    e = region_entropy(img, torch.ones(1, 2, dtype=torch.bool), 4)
    assert e[0, 0, 0] == 0 and e[0, 1, 1] > 0


def test_every_pixel_covered_once():
    img = torch.randn(3, 5, 10, 24, 24)
    img[:, :, :, :8] = 0.0
    mask = torch.ones(3, 5, dtype=torch.bool)
    for taus in ([0.5, 2.0], [5.0, 0.1], [9.0, 9.0], [-1.0, -1.0]):
        sel = quadtree(img, mask, 2, taus)
        cover = sum(expand(s.long()[..., None], 2 ** l)[..., 0] for l, s in enumerate(sel))
        assert (cover == 1).all(), taus


def test_no_merge_equals_plain_patch2_model():
    plain_cfg = apply_overrides(load_protocol(), BASE)
    apt_cfg = apply_overrides(load_protocol(), {**BASE, "model.apt_tau": [-1.0, -1.0]})   # never merge
    torch.manual_seed(0)
    plain = build_model(plain_cfg).eval()
    apt = build_model(apt_cfg).eval()
    missing, unexpected = apt.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and all(k.startswith("tokenizer.merge") or k.startswith("tokenizer.zero") for k in missing)
    img, doy, mask = _batch(plain_cfg)
    with torch.no_grad():
        a, b = plain(img, doy, mask), apt(img, doy, mask)
    assert torch.allclose(a, b, atol=1e-4), (a - b).abs().max()


def test_merge_fewer_tokens_and_backward():
    cfg = apply_overrides(load_protocol(), {**BASE, "model.apt_tau": [9.0, 9.0]})          # always merge to 8 px
    model = build_model(cfg).train()
    img, doy, mask = _batch(cfg)
    out = model(img, doy, mask)
    d = cfg["data"]
    assert out.shape == (2, d["num_classes"], d["img_size"], d["img_size"])
    out.mean().backward()
    assert model.tokenizer.zero[1].weight.grad.abs().sum() > 0
    assert float(model.apt_tokens) <= 9 * 12                        # 9 tokens per date


def test_mixed_sizes_run():
    cfg = apply_overrides(load_protocol(), {**BASE, "model.apt_tau": [3.0, 3.5], "model.spatial_pe": "sinusoidal"})
    model = build_model(cfg).eval()
    img, doy, mask = _batch(cfg)
    assert torch.isfinite(model(img, doy, mask)).all()


def test_old_run_names_unchanged():
    cfg = apply_overrides(load_protocol(), BASE)
    off = apply_overrides(load_protocol(), {**BASE, "model.apt_tau": []})
    assert config_hash(cfg) == config_hash(off)


def test_3d_without_merging_in_time_equals_apt():
    """APT + RLT with a tiny RLT threshold and no length encoding must equal APT alone."""
    apt_cfg = apply_overrides(load_protocol(), {**BASE, "model.apt_tau": [3.0, 3.5]})
    both_cfg = apply_overrides(load_protocol(), {**BASE, "model.apt_tau": [3.0, 3.5], "model.rlt_tau": 1e-12,
                                                 "model.rlt_len_enc": "none"})
    torch.manual_seed(0)
    apt = build_model(apt_cfg).eval()
    both = build_model(both_cfg).eval()
    both.load_state_dict(apt.state_dict(), strict=True)
    img, doy, mask = _batch(apt_cfg)
    img[:, :, :, :8, :8] += 0.01 * torch.arange(img.shape[1])[None, :, None, None, None]   # flat, but not repeated
    img[~mask] = 0
    with torch.no_grad():
        a, b = apt(img, doy, mask), both(img, doy, mask)
    assert torch.allclose(a, b, atol=1e-4), (a - b).abs().max()


def test_3d_merges_space_and_time():
    cfg = apply_overrides(load_protocol(), {**BASE, "model.apt_tau": [3.0, 3.5], "model.rlt_tau": 10.0})
    model = build_model(cfg).train()
    img, doy, mask = _batch(cfg)
    out = model(img, doy, mask)
    out.mean().backward()
    apt_only = build_model(apply_overrides(load_protocol(), {**BASE, "model.apt_tau": [3.0, 3.5]})).eval()
    with torch.no_grad():
        apt_only(img, doy, mask)
    assert float(model.apt_tokens) < float(apt_only.apt_tokens)     # time merging removes more tokens
    assert model.rlt_len.weight.grad is not None


# ---------------------------------------------------------------- per-band entropy + temporal groups
from core.models.apt import aggregate, group_entropy, region_score, temporal_groups  # noqa: E402


def _cube(b=2, t=20, c=10, seed=0):
    g = torch.Generator().manual_seed(seed)
    img = torch.randn(b, t, c, 24, 24, generator=g)
    doy = torch.sort(torch.randint(0, 456, (b, t), generator=g), dim=1).values
    mask = torch.ones(b, t, dtype=torch.bool)
    if b > 1:
        mask[1, 14:] = False
    doy[~mask] = 0
    return img, doy, mask


def test_defaults_equal_old_pooled_entropy():
    img, doy, mask = _cube()
    for s in (4, 8):
        assert torch.allclose(region_score(img, mask, doy, s), region_entropy(img, mask, s), atol=1e-5)


def test_uniform_field_perband_zero_pooled_high():
    img = torch.linspace(-2, 2, 10)[None, None, :, None, None].expand(1, 3, 10, 8, 8).clone()  # 10 band levels
    mask, doy = torch.ones(1, 3, dtype=torch.bool), torch.tensor([[10, 100, 300]])
    assert region_score(img, mask, doy, 8, "perband", 6)[0, 0, 0] == 0
    assert region_score(img, mask, doy, 8, "pooled", 6)[0, 0, 0] > 3          # 10 peaks -> log2(10) bits


def test_groups_skip_padding_and_empty_groups():
    doy = torch.tensor([[5, 80, 90, 0]]); mask = torch.tensor([[True, True, True, False]])
    g = temporal_groups(doy, mask, 6, "season")
    assert g.tolist() == [[0, 1, 1, -1]]
    gc = temporal_groups(doy, mask, 3, "count")
    assert gc.tolist() == [[0, 1, 2, -1]]
    img, _, _ = _cube(b=1, t=4)
    Hg, Hgb, n = group_entropy(img, mask, doy, 4, "perband", 6)
    assert n.tolist() == [[1, 2, 0, 0, 0, 0]] and Hgb.shape == (1, 6, 10, 6, 6)
    assert torch.allclose(aggregate(Hg, n, "mean"), (Hg[:, 0] + Hg[:, 1]) / 2)   # empty groups skipped


def test_mean_of_equal_groups_is_date_mean_and_max_is_higher():
    img, _, _ = _cube(b=1, t=12)
    mask = torch.ones(1, 12, dtype=torch.bool)
    doy = torch.arange(12)[None] * 38                                          # 2 dates per season window
    mean6 = region_score(img, mask, doy, 4, "perband", 6, how="mean")
    all1 = region_score(img, mask, doy, 4, "perband", 0)
    assert torch.allclose(mean6, all1, atol=1e-5)
    assert (region_score(img, mask, doy, 4, "perband", 6, how="max") >= mean6 - 1e-6).all()


def test_tgroup_model_runs_and_old_names_unchanged():
    over = {**BASE, "model.apt_tau": [1.5, 1.6], "model.spatial_pe": "sinusoidal", "model.apt_spectral": "perband",
            "model.apt_tgroups": 6, "model.apt_tagg": "max"}
    cfg = apply_overrides(load_protocol(), over)
    model = build_model(cfg).train()
    img, doy, mask = _batch(cfg)
    out = model(img, doy, mask)
    out.mean().backward()
    assert torch.isfinite(out).all()
    old = apply_overrides(load_protocol(), {**BASE, "model.apt_tau": [2.25, 2.34]})
    same = apply_overrides(load_protocol(), {**BASE, "model.apt_tau": [2.25, 2.34], "model.apt_spectral": "pooled",
                                             "model.apt_tgroups": 0, "model.apt_tagg": "max"})
    assert config_hash(old) == config_hash(same)
    assert config_hash(old) != config_hash(cfg)
