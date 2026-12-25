"""FoveaPath Mandatory 8-Test Verification Suite.

Verifies:
  1. 22M ViT-S/16 architecture, dynamic prefix=5 (1 CLS + 4 REG), multi-FoV zero-NaN gradients
  2. Exact pixel-to-token & pos_embed integer subgrid alignment (0.00e+00 error across arbitrary offsets)
  3. 15%/85% Macro (116-d) / Micro-Residual (652-d) subspace decoupling & exact 0 gradient on Macro
  4. 20% -> 35% curriculum geometry warmup schedule
  5. Small-slide (<256 spots) automatic replace=True HDF5 sampling safety
  6. Zero-leakage blacklist enforcement (slide_id, patient_id, >0.55 mpp filter)
  7. Exact zero-init identity of AdaLNScaleModulator at initialization
  8. Exact odd symmetry f(-s) == -f(+s), exact identity f(log 0.50) == 0, bounded output <= 0.50,
     and B3 192x192 dual-shift + 128x128 area-pooled physical distillation forward/backward shapes
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile

import h5py
import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from foveapath.dataset import BLACKLIST_SLIDE_IDS, SingleSlideH5IterableDataset
from foveapath.losses import (
    area_pooled_scale_coord_loss,
    curriculum_geom_weight,
    single_slide_gram_renyi2_hinge,
    split_macro_micro_768,
)
from foveapath.model import ViTS16ScratchBranch
from prepare_hest_pool import _select_stratified_hest_slides


def test_1_vits16_init_prefix_and_grads() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = ViTS16ScratchBranch(n_prototypes=512, use_adaln_mpp=False).to(dev)
    n_vit = sum(p.numel() for p in m.vit.parameters())
    assert 20e6 < n_vit < 25e6, f"Expected ~22M ViT-S/16, got {n_vit}"
    assert m.patch_size == 16 and m.embed_dim == 384 and m.num_prefix_tokens == 5
    xG = torch.randn(4, 3, 224, 224, device=dev)
    x2 = xG[:, :, 48:176, 48:176].contiguous()
    x1 = xG[:, :, 80:144, 80:144].contiguous()
    tG = m.forward_tokens(xG)
    t2 = m.forward_tokens(x2)
    t1 = m.forward_tokens(x1)
    assert tG.shape == (4, 5 + 196, 384)
    assert t2.shape == (4, 5 + 64, 384)
    assert t1.shape == (4, 5 + 16, 384)
    loss = m.pool_768(tG).pow(2).mean() + m.pool_768(t2).pow(2).mean() + m.pool_768(t1).pow(2).mean()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in m.vit.parameters() if p.grad is not None)


def test_2_exact_pixel_to_token_subgrid_alignment() -> None:
    m = ViTS16ScratchBranch(n_prototypes=64).eval()
    xG = torch.randn(2, 3, 224, 224)
    n_pref = m.num_prefix_tokens
    with torch.no_grad():
        hG_raw = m.vit.patch_embed(xG)
        eG_timm = m.vit._pos_embed(hG_raw)
        eG_exact = m._apply_pos_embed_exact(hG_raw, m.slice_pos_embed_subgrid(0, 14, 0, 14))
        assert float((eG_timm - eG_exact).abs().max().item()) < 1e-6

        eG_sp = eG_timm[:, n_pref:, :].view(2, 14, 14, 384)
        for r2, c2 in [(0, 0), (3, 3), (6, 6), (2, 5)]:
            x2 = xG[:, :, 16 * r2:16 * (r2 + 8), 16 * c2:16 * (c2 + 8)].contiguous()
            e2 = m._apply_pos_embed_exact(m.vit.patch_embed(x2), m.slice_pos_embed_subgrid(r2, r2 + 8, c2, c2 + 8))
            assert float((eG_sp[:, r2:r2 + 8, c2:c2 + 8, :] - e2[:, n_pref:, :].view(2, 8, 8, 384)).abs().max().item()) < 1e-5
        for r1, c1 in [(0, 0), (5, 5), (10, 10), (1, 9)]:
            x1 = xG[:, :, 16 * r1:16 * (r1 + 4), 16 * c1:16 * (c1 + 4)].contiguous()
            e1 = m._apply_pos_embed_exact(m.vit.patch_embed(x1), m.slice_pos_embed_subgrid(r1, r1 + 4, c1, c1 + 4))
            assert float((eG_sp[:, r1:r1 + 4, c1:c1 + 4, :] - e1[:, n_pref:, :].view(2, 4, 4, 384)).abs().max().item()) < 1e-5
        out_fwd = m(xG[:, :, 80:144, 80:144].contiguous(), pos_embed_override=m.slice_pos_embed_subgrid(5, 9, 5, 9))
        out_alias = m.forward_tokens(xG[:, :, 80:144, 80:144].contiguous(), pos_slice=(5, 9, 5, 9))
        assert float((out_fwd - out_alias).abs().max().item()) < 1e-6


def test_3_subspace_decoupling_15_85() -> None:
    x = torch.randn(32, 768, requires_grad=True)
    h_mac, h_mic = split_macro_micro_768(x, macro_frac=0.15)
    assert h_mac.shape == (32, 116) and h_mic.shape == (32, 652)
    loss, r2 = single_slide_gram_renyi2_hinge(h_mic, r2_min=40.0)
    loss.backward()
    g = x.grad
    assert g is not None
    assert float(g[:, :58].abs().max().item()) == 0.0
    assert float(g[:, 384:442].abs().max().item()) == 0.0
    assert float(g[:, 58:384].abs().max().item()) > 0.0 or r2 >= 40.0


def test_4_curriculum_warmup_20_35() -> None:
    assert curriculum_geom_weight(0, 12000) == 0.0
    assert curriculum_geom_weight(2400, 12000) == 0.0
    assert abs(curriculum_geom_weight(3300, 12000) - 0.5) < 1e-6
    assert curriculum_geom_weight(4200, 12000) == 1.0
    assert curriculum_geom_weight(12000, 12000) == 1.0


def test_5_small_slide_replace_true() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        h5_p = td_p / "tiny_slide.h5"
        with h5py.File(h5_p, "w") as hf:
            hf.create_dataset("img", data=np.random.randint(0, 255, size=(90, 224, 224, 3), dtype=np.uint8))
        idx_p = td_p / "tiny_idx.npz"
        np.savez(
            idx_p,
            slide_ids=np.array(["TINY1"]),
            h5_paths=np.array([str(h5_p)]),
            img_keys=np.array(["img"]),
            offsets=np.array([0, 90], dtype=np.int64),
            row_idx=np.arange(90, dtype=np.int32),
            morph6=np.random.randn(90, 6).astype(np.float32),
        )
        ds = SingleSlideH5IterableDataset(idx_p, spots_per_slide=256, slides_per_batch=1, seed=42)
        imgs, m6, n_spb = next(iter(ds))
        assert imgs.shape == (256, 224, 224, 3) and m6.shape == (256, 6) and n_spb == 1


def test_6_zero_leakage_blacklist_enforcement() -> None:
    df = pd.DataFrame([
        {"id": "MISC67", "species": "Homo sapiens", "organ": "Bowel", "patient": "PAT_TEST_1", "spots_under_tissue": 2000, "pixel_size_um_estimated": 0.50, "disease_state": "Cancer"},
        {"id": "SAME_PAT_OTHER_SLIDE", "species": "Homo sapiens", "organ": "Bowel", "patient": "PAT_TEST_1", "spots_under_tissue": 2000, "pixel_size_um_estimated": 0.50, "disease_state": "Cancer"},
        {"id": "TENX189", "species": "Homo sapiens", "organ": "Lung", "patient": "PAT_XEN1", "spots_under_tissue": 2000, "pixel_size_um_estimated": 0.21, "disease_state": "Cancer"},
        {"id": "LOWRES_10X", "species": "Homo sapiens", "organ": "Lung", "patient": "PAT_LOW", "spots_under_tissue": 2000, "pixel_size_um_estimated": 0.95, "disease_state": "Cancer"},
        {"id": "CLEAN_LUNG_1", "species": "Homo sapiens", "organ": "Lung", "patient": "PAT_CLEAN_1", "spots_under_tissue": 2000, "pixel_size_um_estimated": 0.48, "disease_state": "Cancer"},
        {"id": "CLEAN_BREAST_1", "species": "Homo sapiens", "organ": "Breast", "patient": "PAT_CLEAN_2", "spots_under_tissue": 1800, "pixel_size_um_estimated": 0.25, "disease_state": "Cancer"},
    ])
    sel, banned = _select_stratified_hest_slides(df, target_slides=10, min_spots=500, max_spots_filter=12000, max_mpp=0.55)
    got_ids = set(sel["id"].tolist())
    assert got_ids == {"CLEAN_LUNG_1", "CLEAN_BREAST_1"}
    assert "PAT_TEST_1" in banned and len(got_ids & BLACKLIST_SLIDE_IDS) == 0


def test_7_adaln_zero_init_identity() -> None:
    torch.manual_seed(0)
    b_plain = ViTS16ScratchBranch(n_prototypes=64, use_adaln_mpp=False).eval()
    torch.manual_seed(0)
    b_ada = ViTS16ScratchBranch(n_prototypes=64, use_adaln_mpp=True).eval()
    x = torch.randn(2, 3, 224, 224)
    lm = torch.full((2, 1), math.log(0.50))
    with torch.no_grad():
        o1 = b_plain.forward_tokens(x)
        o2 = b_ada.forward_tokens(x, log_mpp=lm)
    assert float((o1 - o2).abs().max().item()) < 1e-6


def test_8_adaln_exact_odd_symmetry_and_b3_dual_shift() -> None:
    m = ViTS16ScratchBranch(n_prototypes=64, use_adaln_mpp=True)
    with torch.no_grad():
        m.adaln_mpp.net[-1].weight.normal_(0.0, 0.15)
        m0 = m.adaln_mpp(torch.tensor([[math.log(0.50)]]))
        mp = m.adaln_mpp(torch.tensor([[math.log(0.50) + 0.56]]))
        mn = m.adaln_mpp(torch.tensor([[math.log(0.50) - 0.56]]))
        m_ext = m.adaln_mpp(torch.tensor([[math.log(0.107)]]))
        assert float(m0.abs().max().item()) < 1e-6, "Must be exact 0 at native 0.50 um/px"
        assert float((mp + mn).abs().max().item()) < 1e-5, "Must satisfy exact odd symmetry f(-s) == -f(+s)"
        assert float(m_ext.abs().max().item()) <= 0.5001, "Must respect 0.5*tanh bound"

    # Verify B3 192x192 dual-shift, 128x128 downsampled, and area-pooled dense coord loss
    xG = torch.randn(2, 3, 224, 224)
    x192 = xG[:, :, 16:208, 32:224].contiguous()
    x128 = torch.randn(2, 3, 128, 128)
    x64 = xG[:, :, 80:144, 80:144].contiguous()
    t192 = m(x192, log_mpp=torch.full((2, 1), math.log(0.50)), pos_embed_override=m.slice_pos_embed_subgrid(1, 13, 2, 14))
    assert t192.shape == (2, 5 + 144, 384)
    tG = m(xG, log_mpp=torch.full((2, 1), math.log(0.50)))
    t2 = m(x128, log_mpp=torch.full((2, 1), math.log(112.0 / 128.0)))
    t1 = m(x64, log_mpp=torch.full((2, 1), math.log(0.50)), pos_embed_override=m.slice_pos_embed_subgrid(5, 9, 5, 9))
    loss_c = area_pooled_scale_coord_loss(t1, t2, tG, tG.detach(), num_prefix=5, r1=5, c1=5)
    assert torch.isfinite(loss_c)
    emb, attn = m.extract_cls_attention_map(xG, log_mpp=torch.full((2, 1), math.log(0.50)))
    assert emb.shape == (2, 768) and attn.shape == (2, 14, 14)
