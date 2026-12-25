"""Core FoveaPath 22M ViT-S/16 architecture:
  - Constant-0.50 um/px exact pos_embed integer sub-grid slicing (zero bilinear scale warping)
  - Zero-initialized exact-odd bounded AdaLN(log mpp) physical magnification conditioner
  - Unified 768-d [CLS (384) || MeanPatch (384)] readout + [CLS] -> 14x14 foveal attention extraction
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .morph6_utils import IMAGENET_MEAN, IMAGENET_STD


def _normalize_imagenet_gpu(x01: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=x01.device, dtype=x01.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x01.device, dtype=x01.dtype).view(1, 3, 1, 1)
    return (x01 - mean) / std


class DINOPrototypeHead(nn.Module):
    """DINOv2/iBOT 3-layer LayerNorm-MLP + L2 bottleneck + orthogonal weight-normalized prototype layer."""

    def __init__(
        self,
        in_dim: int = 384,
        hidden_dim: int = 1536,
        bottleneck_dim: int = 256,
        n_prototypes: int = 2048,
    ) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, bottleneck_dim, bias=False),
            nn.LayerNorm(bottleneck_dim, elementwise_affine=False),
        )
        self.last_layer = nn.Linear(bottleneck_dim, n_prototypes, bias=False)
        nn.init.orthogonal_(self.last_layer.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.mlp(x)
        h = F.normalize(h.float(), dim=-1, eps=1e-6).to(x.dtype)
        w = F.normalize(self.last_layer.weight.float(), dim=-1, eps=1e-6).to(x.dtype)
        return F.linear(h, w)


class AdaLNScaleModulator(nn.Module):
    """Zero-initialized exact-odd bounded physical magnification conditioner AdaLN(log mpp).

    Properties:
      - Exact identity f(log 0.50) == 0 at native 0.50 um/px (zero interference with constant-scale features).
      - Exact odd symmetry f(-s) == -f(+s) via bias=False + Tanh so scale derivatives learned strictly from
        coarser downsampling (0.50 -> 0.875 um/px, s > 0) extrapolate anti-symmetrically to finer unseen OOD
        magnifications (s < 0) without ever exposing zoomed OOD patches during pretraining.
      - Smooth 0.5 * tanh output bound prevents OOD activation divergence.
    """

    def __init__(self, dim: int = 384, depth: int = 12) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 64, bias=False),
            nn.Tanh(),
            nn.Linear(64, depth * 2 * dim, bias=False),
        )
        nn.init.zeros_(self.net[-1].weight)
        self.dim = dim
        self.depth = depth
        self.ref_log_mpp = math.log(0.50)

    def forward(self, log_mpp: torch.Tensor) -> torch.Tensor:
        delta = torch.tanh((log_mpp - self.ref_log_mpp) / 1.5) * 1.5
        return 0.5 * torch.tanh(self.net(delta)).view(-1, self.depth, 2, self.dim)


class ViTS16ScratchBranch(nn.Module):
    """One branch (Student or EMA Teacher) of 22M ViT-S/16 + 4 register tokens + SSL heads + optional AdaLN-mpp."""

    def __init__(
        self,
        n_prototypes: int = 2048,
        use_adaln_mpp: bool = False,
        grad_ckpt: bool = False,
    ) -> None:
        super().__init__()
        self.vit = timm.create_model(
            "vit_small_patch16_224",
            pretrained=False,
            img_size=224,
            patch_size=16,
            embed_dim=384,
            depth=12,
            num_heads=6,
            reg_tokens=4,
            init_values=0.1,
            num_classes=0,
            dynamic_img_size=True,
        )
        self.embed_dim = int(self.vit.embed_dim)
        self.patch_size = int(self.vit.patch_embed.patch_size[0])
        self.num_prefix_tokens = int(self.vit.num_prefix_tokens)  # 1 CLS + 4 REG = 5
        self.grad_ckpt = bool(grad_ckpt)

        self.mask_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        nn.init.normal_(self.mask_token, std=0.02)

        self.cls_head = DINOPrototypeHead(self.embed_dim, 1536, 256, n_prototypes)
        self.patch_head = DINOPrototypeHead(self.embed_dim, 1536, 256, n_prototypes)
        self.nce_head = nn.Sequential(
            nn.Linear(self.embed_dim, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Linear(1024, 256),
        )
        self.adaln_mpp = AdaLNScaleModulator(self.embed_dim, len(self.vit.blocks)) if use_adaln_mpp else None

    def slice_pos_embed_subgrid(self, r0: int, r1: int, c0: int, c1: int) -> torch.Tensor:
        """Exact differentiable slice of 14x14 pos_embed WITHOUT bilinear stretching (preserves 0.50 um/px)."""
        pe = self.vit.pos_embed
        gh, gw = self.vit.patch_embed.grid_size
        if self.vit.no_embed_class:
            return pe.view(1, gh, gw, -1)[:, r0:r1, c0:c1, :].reshape(1, -1, pe.shape[-1])
        n_pref = self.num_prefix_tokens
        pref = pe[:, :n_pref, :]
        grid = pe[:, n_pref:, :].view(1, gh, gw, -1)[:, r0:r1, c0:c1, :].reshape(1, -1, pe.shape[-1])
        return torch.cat([pref, grid], dim=1)

    def _apply_pos_embed_exact(self, h: torch.Tensor, pos_embed_override: torch.Tensor | None) -> torch.Tensor:
        if pos_embed_override is None:
            return self.vit._pos_embed(h)
        b_sz = h.shape[0]
        h_flat = h.reshape(b_sz, -1, h.shape[-1])
        to_cat = []
        if self.vit.cls_token is not None:
            to_cat.append(self.vit.cls_token.expand(b_sz, -1, -1))
        if getattr(self.vit, "reg_token", None) is not None:
            to_cat.append(self.vit.reg_token.expand(b_sz, -1, -1))
        pe_use = pos_embed_override.to(dtype=h_flat.dtype)
        if self.vit.no_embed_class:
            x = h_flat + pe_use
            if to_cat:
                x = torch.cat(to_cat + [x], dim=1)
        else:
            x = torch.cat(to_cat + [h_flat], dim=1) if to_cat else h_flat
            x = x + pe_use
        return self.vit.pos_drop(x)

    def forward(
        self,
        x_norm: torch.Tensor,
        patch_mask: torch.Tensor | None = None,
        log_mpp: torch.Tensor | None = None,
        pos_embed_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.vit.patch_embed(x_norm)
        if patch_mask is not None:
            if h.ndim == 4:
                b_h, gh, gw, dh = h.shape
                pm = patch_mask.view(b_h, gh, gw, 1)
                mt = self.mask_token.to(dtype=h.dtype).view(1, 1, 1, dh).expand(b_h, gh, gw, dh)
                h = torch.where(pm, mt, h)
            else:
                mt = self.mask_token.to(dtype=h.dtype).expand(h.shape[0], h.shape[1], -1)
                h = torch.where(patch_mask.unsqueeze(-1), mt, h)
        h = self._apply_pos_embed_exact(h, pos_embed_override)
        h = self.vit.patch_drop(h)
        h = self.vit.norm_pre(h)

        mod = None
        if self.adaln_mpp is not None and log_mpp is not None:
            mod = self.adaln_mpp(log_mpp.to(dtype=h.dtype))

        for i, blk in enumerate(self.vit.blocks):
            if self.grad_ckpt and self.training:
                h = checkpoint(blk, h, use_reentrant=False)
            else:
                h = blk(h)
            if mod is not None:
                gamma = mod[:, i, 0, :].unsqueeze(1)
                beta = mod[:, i, 1, :].unsqueeze(1)
                h = h * (1.0 + gamma) + beta
        return self.vit.norm(h)

    def forward_tokens(
        self,
        x_norm: torch.Tensor,
        patch_mask: torch.Tensor | None = None,
        log_mpp: torch.Tensor | None = None,
        pos_slice: tuple[int, int, int, int] | None = None,
    ) -> torch.Tensor:
        pe_ov = self.slice_pos_embed_subgrid(*pos_slice) if pos_slice is not None else None
        return self.forward(x_norm, patch_mask=patch_mask, log_mpp=log_mpp, pos_embed_override=pe_ov)

    def pool_768(self, toks: torch.Tensor) -> torch.Tensor:
        """Unified 768-d readout = concat([CLS (384), mean_patch (384)])."""
        cls = toks[:, 0]
        pmean = toks[:, self.num_prefix_tokens:].mean(dim=1)
        return torch.cat([cls, pmean], dim=-1)

    @torch.no_grad()
    def extract_cls_attention_map(
        self,
        x_norm: torch.Tensor,
        log_mpp: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (emb_768, last_block_cls_spatial_attn [B, gh, gw]) without mutating fused_attn."""
        last_attn = self.vit.blocks[-1].attn
        n_pref = self.num_prefix_tokens
        buf: list[torch.Tensor] = []

        def _hook(_m: nn.Module, inputs: tuple[Any, ...]) -> None:
            x_in = inputs[0]
            b_sz, n_tok, _ = x_in.shape
            qkv = last_attn.qkv(x_in).reshape(b_sz, n_tok, 3, last_attn.num_heads, last_attn.head_dim).permute(2, 0, 3, 1, 4)
            q, k, _ = qkv.unbind(0)
            q, k = last_attn.q_norm(q), last_attn.k_norm(k)
            q0 = q[:, :, 0:1, :] * last_attn.scale
            probs = (q0 @ k.transpose(-2, -1)).squeeze(2).float().softmax(dim=-1)
            sp = probs[:, :, n_pref:].mean(dim=1)
            buf.append(sp)

        handle = last_attn.register_forward_pre_hook(_hook)
        try:
            toks = self.forward_tokens(x_norm, patch_mask=None, log_mpp=log_mpp)
            emb = self.pool_768(toks)
        finally:
            handle.remove()

        gh = x_norm.shape[-2] // self.patch_size
        gw = x_norm.shape[-1] // self.patch_size
        return emb, buf[0].view(-1, gh, gw)


def load_foveapath_checkpoint(ckpt_path: str | Path, device: torch.device | str = "cuda") -> tuple[ViTS16ScratchBranch, str]:
    """Load any released FoveaPath checkpoint (Scratch-A / B1 / B2 / B3) cleanly for inference."""
    dev = torch.device(device)
    ck = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    use_adaln = bool(ck.get("use_adaln_mpp", False))
    mode = str(ck.get("mode", "scratch_b3"))
    branch = ViTS16ScratchBranch(n_prototypes=16, use_adaln_mpp=use_adaln, grad_ckpt=False)
    branch.vit.load_state_dict(ck["teacher_vit"], strict=True)
    if use_adaln and ck.get("teacher_adaln") is not None and branch.adaln_mpp is not None:
        branch.adaln_mpp.load_state_dict(ck["teacher_adaln"], strict=True)
    return branch.to(dev).eval(), mode


@torch.no_grad()
def extract_foveapath_embs(
    branch: ViTS16ScratchBranch,
    imgs_u8: np.ndarray,
    device: torch.device | str = "cuda",
    mpp_val: float = 0.50,
    batch_size: int = 256,
    pos_slice: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Batch-extract 768-d [CLS || MeanPatch] embeddings from uint8 HWC patches."""
    dev = torch.device(device)
    bs = min(512, batch_size * 2) if imgs_u8.shape[1] <= 64 else batch_size
    outs = []
    with torch.inference_mode():
        for st in range(0, len(imgs_u8), bs):
            xb = torch.from_numpy(np.asarray(imgs_u8[st:st + bs], dtype=np.uint8)).to(dev, non_blocking=True)
            xb = _normalize_imagenet_gpu(xb.permute(0, 3, 1, 2).float() / 255.0)
            lm = torch.full((len(xb), 1), math.log(mpp_val), device=dev, dtype=torch.float32) if branch.adaln_mpp is not None else None
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                toks = branch.forward_tokens(xb, patch_mask=None, log_mpp=lm, pos_slice=pos_slice)
                emb = branch.pool_768(toks)
            outs.append(emb.float().cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float32)
