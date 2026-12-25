"""FoveaPath SSL objectives, zero-geometric-distortion pathology augmentations,
15%/85% Macro/Micro-Residual subspace decoupling, single-slide M x M Gram Rényi-2 hinge,
within-slide 6D optical leakage cap, and area-pooled physical scale distillation.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .morph6_utils import IMAGENET_MEAN, IMAGENET_STD


def normalize_imagenet_gpu(x01: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=x01.device, dtype=x01.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x01.device, dtype=x01.dtype).view(1, 3, 1, 1)
    return (x01 - mean) / std


@torch.no_grad()
def apply_beer_lambert_od_jitter(x01: torch.Tensor, strength: float = 0.14) -> torch.Tensor:
    """Strictly physics-preserving Beer-Lambert OD stain perturbation (zero geometric warp)."""
    b = x01.shape[0]
    dev = x01.device
    od = -torch.log(torch.clamp(x01, 1.0 / 255.0, 1.0))
    scale = 1.0 + (torch.rand((b, 3, 1, 1), device=dev) * 2.0 - 1.0) * strength
    shift = (torch.rand((b, 3, 1, 1), device=dev) * 2.0 - 1.0) * (strength * 0.25)
    od_j = torch.clamp(od * scale + shift, 0.0, 6.0)
    return torch.clamp(torch.exp(-od_j), 0.0, 1.0)


@torch.no_grad()
def strong_pathology_photo_aug(
    x01: torch.Tensor,
    od_strength: float = 0.35,
    p_gray: float = 0.25,
    p_blur: float = 0.40,
) -> torch.Tensor:
    """Zero-geometric-distortion strong photometric aug (Beer-Lambert OD + ColorJitter + Grayscale + Blur)."""
    b = x01.shape[0]
    dev = x01.device
    y = apply_beer_lambert_od_jitter(x01, strength=od_strength)
    m_cj = (torch.rand((b, 1, 1, 1), device=dev) < 0.85).float()
    br = 1.0 + (torch.rand((b, 1, 1, 1), device=dev) * 2.0 - 1.0) * 0.35 * m_cj
    ct = 1.0 + (torch.rand((b, 1, 1, 1), device=dev) * 2.0 - 1.0) * 0.35 * m_cj
    sat = 1.0 + (torch.rand((b, 1, 1, 1), device=dev) * 2.0 - 1.0) * 0.35 * m_cj
    y = torch.clamp(y * br, 0.0, 1.0)
    mu = y.mean(dim=(-2, -1), keepdim=True)
    y = torch.clamp((y - mu) * ct + mu, 0.0, 1.0)
    gray = (0.2989 * y[:, 0:1] + 0.5870 * y[:, 1:2] + 0.1140 * y[:, 2:3]).expand(-1, 3, -1, -1)
    y = torch.clamp(gray + (y - gray) * sat, 0.0, 1.0)
    if p_gray > 0.0:
        m_g = (torch.rand((b, 1, 1, 1), device=dev) < p_gray).float()
        y = y * (1.0 - m_g) + gray * m_g
    if p_blur > 0.0:
        m_b = (torch.rand((b, 1, 1, 1), device=dev) < p_blur).float()
        k1 = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=dev, dtype=y.dtype) / 16.0
        k2 = (k1[:, None] * k1[None, :]).view(1, 1, 5, 5).repeat(3, 1, 1, 1)
        yb = F.conv2d(F.pad(y, (2, 2, 2, 2), mode="reflect"), k2, groups=3)
        y = y * (1.0 - m_b) + yb * m_b
    return torch.clamp(y, 0.0, 1.0)


@torch.no_grad()
def apply_dihedral_d4(x: torch.Tensor) -> tuple[torch.Tensor, int, bool, bool]:
    """Apply exact D4 dihedral symmetry (8 discrete symmetries, zero interpolation)."""
    k_rot = int(torch.randint(0, 4, (1,)).item())
    fh = bool(torch.rand(1).item() < 0.5)
    fv = bool(torch.rand(1).item() < 0.5)
    y = x
    if k_rot > 0:
        y = torch.rot90(y, k_rot, dims=(-2, -1))
    if fh:
        y = torch.flip(y, dims=(-1,))
    if fv:
        y = torch.flip(y, dims=(-2,))
    return y.contiguous(), k_rot, fh, fv


@torch.no_grad()
def batched_random_resized_crop(
    x01: torch.Tensor,
    out_size: int,
    scale_min: float,
    scale_max: float,
) -> torch.Tensor:
    """Fast GPU RandomResizedCrop for the Scratch-A variable-scale baseline."""
    b, c, _, _ = x01.shape
    dev = x01.device
    area_s = torch.empty(b, device=dev).uniform_(scale_min, scale_max)
    aspect = torch.exp(torch.empty(b, device=dev).uniform_(math.log(0.75), math.log(1.333)))
    sh = torch.clamp(torch.sqrt(area_s / aspect), 0.15, 1.0)
    sw = torch.clamp(torch.sqrt(area_s * aspect), 0.15, 1.0)
    tx = (torch.rand(b, device=dev) * 2.0 - 1.0) * (1.0 - sw)
    ty = (torch.rand(b, device=dev) * 2.0 - 1.0) * (1.0 - sh)

    theta = torch.zeros((b, 2, 3), device=dev, dtype=torch.float32)
    theta[:, 0, 0] = sw
    theta[:, 1, 1] = sh
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, size=(b, c, out_size, out_size), align_corners=False)
    return F.grid_sample(x01.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)


@torch.no_grad()
def dino_center_sharpen(
    logits: torch.Tensor,
    center: torch.Tensor,
    temp: float,
    center_momentum: float = 0.9,
) -> torch.Tensor:
    """Canonical DINO/iBOT EMA Centering + Sharpening."""
    lf = logits.float()
    q = F.softmax((lf - center) / max(float(temp), 1e-4), dim=-1)
    batch_mean = lf.mean(dim=0, keepdim=True)
    center.mul_(center_momentum).add_(batch_mean, alpha=1.0 - center_momentum)
    return q


def sample_small_block_masks(
    b: int,
    grid_size: int = 14,
    mask_ratio: float = 0.45,
    device: torch.device = torch.device("cuda"),
) -> torch.Tensor:
    """Sample 1x1 to 2x2 small-block spatial masks (8-16 um at 0.50 um/px) for iBOT."""
    n_tok = grid_size * grid_size
    target = int(round(n_tok * mask_ratio))
    masks = torch.zeros((b, grid_size, grid_size), dtype=torch.bool, device=device)
    n_2x2 = max(1, target // 6)
    r2 = torch.randint(0, grid_size - 1, (b, n_2x2), device=device)
    c2 = torch.randint(0, grid_size - 1, (b, n_2x2), device=device)
    b_idx = torch.arange(b, device=device).unsqueeze(1).expand(b, n_2x2)
    masks[b_idx, r2, c2] = True
    masks[b_idx, r2 + 1, c2] = True
    masks[b_idx, r2, c2 + 1] = True
    masks[b_idx, r2 + 1, c2 + 1] = True
    rand_p = torch.rand((b, grid_size, grid_size), device=device)
    masks = masks | (rand_p < max(0.05, mask_ratio - 0.25))
    return masks.view(b, n_tok)


def within_and_cross_infonce(q: torch.Tensor, k: torch.Tensor, n_spb: int, tau: float = 0.10) -> torch.Tensor:
    """80% strictly within-slide InfoNCE (blocks slide-stain shortcut) + 20% cross-slide InfoNCE."""
    b, d = q.shape
    m = b // max(n_spb, 1)
    qn = F.normalize(q.float(), dim=-1, eps=1e-6)
    kn = F.normalize(k.float(), dim=-1, eps=1e-6)
    q3, k3 = qn.view(n_spb, m, d), kn.view(n_spb, m, d)
    l_ws = F.cross_entropy(
        torch.bmm(q3, k3.transpose(1, 2)).reshape(b, m) / tau,
        torch.arange(m, device=q.device).unsqueeze(0).expand(n_spb, m).reshape(b),
    )
    if n_spb <= 1:
        return l_ws
    l_cs = F.cross_entropy((qn @ kn.T) / tau, torch.arange(b, device=q.device))
    return 0.80 * l_ws + 0.20 * l_cs


def koleo_loss(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Standard DINOv2 KoLeo nearest-neighbor entropy regularizer."""
    xn = F.normalize(x.float(), dim=-1, eps=eps)
    dots = xn @ xn.T
    dots.fill_diagonal_(-2.0)
    nn_sim = dots.max(dim=-1).values
    dist = torch.sqrt(torch.clamp(2.0 - 2.0 * nn_sim, min=eps))
    return -torch.log(dist + eps).mean()


def split_macro_micro_768(emb_768: torch.Tensor, macro_frac: float = 0.15) -> tuple[torch.Tensor, torch.Tensor]:
    """Explicitly decouple 768-d [CLS(384) || MeanPatch(384)] into 15% Macro (116-d) & 85% Micro-Residual (652-d)."""
    d_half = emb_768.shape[-1] // 2
    m_half = int(round(d_half * macro_frac))
    cls_v, pm_v = emb_768[:, :d_half], emb_768[:, d_half:]
    h_macro = torch.cat([cls_v[:, :m_half], pm_v[:, :m_half]], dim=-1)
    h_micro = torch.cat([cls_v[:, m_half:], pm_v[:, m_half:]], dim=-1)
    return h_macro, h_micro


def curriculum_geom_weight(step: int, total_steps: int, start_frac: float = 0.20, full_frac: float = 0.35) -> float:
    """Strict 0%->20% warmup=0, 20%->35% linear ramp, 35%->100% full=1.0 schedule."""
    prog = float(step) / float(max(total_steps, 1))
    if prog <= start_frac:
        return 0.0
    if prog >= full_frac:
        return 1.0
    return (prog - start_frac) / max(full_frac - start_frac, 1e-6)


class PairedFIFOQueue:
    """Paired (H_micro, Z_opt) queue for unbiased within-slide optical leakage estimation."""

    def __init__(self, max_size: int, dim: int, aux_dim: int, device: torch.device) -> None:
        self.max_size = int(max_size)
        self.buf = torch.zeros((self.max_size, dim), device=device, dtype=torch.float32)
        self.aux = torch.zeros((self.max_size, aux_dim), device=device, dtype=torch.float32)
        self.ptr = 0
        self.filled = 0

    @torch.no_grad()
    def enqueue(self, x: torch.Tensor, z: torch.Tensor) -> None:
        xf, zf = x.detach().float(), z.detach().float()
        b = xf.shape[0]
        if b >= self.max_size:
            self.buf.copy_(xf[-self.max_size:])
            self.aux.copy_(zf[-self.max_size:])
            self.ptr, self.filled = 0, self.max_size
            return
        end = self.ptr + b
        if end <= self.max_size:
            self.buf[self.ptr:end].copy_(xf)
            self.aux[self.ptr:end].copy_(zf)
        else:
            f1 = self.max_size - self.ptr
            self.buf[self.ptr:].copy_(xf[:f1])
            self.buf[:b - f1].copy_(xf[f1:])
            self.aux[self.ptr:].copy_(zf[:f1])
            self.aux[:b - f1].copy_(zf[f1:])
        self.ptr = end % self.max_size
        self.filled = min(self.max_size, self.filled + b)

    def get(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.buf[:self.filled], self.aux[:self.filled]


def single_slide_gram_renyi2_hinge(H_sc: torch.Tensor, r2_min: float = 40.0) -> tuple[torch.Tensor, float]:
    """Exact single-slide M x M Gram duality covariance Rényi-2 effective rank hinge (zero SVD/NaN)."""
    Hc = H_sc.float()
    Hc = Hc - Hc.mean(dim=0, keepdim=True)
    m = float(Hc.shape[0])
    K = (Hc @ Hc.T) / max(m, 1.0)
    tr_k = torch.diagonal(K).sum()
    frob2 = K.pow(2).sum()
    r2_val = (tr_k * tr_k) / (frob2 + 1e-8)
    rank_loss = F.relu(math.log(float(r2_min)) - torch.log(r2_val + 1e-6)).pow(2)
    col_std = torch.sqrt(Hc.var(dim=0, unbiased=False) + 1e-6)
    var_loss = F.relu(0.15 - col_std).pow(2).mean()
    return rank_loss + 0.1 * var_loss, float(r2_val.detach().item())


def within_slide_leak_hinge(
    H_sc: torch.Tensor,
    m6_sc: torch.Tensor,
    queue: PairedFIFOQueue,
    tau_leak: float = 0.025,
    eps: float = 1e-2,
) -> tuple[torch.Tensor, float]:
    """Differentiable within-slide 6D optical compartment leakage cap R^2(Z_opt) <= tau_leak."""
    qh, qz = queue.get()
    if qh.shape[0] > 0:
        H_all = torch.cat([H_sc.float(), qh.detach()], dim=0)
        Z_all = torch.cat([m6_sc.float(), qz.detach()], dim=0)
    else:
        H_all, Z_all = H_sc.float(), m6_sc.float()

    Hc = H_all - H_all.mean(dim=0, keepdim=True)
    Z = Z_all - Z_all.mean(dim=0, keepdim=True)
    Z = Z / (Z.std(dim=0, keepdim=True) + 1e-5)
    ZtZ = Z.T @ Z + eps * torch.eye(Z.shape[1], device=Z.device, dtype=torch.float32)
    H_hat = Z @ torch.linalg.solve(ZtZ, Z.T @ Hc)
    r2_leak = H_hat.pow(2).sum() / (Hc.pow(2).sum() + 1e-6)
    return F.relu(r2_leak - float(tau_leak)), float(r2_leak.detach().item())


def coord_subgrid_patch_loss_vit16(
    stu_L1_toks: torch.Tensor,
    stu_L2_toks: torch.Tensor,
    stu_G_toks: torch.Tensor,
    tea_G_toks: torch.Tensor,
    num_prefix: int,
    r2: int = 3,
    c2: int = 3,
    r1: int = 5,
    c1: int = 5,
) -> torch.Tensor:
    """Exact pixel-aligned ViT-S/16 constant-0.50 um/px sub-grid patch matching."""
    b, _, d = tea_G_toks.shape
    tG = F.normalize(tea_G_toks[:, num_prefix:].float(), dim=-1).view(b, 14, 14, d)
    sG = F.normalize(stu_G_toks[:, num_prefix:].float(), dim=-1).view(b, 14, 14, d)
    s2 = F.normalize(stu_L2_toks[:, num_prefix:].float(), dim=-1).view(b, 8, 8, d)
    s1 = F.normalize(stu_L1_toks[:, num_prefix:].float(), dim=-1).view(b, 4, 4, d)

    l_l1 = (1.0 - (s1 * tG[:, r1:r1 + 4, c1:c1 + 4, :]).sum(dim=-1)).mean()
    l_l2 = (1.0 - (s2 * tG[:, r2:r2 + 8, c2:c2 + 8, :]).sum(dim=-1)).mean()
    l_g = (1.0 - (sG * tG).sum(dim=-1)).mean()
    return 0.40 * l_l1 + 0.40 * l_l2 + 0.20 * l_g


def area_pooled_scale_coord_loss(
    stu_L1_toks: torch.Tensor,
    stu_L2_down_toks: torch.Tensor,
    stu_G_toks: torch.Tensor,
    tea_G_toks: torch.Tensor,
    num_prefix: int,
    r1: int,
    c1: int,
) -> torch.Tensor:
    """Area-pooled 14x14 -> 8x8 physical distillation for 0.875 um/px downsampled view (dense AdaLN signal)."""
    b, _, d = tea_G_toks.shape
    tG = F.normalize(tea_G_toks[:, num_prefix:].float(), dim=-1).view(b, 14, 14, d)
    sG = F.normalize(stu_G_toks[:, num_prefix:].float(), dim=-1).view(b, 14, 14, d)
    s2 = F.normalize(stu_L2_down_toks[:, num_prefix:].float(), dim=-1).view(b, 8, 8, d)
    s1 = F.normalize(stu_L1_toks[:, num_prefix:].float(), dim=-1).view(b, 4, 4, d)
    tG_8 = F.normalize(F.adaptive_avg_pool2d(tG.permute(0, 3, 1, 2), (8, 8)).permute(0, 2, 3, 1), dim=-1)

    l_l1 = (1.0 - (s1 * tG[:, r1:r1 + 4, c1:c1 + 4, :]).sum(dim=-1)).mean()
    l_l2 = (1.0 - (s2 * tG_8).sum(dim=-1)).mean()
    l_g = (1.0 - (sG * tG).sum(dim=-1)).mean()
    return 0.40 * l_l1 + 0.40 * l_l2 + 0.20 * l_g
