"""FoveaPath From-Scratch 22M ViT-S/16 Pretraining Entrypoint (Scratch-A / B1 / B2 / B3).

Reproduces all four compute-matched pretraining arms (12,000 steps, B=4x128=512, seed=42):
  - scratch_a:  Standard variable-scale RandomResizedCrop DINO/iBOT + InfoNCE baseline
  - scratch_b1: Constant 0.50 um/px exact pos_embed subgrid slicing + coord matching (w_spec=w_leak=0)
  - scratch_b2: B1 + 15%/85% Macro/Micro subspace decoupling + per-slide Gram Rényi-2 + 6D optical leak cap
  - scratch_b3: B2 + constant-0.50 dual global-view shift (192x192 + independent D4) +
                area-pooled 0.50<->0.875 um/px dense distillation + exact-odd bounded AdaLN(log mpp)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from foveapath.dataset import SingleSlideH5IterableDataset
from foveapath.losses import (
    PairedFIFOQueue,
    apply_beer_lambert_od_jitter,
    apply_dihedral_d4,
    area_pooled_scale_coord_loss,
    batched_random_resized_crop,
    coord_subgrid_patch_loss_vit16,
    curriculum_geom_weight,
    dino_center_sharpen,
    koleo_loss,
    normalize_imagenet_gpu,
    sample_small_block_masks,
    single_slide_gram_renyi2_hinge,
    split_macro_micro_768,
    strong_pathology_photo_aug,
    within_and_cross_infonce,
    within_slide_leak_hinge,
)
from foveapath.model import ViTS16ScratchBranch
from foveapath.morph6_utils import (
    StandaloneMorphFitter,
    align_morph_to_ref,
    fit_stain_ref,
    geom_metrics,
)


def load_p1crc_probe_bundle(eval_dir: Path | None, n_sub: int = 1024) -> dict[str, np.ndarray] | None:
    if eval_dir is None:
        return None
    cm_p = next(
        (p for p in (eval_dir / "vhd_constmag_050mpp" / "P1CRC_8um_constmag050_patches.npz",) if p.exists()),
        None,
    )
    sl_p = next(
        (p for p in (eval_dir / "visium_hd_multires" / "P1CRC_8um.npz",) if p.exists()),
        None,
    )
    if cm_p is None or sl_p is None:
        return None
    with np.load(sl_p, allow_pickle=False) as zs:
        morph = np.asarray(zs["morph_qc"], dtype=np.float32)
    rng = np.random.default_rng(123)
    idx = np.sort(rng.choice(len(morph), size=min(n_sub, len(morph)), replace=False))
    with np.load(cm_p, allow_pickle=False) as zc:
        p_full = np.asarray(zc["patches_full112"][idx], dtype=np.uint8)
    p_c48 = p_full[:, 88:136, 88:136, :]
    resamp = getattr(Image, "Resampling", Image).BILINEAR
    p_zoom = np.stack([np.asarray(Image.fromarray(im).resize((224, 224), resamp), dtype=np.uint8) for im in p_c48])
    ref4 = fit_stain_ref([morph], 4)
    m_al = align_morph_to_ref(morph, ref4, 4)
    of = StandaloneMorphFitter(5, 6, seed=42).fit(m_al[:, :6])
    z5 = of.transform_matrix(m_al)[idx]
    return {"full112": p_full, "zoom24": p_zoom, "z5": z5}


@torch.no_grad()
def run_p1crc_probe(teacher: ViTS16ScratchBranch, bundle: dict[str, np.ndarray], device: torch.device) -> dict[str, float]:
    teacher.eval()
    res: dict[str, float] = {}
    for key, mpp_val in (("full112", 0.50), ("zoom24", 0.107)):
        arr = bundle[key]
        embs = []
        for st in range(0, len(arr), 128):
            xb = torch.from_numpy(arr[st:st + 128]).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
            xb = normalize_imagenet_gpu(xb)
            lm = torch.full((len(xb), 1), math.log(mpp_val), device=device, dtype=torch.float32) if teacher.adaln_mpp is not None else None
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                toks = teacher.forward_tokens(xb, patch_mask=None, log_mpp=lm)
                embs.append(teacher.pool_768(toks).float().cpu().numpy())
        gm = geom_metrics(np.vstack(embs), bundle["z5"])
        res[f"{key}_erank"] = round(gm["erank"], 1)
        res[f"{key}_r2cov"] = round(gm["renyi2"], 1)
        res[f"{key}_alpha"] = round(gm["alpha_pl"], 3)
        res[f"{key}_leak_pct"] = round(gm["r2_zopt_pct"], 2)
    return res


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="FoveaPath From-Scratch 22M ViT-S/16 Pretraining")
    ap.add_argument("--mode", type=str, required=True, choices=["scratch_a", "scratch_b1", "scratch_b2", "scratch_b3"])
    ap.add_argument("--index_npz", type=str, required=True, help="Path to scratch_train_index.npz")
    ap.add_argument("--out_dir", type=str, required=True, help="Output directory for checkpoints and logs")
    ap.add_argument("--eval_dir", type=str, default="", help="Optional eval dir for live P1CRC probe")
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--slides_per_batch", type=int, default=4)
    ap.add_argument("--spots_per_slide", type=int, default=128)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min_lr", type=float, default=1e-6)
    ap.add_argument("--wd_start", type=float, default=0.04)
    ap.add_argument("--wd_end", type=float, default=0.20)
    ap.add_argument("--ema_start", type=float, default=0.992)
    ap.add_argument("--ema_end", type=float, default=0.9992)
    ap.add_argument("--n_prototypes", type=int, default=2048)
    ap.add_argument("--mask_ratio", type=float, default=0.45)
    ap.add_argument("--macro_frac", type=float, default=0.15)
    ap.add_argument("--r2_min_slide", type=float, default=40.0)
    ap.add_argument("--tau_leak", type=float, default=0.025)
    ap.add_argument("--w_coord", type=float, default=0.50)
    ap.add_argument("--w_spec", type=float, default=0.25)
    ap.add_argument("--w_leak", type=float, default=2.50)
    ap.add_argument("--w_koleo", type=float, default=0.15)
    ap.add_argument("--geom_start_frac", type=float, default=0.20)
    ap.add_argument("--geom_full_frac", type=float, default=0.35)
    ap.add_argument("--queue_size", type=int, default=1024)
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--log_every", type=int, default=250)
    ap.add_argument("--val_every", type=int, default=3000)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    use_adaln = args.mode == "scratch_b3"
    student = ViTS16ScratchBranch(n_prototypes=args.n_prototypes, use_adaln_mpp=use_adaln, grad_ckpt=args.grad_ckpt).to(dev)
    teacher = copy.deepcopy(student).to(dev)
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()

    decay_p, nodecay_p = [], []
    for n, p in student.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or n.endswith(".bias") or "norm" in n or "token" in n or "pos_embed" in n:
            nodecay_p.append(p)
        else:
            decay_p.append(p)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_p, "lr": args.lr, "weight_decay": args.wd_start},
            {"params": nodecay_p, "lr": args.lr, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        fused=(dev.type == "cuda"),
    )

    start_step = 0
    history: list[dict] = []
    if args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        student.load_state_dict(ck["student"])
        teacher.load_state_dict(ck["teacher"])
        optimizer.load_state_dict(ck["optimizer"])
        start_step = int(ck["step"])
        history = list(ck.get("history", []))
        print(f"[Resume] Loaded {args.resume} at step {start_step}", flush=True)

    student_fwd = torch.compile(student) if (args.compile and dev.type == "cuda") else student
    teacher_fwd = torch.compile(teacher) if (args.compile and dev.type == "cuda") else teacher

    ds = SingleSlideH5IterableDataset(
        args.index_npz,
        spots_per_slide=args.spots_per_slide,
        slides_per_batch=args.slides_per_batch,
        steps_total=args.steps,
        seed=args.seed,
    )
    dl_kw: dict = {"batch_size": None, "num_workers": args.num_workers, "pin_memory": (dev.type == "cuda")}
    if args.num_workers > 0:
        dl_kw["persistent_workers"] = True
        dl_kw["prefetch_factor"] = 4
    loader_iter = iter(DataLoader(ds, **dl_kw))

    d_micro = 768 - 2 * int(round(384 * args.macro_frac))
    q_G = PairedFIFOQueue(args.queue_size, d_micro, 6, dev)
    q_L2 = PairedFIFOQueue(args.queue_size, d_micro, 6, dev)
    q_L1 = PairedFIFOQueue(args.queue_size, d_micro, 6, dev)
    center_cls = torch.zeros((1, args.n_prototypes), device=dev, dtype=torch.float32)
    center_patch = torch.zeros((1, args.n_prototypes), device=dev, dtype=torch.float32)

    probe_bundle = load_p1crc_probe_bundle(Path(args.eval_dir) if args.eval_dir else None, n_sub=1024)
    warmup_steps = max(1, int(round(0.10 * args.steps)))
    freeze_ll_steps = min(400, warmup_steps)
    t_start = time.time()
    t_log = time.time()
    acc = {k: 0.0 for k in ("tot", "nce", "dino", "ibot", "coord", "spec", "leak", "r2", "lk", "n")}

    for step in range(start_step + 1, args.steps + 1):
        if step <= warmup_steps:
            lr_now = args.lr * (step / float(warmup_steps))
        else:
            prog = (step - warmup_steps) / float(max(1, args.steps - warmup_steps))
            lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
        prog_all = step / float(max(1, args.steps))
        wd_now = args.wd_end - 0.5 * (args.wd_end - args.wd_start) * (1.0 + math.cos(math.pi * prog_all))
        ema_m = args.ema_end - 0.5 * (args.ema_end - args.ema_start) * (1.0 + math.cos(math.pi * prog_all))
        t_temp = 0.025 + 0.010 * min(1.0, max(0.0, (step - 0.25 * args.steps) / max(1.0, 0.35 * args.steps)))
        geom_scale = curriculum_geom_weight(step, args.steps, args.geom_start_frac, args.geom_full_frac)

        optimizer.param_groups[0]["lr"] = lr_now
        optimizer.param_groups[1]["lr"] = lr_now
        optimizer.param_groups[0]["weight_decay"] = wd_now

        imgs_u8, m6_np, n_spb = next(loader_iter)
        n_spb = int(n_spb)
        x_raw = torch.as_tensor(imgs_u8).to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        m6 = torch.as_tensor(m6_np).to(dev, non_blocking=True).float()
        B = x_raw.shape[0]
        M_slide = B // max(n_spb, 1)
        m6_v = m6.view(n_spb, M_slide, 6)
        m6_sc = ((m6_v - m6_v.mean(dim=1, keepdim=True)) / (m6_v.std(dim=1, keepdim=True) + 1e-5)).reshape(B, 6)

        optimizer.zero_grad(set_to_none=True)
        student.train()

        if args.mode == "scratch_a":
            x_t_d4, _, _, _ = apply_dihedral_d4(batched_random_resized_crop(x_raw, 224, 0.40, 1.0))
            x_g_d4, _, _, _ = apply_dihedral_d4(batched_random_resized_crop(x_raw, 224, 0.40, 1.0))
            x_2_d4, _, _, _ = apply_dihedral_d4(batched_random_resized_crop(x_raw, 128, 0.15, 0.45))
            x_1_d4, _, _, _ = apply_dihedral_d4(batched_random_resized_crop(x_raw, 64, 0.08, 0.25))
            x_t_g = normalize_imagenet_gpu(strong_pathology_photo_aug(x_t_d4, 0.30, p_gray=0.20, p_blur=0.30))
            x_t_ibot = normalize_imagenet_gpu(apply_beer_lambert_od_jitter(x_g_d4, 0.15))
            x_s_g = normalize_imagenet_gpu(strong_pathology_photo_aug(x_g_d4, 0.35, p_gray=0.25, p_blur=0.40))
            x_s_2 = normalize_imagenet_gpu(strong_pathology_photo_aug(x_2_d4, 0.35, p_gray=0.25, p_blur=0.40))
            x_s_1 = normalize_imagenet_gpu(strong_pathology_photo_aug(x_1_d4, 0.35, p_gray=0.25, p_blur=0.40))
            lm_g = lm_2 = lm_1 = None
            pe_ov_tg = pe_ov_2 = pe_ov_1 = None
            r2, c2, r1, c1 = 3, 3, 5, 5
        else:
            x_d4, _, _, _ = apply_dihedral_d4(x_raw)
            if args.mode == "scratch_b3":
                x_d4_t, _, _, _ = apply_dihedral_d4(x_raw)
                rt = int(torch.randint(0, 3, (1,)).item())
                ct = int(torch.randint(0, 3, (1,)).item())
                x_tg_crop = x_d4_t[:, :, 16 * rt:16 * (rt + 12), 16 * ct:16 * (ct + 12)].contiguous()
                x_t_g = normalize_imagenet_gpu(strong_pathology_photo_aug(x_tg_crop, 0.30, p_gray=0.20, p_blur=0.30))
                pe_ov_tg = teacher.slice_pos_embed_subgrid(rt, rt + 12, ct, ct + 12)
            else:
                x_t_g = normalize_imagenet_gpu(strong_pathology_photo_aug(x_d4, 0.30, p_gray=0.20, p_blur=0.30))
                pe_ov_tg = None
            x_t_ibot = normalize_imagenet_gpu(apply_beer_lambert_od_jitter(x_d4, 0.15))
            x_s_g = normalize_imagenet_gpu(strong_pathology_photo_aug(x_d4, 0.35, p_gray=0.25, p_blur=0.40))

            r2 = int(torch.randint(0, 7, (1,)).item())
            c2 = int(torch.randint(0, 7, (1,)).item())
            r1 = int(torch.randint(0, 11, (1,)).item())
            c1 = int(torch.randint(0, 11, (1,)).item())
            x_1_crop = x_d4[:, :, 16 * r1:16 * (r1 + 4), 16 * c1:16 * (c1 + 4)].contiguous()
            x_s_1 = normalize_imagenet_gpu(strong_pathology_photo_aug(x_1_crop, 0.35, p_gray=0.25, p_blur=0.40))
            pe_ov_1 = student.slice_pos_embed_subgrid(r1, r1 + 4, c1, c1 + 4)

            if args.mode == "scratch_b3" and (step % 2 == 0):
                x_2_down = F.interpolate(x_d4, size=(128, 128), mode="bilinear", align_corners=False)
                x_s_2 = normalize_imagenet_gpu(strong_pathology_photo_aug(x_2_down, 0.35, p_gray=0.25, p_blur=0.40))
                pe_ov_2 = None
                lm_g = torch.full((B, 1), math.log(0.50), device=dev)
                lm_2 = torch.full((B, 1), math.log(112.0 / 128.0), device=dev)
                lm_1 = torch.full((B, 1), math.log(0.50), device=dev)
            else:
                x_2_crop = x_d4[:, :, 16 * r2:16 * (r2 + 8), 16 * c2:16 * (c2 + 8)].contiguous()
                x_s_2 = normalize_imagenet_gpu(strong_pathology_photo_aug(x_2_crop, 0.35, p_gray=0.25, p_blur=0.40))
                pe_ov_2 = student.slice_pos_embed_subgrid(r2, r2 + 8, c2, c2 + 8)
                lm_g = torch.full((B, 1), math.log(0.50), device=dev) if use_adaln else None
                lm_2 = lm_g
                lm_1 = lm_g

        patch_mask = sample_small_block_masks(B, grid_size=14, mask_ratio=args.mask_ratio, device=dev)

        with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            tea_toks_G = teacher_fwd(x_t_g, patch_mask=None, log_mpp=lm_g, pos_embed_override=pe_ov_tg)
            tea_toks_ibot = teacher_fwd(x_t_ibot, patch_mask=None, log_mpp=lm_g, pos_embed_override=None)
            tea_nce_k = teacher.nce_head(tea_toks_G[:, 0])
            tea_cls_logits = teacher.cls_head(tea_toks_G[:, 0])
            m_flat = patch_mask.reshape(-1)
            tea_patch_logits_m = teacher.patch_head(
                tea_toks_ibot[:, teacher.num_prefix_tokens:].reshape(-1, teacher.embed_dim)[m_flat]
            )
            q_cls = dino_center_sharpen(tea_cls_logits, center_cls, temp=t_temp)
            q_patch_m = dino_center_sharpen(tea_patch_logits_m, center_patch, temp=t_temp)

        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            stu_toks_G = student_fwd(x_s_g, patch_mask=patch_mask, log_mpp=lm_g, pos_embed_override=None)
            stu_toks_L2 = student_fwd(x_s_2, patch_mask=None, log_mpp=lm_2, pos_embed_override=pe_ov_2)
            stu_toks_L1 = student_fwd(x_s_1, patch_mask=None, log_mpp=lm_1, pos_embed_override=pe_ov_1)

            sq_G, sq_2, sq_1 = student.nce_head(stu_toks_G[:, 0]), student.nce_head(stu_toks_L2[:, 0]), student.nce_head(stu_toks_L1[:, 0])
            s_cls_G, s_cls_2, s_cls_1 = student.cls_head(stu_toks_G[:, 0]), student.cls_head(stu_toks_L2[:, 0]), student.cls_head(stu_toks_L1[:, 0])
            s_patch_m = student.patch_head(stu_toks_G[:, student.num_prefix_tokens:].reshape(-1, student.embed_dim)[m_flat])

        s_temp = 0.07
        loss_nce = (
            within_and_cross_infonce(sq_G, tea_nce_k, n_spb, tau=0.10)
            + within_and_cross_infonce(sq_2, tea_nce_k, n_spb, tau=0.10)
            + within_and_cross_infonce(sq_1, tea_nce_k, n_spb, tau=0.10)
        ) / 3.0
        loss_dino = (
            -(q_cls * F.log_softmax(s_cls_G.float() / s_temp, dim=-1)).sum(dim=-1).mean()
            - (q_cls * F.log_softmax(s_cls_2.float() / s_temp, dim=-1)).sum(dim=-1).mean()
            - (q_cls * F.log_softmax(s_cls_1.float() / s_temp, dim=-1)).sum(dim=-1).mean()
        ) / 3.0
        loss_ibot = -(q_patch_m * F.log_softmax(s_patch_m.float() / s_temp, dim=-1)).sum(dim=-1).mean()

        if args.mode == "scratch_a":
            loss_coord = torch.tensor(0.0, device=dev)
            loss_koleo = koleo_loss(stu_toks_G[:, 0])
            loss_spec = torch.tensor(0.0, device=dev)
            loss_leak = torch.tensor(0.0, device=dev)
            r2_val, lk_val = 0.0, 0.0
        else:
            if args.mode == "scratch_b3" and (step % 2 == 0):
                loss_coord = area_pooled_scale_coord_loss(
                    stu_toks_L1, stu_toks_L2, stu_toks_G, tea_toks_ibot,
                    num_prefix=student.num_prefix_tokens, r1=r1, c1=c1,
                )
            else:
                loss_coord = coord_subgrid_patch_loss_vit16(
                    stu_toks_L1, stu_toks_L2, stu_toks_G, tea_toks_ibot,
                    num_prefix=student.num_prefix_tokens, r2=r2, c2=c2, r1=r1, c1=c1,
                )

            if args.mode == "scratch_b1":
                loss_koleo = koleo_loss(stu_toks_G[:, 0])
                loss_spec = torch.tensor(0.0, device=dev)
                loss_leak = torch.tensor(0.0, device=dev)
                r2_val, lk_val = 0.0, 0.0
            else:
                mac_G, mic_G = split_macro_micro_768(student.pool_768(stu_toks_G).float(), args.macro_frac)
                _, mic_2 = split_macro_micro_768(student.pool_768(stu_toks_L2).float(), args.macro_frac)
                _, mic_1 = split_macro_micro_768(student.pool_768(stu_toks_L1).float(), args.macro_frac)
                loss_koleo = koleo_loss(stu_toks_G[:, 0]) if geom_scale == 0.0 else koleo_loss(mac_G)

                d_mic = mic_G.shape[-1]
                sc_G_3d = mic_G.view(n_spb, M_slide, d_mic)
                sc_2_3d = mic_2.view(n_spb, M_slide, d_mic)
                sc_1_3d = mic_1.view(n_spb, M_slide, d_mic)
                sc_G_3d = sc_G_3d - sc_G_3d.mean(dim=1, keepdim=True)
                sc_2_3d = sc_2_3d - sc_2_3d.mean(dim=1, keepdim=True)
                sc_1_3d = sc_1_3d - sc_1_3d.mean(dim=1, keepdim=True)
                sc_G, sc_2, sc_1 = sc_G_3d.reshape(B, d_mic), sc_2_3d.reshape(B, d_mic), sc_1_3d.reshape(B, d_mic)

                if geom_scale > 0.0:
                    ls_acc = torch.tensor(0.0, device=dev)
                    r2_acc = 0.0
                    for si_b in range(n_spb):
                        ls_g, r2_g = single_slide_gram_renyi2_hinge(sc_G_3d[si_b], r2_min=args.r2_min_slide)
                        ls_2, r2_2 = single_slide_gram_renyi2_hinge(sc_2_3d[si_b], r2_min=args.r2_min_slide)
                        ls_1, r2_1 = single_slide_gram_renyi2_hinge(sc_1_3d[si_b], r2_min=args.r2_min_slide)
                        ls_acc = ls_acc + (ls_g + ls_2 + ls_1) / (3.0 * n_spb)
                        r2_acc += (r2_g + r2_2 + r2_1) / (3.0 * n_spb)
                    loss_spec = ls_acc
                    ll_G, lk_G = within_slide_leak_hinge(sc_G, m6_sc, q_G, tau_leak=args.tau_leak)
                    ll_2, lk_2 = within_slide_leak_hinge(sc_2, m6_sc, q_L2, tau_leak=args.tau_leak)
                    ll_1, lk_1 = within_slide_leak_hinge(sc_1, m6_sc, q_L1, tau_leak=args.tau_leak)
                    loss_leak = (ll_G + ll_2 + ll_1) / 3.0
                    r2_val, lk_val = r2_acc, (lk_G + lk_2 + lk_1) / 3.0
                else:
                    loss_spec = torch.tensor(0.0, device=dev)
                    loss_leak = torch.tensor(0.0, device=dev)
                    r2_val, lk_val = 0.0, 0.0

                q_G.enqueue(sc_G, m6_sc)
                q_L2.enqueue(sc_2, m6_sc)
                q_L1.enqueue(sc_1, m6_sc)

        loss = (
            loss_nce
            + 0.50 * loss_dino
            + 0.50 * loss_ibot
            + args.w_koleo * loss_koleo
            + args.w_coord * loss_coord
            + (geom_scale * args.w_spec) * loss_spec
            + (geom_scale * args.w_leak) * loss_leak
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")

        loss.backward()
        if step <= freeze_ll_steps:
            student.cls_head.last_layer.weight.grad = None
            student.patch_head.last_layer.weight.grad = None
        gnorm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=3.0).item())
        optimizer.step()

        with torch.no_grad():
            for p_t, p_s in zip(teacher.parameters(), student.parameters()):
                p_t.data.mul_(ema_m).add_(p_s.data, alpha=1.0 - ema_m)

        for k, v in (("tot", loss), ("nce", loss_nce), ("dino", loss_dino), ("ibot", loss_ibot), ("coord", loss_coord), ("spec", loss_spec), ("leak", loss_leak)):
            acc[k] += float(v.item())
        acc["r2"] += float(r2_val)
        acc["lk"] += float(lk_val)
        acc["n"] += 1

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            n = max(1, acc["n"])
            sps = n / max(time.time() - t_log, 1e-4)
            print(
                f"Step {step:5d}/{args.steps} | lr={lr_now:.2e} gW={geom_scale:.2f} | "
                f"loss={acc['tot']/n:.4f} (nce={acc['nce']/n:.3f} dino={acc['dino']/n:.2f} ibot={acc['ibot']/n:.2f} "
                f"coord={acc['coord']/n:.3f} spec={acc['spec']/n:.3f} leak={acc['leak']/n:.3f}) | "
                f"r2={acc['r2']/n:.1f} lk={acc['lk']/n*100:.1f}% | gnorm={gnorm:.2f} | {sps:.2f} it/s",
                flush=True,
            )
            acc = {k: 0.0 for k in acc}
            t_log = time.time()

        if step % args.val_every == 0 or step == args.steps:
            rec_val: dict = {"step": step, "elapsed_s": round(time.time() - t_start, 1)}
            if probe_bundle is not None:
                gv = run_p1crc_probe(teacher, probe_bundle, dev)
                rec_val.update(gv)
                print(f"[Step {step:5d} P1CRC VAL] {gv}", flush=True)
            history.append(rec_val)
            ck_name = "final.pt" if step == args.steps else f"step_{step:06d}.pt"
            torch.save(
                {
                    "step": step,
                    "mode": args.mode,
                    "use_adaln_mpp": use_adaln,
                    "teacher_vit": teacher.vit.state_dict(),
                    "teacher_adaln": teacher.adaln_mpp.state_dict() if teacher.adaln_mpp is not None else None,
                    "history": history,
                    "args": vars(args),
                },
                out_dir / ck_name,
            )
            (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    print(f"[FoveaPath] Finished {args.mode} in {(time.time()-t_start)/60.0:.2f} min -> {out_dir / 'final.pt'}", flush=True)


if __name__ == "__main__":
    main()
