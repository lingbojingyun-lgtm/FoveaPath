"""10-line Quickstart Inference Demo for FoveaPath (22M ViT-S/16 + Emergent Foveal Attention + AdaLN-mpp).

Usage:
    python examples/quickstart_inference.py \
        --ckpt release_weights/foveapath_vits16_scratch_b3.pt \
        --image path/to/patch_224x224.png \
        --mpp 0.50
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from PIL import Image
import torch

from foveapath import load_foveapath_checkpoint, normalize_imagenet_gpu


def main() -> None:
    ap = argparse.ArgumentParser(description="FoveaPath Quickstart Inference + Foveal Attention Map")
    ap.add_argument("--ckpt", type=str, required=True, help="Path to foveapath_vits16_scratch_b3.pt")
    ap.add_argument("--image", type=str, default="", help="Optional 224x224 H&E patch (uses synthetic tensor if omitted)")
    ap.add_argument("--mpp", type=float, default=0.50, help="Physical resolution in um/px (e.g. 0.50 native, 0.35 OOD sweet-spot)")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, mode = load_foveapath_checkpoint(args.ckpt, device=dev)

    if args.image:
        img = np.asarray(Image.open(args.image).convert("RGB").resize((224, 224)), dtype=np.uint8)
        x = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float().to(dev) / 255.0
    else:
        x = torch.rand(1, 3, 224, 224, device=dev)

    x_norm = normalize_imagenet_gpu(x)
    log_mpp = torch.tensor([[math.log(args.mpp)]], device=dev) if model.adaln_mpp is not None else None
    emb_768, attn_14x14 = model.extract_cls_attention_map(x_norm, log_mpp=log_mpp)

    am = attn_14x14[0].cpu().numpy()
    ctr4_share = float(am[5:9, 5:9].sum() / (am.sum() + 1e-8) * 100.0)
    print(f"Loaded mode={mode} | mpp={args.mpp} um/px | emb_768 shape={tuple(emb_768.shape)}")
    print(f"[CLS] -> 14x14 Foveal Attention | Center 4x4 (32x32 um) share = {ctr4_share:.1f}% (uniform = 8.2%)")


if __name__ == "__main__":
    main()
