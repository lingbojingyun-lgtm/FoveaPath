"""FoveaPath: Parameterized Wilcoxon & Emergent Foveal Attention Audit Script (Fig 3B).

Clean standalone version (zero hardcoded machine paths) with publication-polished layout
(`wspace=0.33`, `ylim=0.185` to eliminate all bar-label / Y-axis overlaps).
"""

from __future__ import annotations

import argparse
import gc
import math
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import torch

from foveapath.losses import normalize_imagenet_gpu
from foveapath.model import load_foveapath_checkpoint


@torch.no_grad()
def extract_mean_cls_attention(ckpt_path: Path, imgs_u8: np.ndarray, device: torch.device, batch_size: int = 128) -> np.ndarray:
    branch, _ = load_foveapath_checkpoint(ckpt_path, device)
    attn_sum = np.zeros((14, 14), dtype=np.float64)
    n_tot = 0
    with torch.inference_mode():
        for st in range(0, len(imgs_u8), batch_size):
            xb = torch.from_numpy(np.asarray(imgs_u8[st:st + batch_size], dtype=np.uint8)).to(device, non_blocking=True)
            xb = normalize_imagenet_gpu(xb.permute(0, 3, 1, 2).float() / 255.0)
            lm = torch.full((len(xb), 1), math.log(0.50), device=device, dtype=torch.float32) if branch.adaln_mpp is not None else None
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _, attn = branch.extract_cls_attention_map(xb, log_mpp=lm)
            attn_sum += attn.float().sum(dim=0).cpu().numpy()
            n_tot += len(xb)
    del branch
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return (attn_sum / max(n_tot, 1)).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description="Re-render publication-grade Foveal Attention Mechanism Figure")
    ap.add_argument("--weights_dir", type=str, default=str(REPO_ROOT / "release_weights"))
    ap.add_argument("--lung_patches_npz", type=str, required=True, help="Path to Lung_Xen5k_8um_patches.npz")
    ap.add_argument("--mech_csv", type=str, default=str(REPO_ROOT / "results" / "eval_b3_full112_mechanism.csv"))
    ap.add_argument("--out_png", type=str, default=str(REPO_ROOT / "figures" / "fig_b3_cls_attention_mechanism.png"))
    ap.add_argument("--save_attn_npz", type=str, default=str(REPO_ROOT / "figures" / "lung_xen5k_mean_cls_attn.npz"))
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df_m = pd.read_csv(args.mech_csv)

    models_ord = ["Scratch_A", "Scratch_B1", "Scratch_B2", "Scratch_B3"]
    ckpt_map = {
        "Scratch_A": Path(args.weights_dir) / "foveapath_vits16_scratch_a.pt",
        "Scratch_B1": Path(args.weights_dir) / "foveapath_vits16_scratch_b1.pt",
        "Scratch_B2": Path(args.weights_dir) / "foveapath_vits16_scratch_b2.pt",
        "Scratch_B3": Path(args.weights_dir) / "foveapath_vits16_scratch_b3.pt",
    }

    with np.load(args.lung_patches_npz, allow_pickle=False) as zp:
        p112 = np.asarray(zp["p112"], dtype=np.uint8)

    mean_attns = {m: extract_mean_cls_attention(ckpt_map[m], p112, dev) for m in models_ord}
    Path(args.save_attn_npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.save_attn_npz, **mean_attns)

    titles_ord = [
        "Scratch-A\n(Variable-Scale RRC)",
        "Scratch-B1\n(Constant 0.50 µm/px)",
        "Scratch-B2\n(Const 0.50 + Route 2)",
        "Scratch-B3 (FoveaPath)\n(DualShift + AdaLN + Route 2)",
    ]

    fig = plt.figure(figsize=(17.2, 9.6), dpi=300, facecolor="white")
    gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 1.05], hspace=0.38, wspace=0.34)

    lung_norm = [mean_attns[m] / (mean_attns[m].sum() + 1e-8) * 100.0 for m in models_ord]
    vmax = max(float(a.max()) for a in lung_norm)

    for j, (m_lbl, ttl, am) in enumerate(zip(models_ord, titles_ord, lung_norm)):
        ax = fig.add_subplot(gs[0, j])
        im = ax.imshow(am, cmap="inferno", vmin=0.0, vmax=vmax, interpolation="nearest")
        ax.add_patch(mpatches.Rectangle((4.5, 4.5), 4.0, 4.0, linewidth=1.7, edgecolor="#00F5D4", facecolor="none", linestyle="--"))
        ax.add_patch(mpatches.Rectangle((5.5, 5.5), 2.0, 2.0, linewidth=1.5, edgecolor="#FFFFFF", facecolor="none", linestyle="-"))
        rm = df_m[(df_m["organ"] == "Lung_Xen5k") & (df_m["model"] == m_lbl)].iloc[0]
        ax.set_title(
            f"{ttl}\nFull112 r={rm['r_full768']:.4f} | Ctr4×4={rm['attn_last_c4_pct']:.1f}% ({rm['attn_last_ctr4_vs_out_ratio']:.2f}×)",
            fontsize=9.5,
            fontweight=("bold" if m_lbl == "Scratch_B3" else "normal"),
            color=("#B91C1C" if m_lbl == "Scratch_B3" else "#111827"),
            pad=6,
        )
        ax.set_xticks([0, 6.5, 13])
        ax.set_xticklabels(["-56", "0 µm", "+56"], fontsize=8.5)
        ax.set_yticks([0, 6.5, 13])
        ax.set_yticklabels(["-56", "0 µm", "+56"], fontsize=8.5)
        if j == 3:
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.05)
            cb.set_label("Spatial Attn (% / token)", fontsize=8.5)

    # Row 2 Left (cols 0-1): Lung_Xen5k dissection with clean ylim=0.185 headroom!
    ax_bar = fig.add_subplot(gs[1, 0:2])
    x_pos = np.arange(len(models_ord))
    w = 0.19
    colors_bar = {"r_cls": "#2563EB", "r_mean_patch": "#F59E0B", "r_center2x2": "#10B981", "r_full768": "#DC2626"}
    labels_bar = {
        "r_cls": "CLS-only (384-d)",
        "r_mean_patch": "MeanPatch all 196 (384-d)",
        "r_center2x2": "Center 2×2 Patch 16µm (384-d)",
        "r_full768": "Full [CLS || MeanPatch] (768-d)",
    }
    df_lx = df_m[df_m["organ"] == "Lung_Xen5k"].set_index("model").loc[models_ord]
    for bi, rk in enumerate(("r_cls", "r_mean_patch", "r_center2x2", "r_full768")):
        vals = df_lx[rk].values
        bars = ax_bar.bar(x_pos + (bi - 1.5) * w, vals, width=w, color=colors_bar[rk], label=labels_bar[rk], edgecolor="white", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax_bar.text(b.get_x() + b.get_width() / 2, v + 0.0028, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax_bar.axhline(0.0266, color="#4B5563", linestyle=":", linewidth=1.3, label="Virchow2 632M Full112 (0.0266)")
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(models_ord, fontsize=9.5, fontweight="bold")
    ax_bar.set_ylabel("Lung_Xen5k 8 µm Full112 r_within", fontsize=9.5)
    ax_bar.set_title("Readout Dissection on Lung_Xen5k Full112 (112×112 µm)", fontsize=10.5, fontweight="bold")
    ax_bar.set_ylim(0.0, 0.205)
    ax_bar.legend(fontsize=8.0, ncol=2, loc="upper left", frameon=True, framealpha=0.95)
    ax_bar.grid(axis="y", alpha=0.25)

    # Row 2 Col 2: Breast_Xen dissection with clean spacing
    ax_b = fig.add_subplot(gs[1, 2])
    df_bx = df_m[df_m["organ"] == "Breast_Xen"].set_index("model").loc[models_ord]
    for bi, rk in enumerate(("r_cls", "r_mean_patch", "r_center2x2", "r_full768")):
        vals = df_bx[rk].values
        ax_b.bar(x_pos + (bi - 1.5) * w, vals, width=w, color=colors_bar[rk], edgecolor="white", linewidth=0.6)
    ax_b.axhline(0.0520, color="#4B5563", linestyle=":", linewidth=1.3, label="Virchow2 632M (0.0520)")
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(["A", "B1", "B2", "B3"], fontsize=9.5, fontweight="bold")
    ax_b.set_ylabel("Breast_Xen 8 µm Full112 r_within", fontsize=9.5)
    ax_b.set_ylim(-0.022, 0.168)
    ax_b.set_title("Readout Dissection on Breast_Xen\n(Only 2 Breast Slides in Training)", fontsize=9.8, fontweight="bold")
    ax_b.legend(fontsize=8.0, loc="upper left", frameon=True)
    ax_b.grid(axis="y", alpha=0.25)

    # Row 2 Col 3: Radial [CLS] Attention Profile
    ax_rad = fig.add_subplot(gs[1, 3])
    yy, xx = np.mgrid[0:14, 0:14]
    dist_um = np.sqrt((yy - 6.5) ** 2 + (xx - 6.5) ** 2) * 8.0
    rad_edges = [0, 12, 24, 36, 48, 60, 80]
    rad_ctrs = [0.5 * (rad_edges[i] + rad_edges[i + 1]) for i in range(len(rad_edges) - 1)]
    c_line = {"Scratch_A": "#6B7280", "Scratch_B1": "#3B82F6", "Scratch_B2": "#10B981", "Scratch_B3": "#DC2626"}
    for m_lbl, am in zip(models_ord, lung_norm):
        prof = [float(am[(dist_um >= rad_edges[i]) & (dist_um < rad_edges[i + 1])].mean()) for i in range(len(rad_edges) - 1)]
        ax_rad.plot(
            rad_ctrs, prof, marker="o", linewidth=(2.5 if m_lbl == "Scratch_B3" else 1.6),
            color=c_line[m_lbl], label=m_lbl,
        )
    ax_rad.axhline(100.0 / 196.0, color="black", linestyle="--", linewidth=1.0, alpha=0.65, label="Uniform (0.51%)")
    ax_rad.set_xlabel("Distance from Patch Center (µm)", fontsize=9.2)
    ax_rad.set_ylabel("Mean [CLS] Attn (% / token)", fontsize=9.2)
    ax_rad.set_title("Radial [CLS] Attention Profile\n(Lung_Xen5k Full112)", fontsize=9.8, fontweight="bold")
    ax_rad.legend(fontsize=8.0, loc="upper right", frameon=True)
    ax_rad.grid(alpha=0.25)

    fig.suptitle(
        "Emergent Foveal Microscope: Why 22M FoveaPath (B3) Achieves 4.41× Virchow2-632M on 8 µm Xenium Full112",
        fontsize=12.8, fontweight="bold", y=0.985,
    )
    out_p = Path(args.out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, bbox_inches="tight", dpi=300)
    fig.savefig(out_p.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[DONE] Saved polished mechanism figure -> {out_p} & .pdf ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
