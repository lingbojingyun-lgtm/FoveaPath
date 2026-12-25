"""Standalone Cross-4-Organ 8 um Xenium / Visium HD Evaluator for FoveaPath (Table 2).

Zero hardcoded machine paths: accepts `--s47_dir`, `--patch_cache_dir`, `--ckpts`, and `--out_csv`.
Reproduces exact 4-fold spatial-group FWL Ridge CV across Lung_HD, Pancreas_HD, Lung_Xen5k, Breast_Xen.
"""

from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
from scipy import stats
import torch

from foveapath.model import extract_foveapath_embs, load_foveapath_checkpoint
from foveapath.morph6_utils import (
    StandaloneFWLRidge,
    StandaloneMorphFitter,
    align_morph_to_ref,
    col_pearson,
    compute_2x_spatial_context_features,
    fit_stain_ref,
    geom_metrics,
    project_within,
    spot_mean_cos,
)

ORGANS = ("Lung_HD", "Pancreas_HD", "Lung_Xen5k", "Breast_Xen")


def paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    d = d[np.isfinite(d)]
    if len(d) < 5 or np.allclose(d, 0.0):
        return 1.0
    return float(stats.wilcoxon(d, alternative="two-sided").pvalue)


def cv_4fold_fwl_predict(rec: dict, x_mat: np.ndarray, device: str = "cuda") -> tuple[np.ndarray, float]:
    folds = np.asarray(rec["roi_fold"], dtype=np.int32)
    morph = np.asarray(rec["morph_qc"], dtype=np.float32)
    y_full = np.asarray(rec["gene_expr"], dtype=np.float32)
    x64 = np.asarray(x_mat, dtype=np.float32)

    fold_r, fold_cos = [], []
    for te_f in range(4):
        tr_fs = [f for f in range(4) if f != te_f]
        tr_idx = [np.flatnonzero(folds == f) for f in tr_fs]
        te_idx = np.flatnonzero(folds == te_f)

        r4 = fit_stain_ref([morph[idx] for idx in tr_idx], 4)
        of = StandaloneMorphFitter(5, 6, seed=42).fit(
            np.vstack([align_morph_to_ref(morph[idx], r4, 4)[:, :6] for idx in tr_idx])
        )
        Z_tr = [of.transform_matrix(align_morph_to_ref(morph[idx], r4, 4)) for idx in tr_idx]
        Z_te = of.transform_matrix(align_morph_to_ref(morph[te_idx], r4, 4))

        mod = StandaloneFWLRidge().fit(
            [x64[idx] for idx in tr_idx],
            [y_full[idx] for idx in tr_idx],
            Z_tr,
            device=device,
        )
        yp = mod.predict(x64[te_idx])
        wt = project_within(y_full[te_idx], Z_te)
        wp = project_within(yp, Z_te)
        fold_r.append(col_pearson(wt, wp))
        fold_cos.append(spot_mean_cos(wt, wp))
    return np.mean(fold_r, axis=0), float(np.mean(fold_cos))


def main() -> None:
    ap = argparse.ArgumentParser(description="FoveaPath Cross-4-Organ 8um Xenium/HD Evaluator")
    ap.add_argument("--s47_dir", type=str, required=True, help="Directory holding {organ}_8um.npz benchmark metadata")
    ap.add_argument("--patch_cache_dir", type=str, required=True, help="Directory holding {organ}_8um_patches.npz (p112, pz)")
    ap.add_argument("--ckpts", nargs="+", required=True, help="label=path/to/checkpoint.pt")
    ap.add_argument("--organs", nargs="*", default=list(ORGANS))
    ap.add_argument("--out_csv", type=str, default="results/eval_crossorgan_repro.csv")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s47_dir = Path(args.s47_dir)
    patch_dir = Path(args.patch_cache_dir)
    ckpts = [tuple(s.split("=", 1)) for s in args.ckpts]

    rows = []
    for organ in args.organs:
        with np.load(s47_dir / f"{organ}_8um.npz", allow_pickle=True) as z:
            rec8 = {k: np.asarray(z[k]) for k in z.files}
        with np.load(patch_dir / f"{organ}_8um_patches.npz", allow_pickle=False) as zp:
            p112 = np.asarray(zp["p112"], dtype=np.uint8)
            pz = np.asarray(zp["pz"], dtype=np.uint8)
        p32 = p112[:, 80:144, 80:144, :].copy()
        coords8 = np.asarray(rec8["coords_um"], dtype=np.float32)

        morph = np.asarray(rec8["morph_qc"], dtype=np.float32)
        r4_all = fit_stain_ref([morph], 4)
        of_all = StandaloneMorphFitter(5, 6, seed=42).fit(align_morph_to_ref(morph, r4_all, 4)[:, :6])
        Z_all = of_all.transform_matrix(align_morph_to_ref(morph, r4_all, 4))

        ref_a_rw: dict[str, np.ndarray] = {}
        for lbl, ck_p in ckpts:
            t0 = time.time()
            branch, arm_mode = load_foveapath_checkpoint(ck_p, dev)
            pos32_slice = (5, 9, 5, 9) if arm_mode != "scratch_a" else None
            e112 = extract_foveapath_embs(branch, p112, dev, mpp_val=0.50, pos_slice=None)
            e224 = compute_2x_spatial_context_features(e112, coords8, radius_um=224.0)
            e32 = extract_foveapath_embs(branch, p32, dev, mpp_val=0.50, pos_slice=pos32_slice)
            ez = extract_foveapath_embs(branch, pz, dev, mpp_val=0.107, pos_slice=None)
            del branch
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

            g_full = geom_metrics(e112, Z_all)
            g_zoom = geom_metrics(ez, Z_all)
            for fm, xm in [
                ("Zoomed24_0107mpp", ez),
                ("Pos32_050mpp", e32),
                ("Full112_050mpp", e112),
                ("Full112_224_050mpp", np.hstack([e112, e224])),
            ]:
                rw, f_in = cv_4fold_fwl_predict(rec8, xm, device=dev.type)
                if lbl == "Scratch_A":
                    ref_a_rw[fm] = rw
                rows.append({
                    "organ": organ,
                    "model": lbl,
                    "feature_mode": fm,
                    "r_within_zopt": round(float(np.mean(rw)), 4),
                    "f_intra": round(f_in, 4),
                    "wilcoxon_p_vs_scratch_a": paired_wilcoxon(rw, ref_a_rw[fm]) if (fm in ref_a_rw and lbl != "Scratch_A") else np.nan,
                    "full112_erank": round(g_full["erank"], 1),
                    "full112_leak_pct": round(g_full["r2_zopt_pct"], 2),
                    "zoom24_erank": round(g_zoom["erank"], 1),
                    "zoom24_alpha": round(g_zoom["alpha_pl"], 3),
                    "zoom24_leak_pct": round(g_zoom["r2_zopt_pct"], 2),
                    "sec": round(time.time() - t0, 1),
                })

    out_p = Path(args.out_csv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_p, index=False)
    print(df.pivot_table(index="model", columns="feature_mode", values="r_within_zopt", aggfunc="mean").round(4))


if __name__ == "__main__":
    main()
