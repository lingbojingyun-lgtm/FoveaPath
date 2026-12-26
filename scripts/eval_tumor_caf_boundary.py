"""Stage 1 Physical Boundary Resolution Benchmark (`Lung_Xen5k` & `Breast_Xen`, 8 um Xenium).

Evaluates whether pretrained pathology encoders resolve micron-scale (`+-24 um`)
tumor-stroma / CAF-barrier / T-cell frontiers directly from native wide-field
`Full112` (0.50 um/px) H&E tiles under strictly inductive 4-fold spatial-group
Out-of-Fold (OOF) FWL Ridge regression:
  1. Ground-truth tumor-stroma boundary `d = 0 um` defined solely from real
     Xenium epithelial gene expression (`EPCAM+CDH1` in Lung; `EPCAM+KRT19` in Breast).
  2. Within-ROI `+-24 um` tumor-vs-stroma localization AUROC (both raw and
     stain-debiased via Frisch-Waugh-Lovell optical projection).
  3. Shrinkage-invariant cross-boundary sharpness (Cohen's d), 8 um cliff
     retention (`d = -4 um` vs `+4 um`), and 32 um over-smoothing autocorrelation.
  4. Frontier `|d| <= 24 um` 121-gene paired Wilcoxon significance tests.

Example:
    python scripts/eval_tumor_caf_boundary.py \
        --s47_dir data/crossorgan_s47 \
        --patch_cache_dir data/crossorgan_8um_cache \
        --weights_dir release_weights \
        --out_dir results/boundary_proof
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, rankdata, wilcoxon
import torch

from foveapath.model import extract_foveapath_embs, load_foveapath_checkpoint
from foveapath.morph6_utils import (
    StandaloneFWLRidge,
    StandaloneMorphFitter,
    align_morph_to_ref,
    col_pearson,
    fit_stain_ref,
    project_within,
)

LAM_GRID: tuple[float, ...] = (10.0, 50.0, 250.0, 1000.0, 5000.0)

ORGAN_MODULES = {
    "Lung_Xen5k": {
        "Tumor_Epi": ["EPCAM", "CDH1"],
        "CAF_Barrier": ["FAP", "POSTN"],
        "T_Cell": ["CD8A", "CD3E"],
        "Myeloid_PDL1": ["CD68", "CD163", "CD274"],
        "TLS_Bcell": ["MS4A1", "CXCL13", "CCL19", "CD19", "CD79A", "CD79B"],
    },
    "Breast_Xen": {
        "Tumor_Epi": ["EPCAM", "KRT19"],
        "CAF_Barrier": ["ACTA2", "MMP2"],
        "T_Cell": ["CD8A", "CD3E", "TRAC", "CCL5", "CXCL10"],
        "Myeloid": ["CD68", "CD163"],
        "TLS_Bcell": ["MS4A1"],
    },
}


def roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based Mann-Whitney AUROC (equivalent to sklearn roc_auc_score)."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_s = np.asarray(y_score, dtype=np.float64)
    pos = y_t == 1
    n_pos = int(np.sum(pos))
    n_neg = int(len(y_t) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(y_s)
    return float((np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _zscore_vec(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    sd = float(np.std(v))
    return np.zeros_like(v) if sd < 1e-8 else (v - float(np.mean(v))) / sd


def _module_score(mat: np.ndarray, gene_list: list[str], target_genes: list[str]) -> np.ndarray:
    idxs = [gene_list.index(g) for g in target_genes if g in gene_list]
    if not idxs:
        return np.zeros(mat.shape[0], dtype=np.float64)
    return np.mean(np.column_stack([_zscore_vec(mat[:, i]) for i in idxs]), axis=1)


def _oof_4fold_fwl_predictions(
    rec: dict[str, np.ndarray],
    x_mat: np.ndarray,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Strictly inductive 4-fold spatial-group Leave-One-Fold-Out FWL Ridge prediction."""
    folds = np.asarray(rec["roi_fold"], dtype=np.int32)
    morph = np.asarray(rec["morph_qc"], dtype=np.float32)
    y_all = np.asarray(rec["gene_expr"], dtype=np.float64)
    x64 = np.asarray(x_mat, dtype=np.float64)

    n_spots, n_genes = y_all.shape
    y_pred_raw = np.zeros((n_spots, n_genes), dtype=np.float64)
    y_true_within = np.zeros((n_spots, n_genes), dtype=np.float64)
    y_pred_within = np.zeros((n_spots, n_genes), dtype=np.float64)
    per_fold_r = []

    fold_idxs = [np.flatnonzero(folds == f) for f in range(4)]
    for te_f in range(4):
        tr_fs = [f for f in range(4) if f != te_f]
        m_tr = [morph[fold_idxs[f]] for f in tr_fs]
        m_te = morph[fold_idxs[te_f]]

        r4 = fit_stain_ref(m_tr, 4)
        of = StandaloneMorphFitter(5, 6, seed=42).fit(
            np.vstack([align_morph_to_ref(m, r4, 4)[:, :6] for m in m_tr])
        )
        Z_tr = [of.transform_matrix(align_morph_to_ref(m, r4, 4)) for m in m_tr]
        Z_te = of.transform_matrix(align_morph_to_ref(m_te, r4, 4))

        X_tr = [x64[fold_idxs[f]] for f in tr_fs]
        Y_tr = [y_all[fold_idxs[f]] for f in tr_fs]
        X_te = x64[fold_idxs[te_f]]
        Y_te = y_all[fold_idxs[te_f]]

        ridge = StandaloneFWLRidge(lam_grid=LAM_GRID).fit(X_tr, Y_tr, Z_tr, device=device)
        Yp = np.nan_to_num(ridge.predict(X_te), nan=0.0, posinf=0.0, neginf=0.0)
        wt = project_within(Y_te, Z_te)
        wp = project_within(Yp, Z_te)

        idx = fold_idxs[te_f]
        y_pred_raw[idx] = Yp
        y_true_within[idx] = wt
        y_pred_within[idx] = wp
        per_fold_r.append(col_pearson(wt, wp))

    return y_pred_raw, y_true_within, y_pred_within, float(np.mean(np.mean(per_fold_r, axis=0)))


def _define_gt_boundaries(
    coords_um: np.ndarray,
    epi_gt: np.ndarray,
    min_roi_spots: int = 100,
    min_side_frac: float = 0.15,
) -> dict:
    """Define exact ground-truth tumor-stroma boundary d=0 um purely from Xenium expression."""
    n = len(coords_um)
    D = cdist(coords_um, coords_um)
    n_cc, cc_labels = connected_components(D <= 12.0, directed=False)

    epi_smooth = np.copy(epi_gt)
    for i in range(n):
        nbrs = np.flatnonzero((cc_labels == cc_labels[i]) & (D[i] <= 12.0))
        epi_smooth[i] = float(np.mean(epi_gt[nbrs]))

    clean_mask = epi_smooth > 0.0
    for cid in range(n_cc):
        idx = np.flatnonzero(cc_labels == cid)
        if len(idx) < min_roi_spots:
            continue
        for val in (True, False):
            sub_idx = idx[clean_mask[idx] == val]
            if len(sub_idx) == 0:
                continue
            Ds = cdist(coords_um[sub_idx], coords_um[sub_idx])
            ns, ls = connected_components(Ds <= 12.0, directed=False)
            for k in range(ns):
                comp = sub_idx[ls == k]
                if len(comp) < 6:
                    clean_mask[comp] = not val

    signed_dist = np.full(n, np.nan, dtype=np.float64)
    boundary_rois = []
    roi_meta = []

    for cid in range(n_cc):
        idx = np.flatnonzero(cc_labels == cid)
        if len(idx) < min_roi_spots:
            continue
        t_idx = idx[clean_mask[idx]]
        s_idx = idx[~clean_mask[idx]]
        t_frac = len(t_idx) / len(idx)
        is_boundary = min_side_frac <= t_frac <= (1.0 - min_side_frac)
        roi_meta.append({
            "roi_id": cid,
            "n_spots": len(idx),
            "tumor_frac": round(t_frac, 3),
            "is_boundary": is_boundary,
        })
        if not is_boundary:
            continue
        boundary_rois.append(cid)
        dt_to_s, _ = cKDTree(coords_um[s_idx]).query(coords_um[t_idx], k=1)
        ds_to_t, _ = cKDTree(coords_um[t_idx]).query(coords_um[s_idx], k=1)
        signed_dist[t_idx] = -(dt_to_s - 4.0)
        signed_dist[s_idx] = +(ds_to_t - 4.0)

    return {
        "cc_labels": cc_labels,
        "tumor_mask": clean_mask,
        "signed_dist": signed_dist,
        "boundary_rois": boundary_rois,
        "roi_meta": roi_meta,
    }


def _compute_boundary_metrics(
    organ: str,
    model_name: str,
    genes: list[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_true_w: np.ndarray,
    y_pred_w: np.ndarray,
    binfo: dict,
    coords_um: np.ndarray,
) -> tuple[dict, pd.DataFrame, np.ndarray]:
    d_all = binfo["signed_dist"]
    cc = binfo["cc_labels"]
    brois = binfo["boundary_rois"]
    valid = np.isfinite(d_all)
    frontier24 = valid & (np.abs(d_all) <= 24.0)

    mods = ORGAN_MODULES[organ]
    epi_gt, epi_pr = _module_score(y_true, genes, mods["Tumor_Epi"]), _module_score(y_pred, genes, mods["Tumor_Epi"])
    caf_gt, caf_pr = _module_score(y_true, genes, mods["CAF_Barrier"]), _module_score(y_pred, genes, mods["CAF_Barrier"])
    t_gt, t_pr = _module_score(y_true, genes, mods["T_Cell"]), _module_score(y_pred, genes, mods["T_Cell"])
    epi_gt_w, epi_pr_w = _module_score(y_true_w, genes, mods["Tumor_Epi"]), _module_score(y_pred_w, genes, mods["Tumor_Epi"])
    caf_gt_w, caf_pr_w = _module_score(y_true_w, genes, mods["CAF_Barrier"]), _module_score(y_pred_w, genes, mods["CAF_Barrier"])
    t_gt_w, t_pr_w = _module_score(y_true_w, genes, mods["T_Cell"]), _module_score(y_pred_w, genes, mods["T_Cell"])

    epi_cohens, caf_cohens, epi_aucs, epi_aucs_w, caf_aucs = [], [], [], [], []
    epi_contrasts_raw, caf_contrasts_raw = [], []

    epi_idxs = [genes.index(g) for g in mods["Tumor_Epi"] if g in genes]
    caf_idxs = [genes.index(g) for g in mods["CAF_Barrier"] if g in genes]
    eg_raw, ep_raw = np.mean(y_true[:, epi_idxs], axis=1), np.mean(y_pred[:, epi_idxs], axis=1)
    cg_raw, cp_raw = np.mean(y_true[:, caf_idxs], axis=1), np.mean(y_pred[:, caf_idxs], axis=1)

    for cid in brois:
        idx = np.flatnonzero((cc == cid) & frontier24)
        if len(idx) < 20:
            continue
        t_side, s_side = idx[d_all[idx] < 0], idx[d_all[idx] > 0]
        if len(t_side) < 6 or len(s_side) < 6:
            continue
        d_gt_e = float(np.mean(eg_raw[t_side]) - np.mean(eg_raw[s_side]))
        d_pr_e = float(np.mean(ep_raw[t_side]) - np.mean(ep_raw[s_side]))
        if abs(d_gt_e) > 0.1:
            epi_contrasts_raw.append(d_pr_e / d_gt_e)
        d_gt_c = float(np.mean(cg_raw[s_side]) - np.mean(cg_raw[t_side]))
        d_pr_c = float(np.mean(cp_raw[s_side]) - np.mean(cp_raw[t_side]))
        if d_gt_c > 0.05:
            caf_contrasts_raw.append(d_pr_c / d_gt_c)

        roi_idx = np.flatnonzero(cc == cid)
        epi_cohens.append((float(np.mean(epi_pr[t_side])) - float(np.mean(epi_pr[s_side]))) / (float(np.std(epi_pr[roi_idx])) + 1e-8))
        caf_cohens.append((float(np.mean(caf_pr[s_side])) - float(np.mean(caf_pr[t_side]))) / (float(np.std(caf_pr[roi_idx])) + 1e-8))

        y_bin = (d_all[idx] < 0).astype(int)
        epi_aucs.append(roc_auc_score(y_bin, epi_pr[idx]))
        epi_aucs_w.append(roc_auc_score(y_bin, epi_pr_w[idx]))
        caf_aucs.append(roc_auc_score(1 - y_bin, caf_pr[idx]))

    per_gene_frontier_r = np.array([
        float(pearsonr(y_true_w[frontier24, i], y_pred_w[frontier24, i])[0])
        if (np.std(y_true_w[frontier24, i]) > 1e-8 and np.std(y_pred_w[frontier24, i]) > 1e-8) else 0.0
        for i in range(len(genes))
    ])
    per_gene_frontier_raw_r = np.array([
        float(pearsonr(y_true[frontier24, i], y_pred[frontier24, i])[0])
        if (np.std(y_true[frontier24, i]) > 1e-8 and np.std(y_pred[frontier24, i]) > 1e-8) else 0.0
        for i in range(len(genes))
    ])

    def _center_by_roi(vec: np.ndarray) -> np.ndarray:
        out = vec.copy()
        for cid in brois:
            m = cc == cid
            out[m] -= float(np.mean(out[m]))
        return out

    epi_gt_c, epi_pr_c = _center_by_roi(epi_gt), _center_by_roi(epi_pr)
    caf_gt_c, caf_pr_c = _center_by_roi(caf_gt), _center_by_roi(caf_pr)
    t_gt_c, t_pr_c = _center_by_roi(t_gt), _center_by_roi(t_pr)

    bin_edges = np.array([-40, -32, -24, -16, -8, 0, 8, 16, 24, 32, 40], dtype=np.float64)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    prof_rows = []
    rng = np.random.default_rng(42)

    for b_i, bc in enumerate(bin_centers):
        lo, hi = bin_edges[b_i], bin_edges[b_i + 1]
        mk = valid & (d_all >= lo) & ((d_all <= hi) if b_i == len(bin_centers) - 1 else (d_all < hi))
        if not np.any(mk):
            continue
        for sig_name, gt_v, pr_v in [("Tumor_Epi", epi_gt_c, epi_pr_c), ("CAF_Barrier", caf_gt_c, caf_pr_c), ("T_Cell", t_gt_c, t_pr_c)]:
            rg, rp = [], []
            for cid in brois:
                m_c = mk & (cc == cid)
                if np.sum(m_c) >= 2:
                    rg.append(float(np.mean(gt_v[m_c])))
                    rp.append(float(np.mean(pr_v[m_c])))
            if not rp:
                continue
            rg_a, rp_a = np.asarray(rg), np.asarray(rp)
            bg = [float(np.mean(rng.choice(rg_a, size=len(rg_a), replace=True))) for _ in range(500)]
            bp = [float(np.mean(rng.choice(rp_a, size=len(rp_a), replace=True))) for _ in range(500)]
            prof_rows.append({
                "organ": organ, "model": model_name, "signal": sig_name, "dist_um": float(bc),
                "n_spots": int(np.sum(mk)), "n_rois": len(rp),
                "gt_mean": float(np.mean(rg_a)), "gt_ci_lo": float(np.percentile(bg, 2.5)), "gt_ci_hi": float(np.percentile(bg, 97.5)),
                "pred_mean": float(np.mean(rp_a)), "pred_ci_lo": float(np.percentile(bp, 2.5)), "pred_ci_hi": float(np.percentile(bp, 97.5)),
            })

    prof_df = pd.DataFrame(prof_rows)
    sub_epi = prof_df[prof_df["signal"] == "Tumor_Epi"].sort_values("dist_um")
    sub_caf = prof_df[prof_df["signal"] == "CAF_Barrier"].sort_values("dist_um")

    def _cliff_ratio(sub: pd.DataFrame) -> float:
        rm, rp = sub[np.isclose(sub["dist_um"], -4.0)], sub[np.isclose(sub["dist_um"], +4.0)]
        if len(rm) == 1 and len(rp) == 1:
            gj = float(rm["gt_mean"].iloc[0] - rp["gt_mean"].iloc[0])
            pj = float(rm["pred_mean"].iloc[0] - rp["pred_mean"].iloc[0])
            return (pj / gj * 100.0) if abs(gj) > 1e-4 else float("nan")
        return float("nan")

    ac_8, ac_32 = [], []
    for cid in brois:
        idx = np.flatnonzero(cc == cid)
        v_sub = epi_pr[idx] - np.mean(epi_pr[idx])
        var = float(np.mean(v_sub ** 2))
        if var < 1e-8:
            continue
        Dr = cdist(coords_um[idx], coords_um[idx])
        for lag_lo, lag_hi, dst in [(7.0, 9.0, ac_8), (30.0, 36.0, ac_32)]:
            i_k, j_k = np.where((Dr >= lag_lo) & (Dr <= lag_hi))
            if len(i_k) > 0:
                dst.append(float(np.mean(v_sub[i_k] * v_sub[j_k]) / var))

    summary = {
        "organ": organ,
        "model": model_name,
        "n_boundary_rois": len(brois),
        "n_frontier24_spots": int(np.sum(frontier24)),
        "frontier24_121g_r_fwl": round(float(np.mean(per_gene_frontier_r)), 4),
        "frontier24_121g_r_raw": round(float(np.mean(per_gene_frontier_raw_r)), 4),
        "frontier24_epi_r_fwl": round(float(pearsonr(epi_gt_w[frontier24], epi_pr_w[frontier24])[0]), 4),
        "frontier24_caf_r_fwl": round(float(pearsonr(caf_gt_w[frontier24], caf_pr_w[frontier24])[0]), 4),
        "frontier24_tcell_r_fwl": round(float(pearsonr(t_gt_w[frontier24], t_pr_w[frontier24])[0]), 4),
        "within_roi_epi_auroc_24um": round(float(np.mean(epi_aucs)), 4),
        "within_roi_epi_auroc_24um_fwl": round(float(np.mean(epi_aucs_w)), 4),
        "within_roi_caf_auroc_24um": round(float(np.mean(caf_aucs)), 4),
        "boundary_epi_cohen_d": round(float(np.mean(epi_cohens)), 3),
        "boundary_caf_cohen_d": round(float(np.mean(caf_cohens)), 3),
        "epi_contrast_retention_pct": round(float(np.mean(epi_contrasts_raw)) * 100.0, 1) if epi_contrasts_raw else np.nan,
        "caf_contrast_retention_pct": round(float(np.mean(caf_contrasts_raw)) * 100.0, 1) if caf_contrasts_raw else np.nan,
        "epi_8um_cliff_ratio_pct": round(_cliff_ratio(sub_epi), 1),
        "caf_8um_cliff_ratio_pct": round(_cliff_ratio(sub_caf), 1),
        "epi_profile_r": round(float(pearsonr(sub_epi["gt_mean"], sub_epi["pred_mean"])[0]), 4),
        "caf_profile_r": round(float(pearsonr(sub_caf["gt_mean"], sub_caf["pred_mean"])[0]), 4),
        "pred_epi_autocorr_8um": round(float(np.mean(ac_8)), 3) if ac_8 else np.nan,
        "pred_epi_autocorr_32um": round(float(np.mean(ac_32)), 3) if ac_32 else np.nan,
    }
    return summary, prof_df, per_gene_frontier_r


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 1 Physical Tumor-CAF-Immune Boundary Proof (8 um Xenium)")
    ap.add_argument("--s47_dir", type=Path, required=True, help="Directory containing Breast_Xen_8um.npz & Lung_Xen5k_8um.npz")
    ap.add_argument("--patch_cache_dir", type=Path, required=True, help="Directory containing *_8um_patches.npz (p112)")
    ap.add_argument("--weights_dir", type=Path, default=REPO_ROOT / "release_weights", help="Sanitized FoveaPath checkpoints dir")
    ap.add_argument("--out_dir", type=Path, default=REPO_ROOT / "results", help="Output CSV directory")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    models = [
        ("Virchow2_632M", "ref", "virchow2"),
        ("UNI2h_681M", "ref", "uni2_h"),
        ("Scratch_A_22M", "scratch", args.weights_dir / "foveapath_vits16_scratch_a.pt"),
        ("FoveaPath_22M", "scratch", args.weights_dir / "foveapath_vits16_scratch_b3.pt"),
    ]

    summary_rows, prof_dfs, wilc_rows = [], [], []
    for organ in ["Breast_Xen", "Lung_Xen5k"]:
        with np.load(args.s47_dir / f"{organ}_8um.npz", allow_pickle=False) as z:
            rec8 = {k: np.asarray(z[k]) for k in z.files}
        with np.load(args.patch_cache_dir / f"{organ}_8um_patches.npz", allow_pickle=False) as zp:
            p112 = np.asarray(zp["p112"], dtype=np.uint8)

        coords8 = np.asarray(rec8["coords_um"], dtype=np.float64)
        genes = [str(g) for g in rec8["panel_genes"]]
        y_true = np.asarray(rec8["gene_expr"], dtype=np.float64)
        epi_gt = _module_score(y_true, genes, ORGAN_MODULES[organ]["Tumor_Epi"])
        binfo = _define_gt_boundaries(coords8, epi_gt)

        frontier_r_map: dict[str, np.ndarray] = {}
        for mname, mkind, msrc in models:
            if mkind == "ref":
                e112 = np.asarray(rec8[f"emb_{msrc}_cm112"], dtype=np.float32)
            else:
                branch, _ = load_foveapath_checkpoint(str(msrc), device=dev)
                e112 = extract_foveapath_embs(branch, p112, dev, mpp_val=0.50, pos_slice=None)
                del branch
                gc.collect()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

            y_pred, y_true_w, y_pred_w, full_rw = _oof_4fold_fwl_predictions(rec8, e112, device=str(dev))
            srow, pdf, fr_r = _compute_boundary_metrics(organ, mname, genes, y_true, y_pred, y_true_w, y_pred_w, binfo, coords8)
            srow["sanity_full112_r_within"] = round(full_rw, 4)
            summary_rows.append(srow)
            prof_dfs.append(pdf)
            frontier_r_map[mname] = fr_r
            print(f"[{organ} | {mname:14s}] Full112={full_rw:.4f} | ±24um AUROC={srow['within_roi_epi_auroc_24um']:.4f} (FWL={srow['within_roi_epi_auroc_24um_fwl']:.4f}) | 8um Cliff={srow['epi_8um_cliff_ratio_pct']}%", flush=True)

        fp_r = frontier_r_map["FoveaPath_22M"]
        for ref_m in ["Virchow2_632M", "UNI2h_681M", "Scratch_A_22M"]:
            _, pval = wilcoxon(fp_r - frontier_r_map[ref_m], alternative="two-sided")
            wilc_rows.append({
                "organ": organ,
                "comparison": f"FoveaPath_22M vs {ref_m}",
                "n_genes": len(genes),
                "foveapath_frontier24_r": round(float(np.mean(fp_r)), 4),
                "ref_frontier24_r": round(float(np.mean(frontier_r_map[ref_m])), 4),
                "ratio": round(float(np.mean(fp_r) / max(float(np.mean(frontier_r_map[ref_m])), 1e-6)), 2),
                "wilcoxon_p": float(pval),
            })

    pd.DataFrame(summary_rows).to_csv(args.out_dir / "eval_boundary_summary.csv", index=False)
    pd.concat(prof_dfs, ignore_index=True).to_csv(args.out_dir / "eval_boundary_distance_profiles.csv", index=False)
    pd.DataFrame(wilc_rows).to_csv(args.out_dir / "eval_boundary_wilcoxon.csv", index=False)
    print(f"Saved boundary evaluation CSVs -> {args.out_dir}")


if __name__ == "__main__":
    main()
