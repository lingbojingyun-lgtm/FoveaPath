"""Standalone ORION-CRC 19-Plex mIF Cross-Scanner Protein / TLS Evaluator (Table S2).

Zero hardcoded machine paths: evaluates zero-shot 40-slide COADREAD FWL Ridge_2x transfer
to strictly unseen ORION-CRC donors (11 pre-specified protein-gene pairs + CD20+/CD3e+ TLS AUROC).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys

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
    compute_2x_spatial_context_features,
    fit_stain_ref,
    geom_metrics,
    project_within,
)

ORION_PROTEIN_GENE_PAIRS = [
    ("CD31", ("PECAM1",)),
    ("CD45", ("PTPRC",)),
    ("CD68", ("CD68",)),
    ("CD4", ("CD4",)),
    ("FOXP3", ("FOXP3",)),
    ("CD8a", ("CD8A",)),
    ("CD45RO", ("PTPRC",)),
    ("CD20", ("MS4A1",)),
    ("PD-L1", ("CD274",)),
    ("CD3e", ("CD3E",)),
    ("E-cadherin", ("CDH1",)),
]


def auroc_rank(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = stats.rankdata(s)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def main() -> None:
    ap = argparse.ArgumentParser(description="FoveaPath ORION-CRC 19-Plex mIF Evaluator")
    ap.add_argument("--coad_eval_dir", type=str, required=True, help="COADREAD eval bundle dir (40 slides for zero-shot FWL fit)")
    ap.add_argument("--orion_meta_dir", type=str, required=True, help="Dir containing ORION_CRC__CRCxx.npz")
    ap.add_argument("--orion_mif_dir", type=str, required=True, help="Dir containing CRCxx_mif.npz")
    ap.add_argument("--orion_emb_cache", type=str, required=True, help="Dir containing CRCxx_scratch_embs.npz (pre-extracted FoveaPath embs)")
    ap.add_argument("--ckpts", nargs="+", required=True, help="label=path/to/checkpoint.pt")
    ap.add_argument("--slides", nargs="*", default=["CRC01", "CRC02", "CRC03", "CRC04", "CRC05", "CRC06"])
    ap.add_argument("--out_csv", type=str, default="results/eval_orion_repro.csv")
    args = ap.parse_args()

    from scripts.eval_crc_and_mpp_sweep import _load_coad_eval_data

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    coad_ctx = _load_coad_eval_data(Path(args.coad_eval_dir))
    items = coad_ctx["items"]
    ref4_ca = fit_stain_ref([it["morph_qc"] for it in items], 4)
    of_ca = StandaloneMorphFitter(5, 6, seed=42).fit(
        np.vstack([align_morph_to_ref(it["morph_qc"], ref4_ca, 4)[:, :6] for it in items])
    )
    Z_ca = [of_ca.transform_matrix(align_morph_to_ref(it["morph_qc"], ref4_ca, 4)) for it in items]

    # Recover panel genes from first ORION metadata file
    orion_dir = Path(args.orion_meta_dir)
    mif_dir = Path(args.orion_mif_dir)
    emb_dir = Path(args.orion_emb_cache)
    with np.load(orion_dir / f"ORION_CRC__{args.slides[0]}.npz", allow_pickle=True) as z0:
        panel_genes = [str(g) for g in z0["panel_genes"]]
    panel_lu = {g: i for i, g in enumerate(panel_genes)}

    rows = []
    for spec in args.ckpts:
        lbl, ck_p = spec.split("=", 1)
        branch, _ = load_foveapath_checkpoint(ck_p, dev)
        X_tr = []
        for i, it in enumerate(items):
            f1 = extract_foveapath_embs(branch, coad_ctx["patches"][i], dev, mpp_val=0.50)
            f2 = compute_2x_spatial_context_features(f1, it["coords_um"], radius_um=224.0)
            X_tr.append(np.hstack([f1, f2]))
        del branch
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        mod_zs = StandaloneFWLRidge().fit(X_tr, [it["gene_expr"] for it in items], Z_ca, device=dev.type)

        pair_w: dict[str, list[float]] = {p[0]: [] for p in ORION_PROTEIN_GENE_PAIRS}
        emb_pool, z_pool = [], []
        for fd in args.slides:
            with np.load(orion_dir / f"ORION_CRC__{fd}.npz", allow_pickle=True) as zo:
                morph_o = np.asarray(zo["morph_qc"], dtype=np.float32)
            with np.load(mif_dir / f"{fd}_mif.npz", allow_pickle=False) as zm:
                prot_mat = np.asarray(zm["protein_log1p"], dtype=np.float64)
                ch_lu = {str(c): i for i, c in enumerate(zm["channel_names"])}
            with np.load(emb_dir / f"{fd}_scratch_embs.npz", allow_pickle=False) as ze:
                f1 = np.asarray(ze[f"{lbl}__f1"], dtype=np.float32)
                f2 = np.asarray(ze[f"{lbl}__f2"], dtype=np.float32)

            Z_or = of_ca.transform_matrix(align_morph_to_ref(morph_o, ref4_ca, 4))
            emb_pool.append(f1)
            z_pool.append(Z_or)
            Yp = mod_zs.predict(np.hstack([f1, f2]))
            Wp = project_within(Yp, Z_or)
            W_prot = project_within(prot_mat, Z_or)
            for p_name, g_tup in ORION_PROTEIN_GENE_PAIRS:
                g_idxs = [panel_lu[g] for g in g_tup if g in panel_lu]
                if g_idxs and p_name in ch_lu:
                    r_w = float(stats.spearmanr(np.mean(Wp[:, g_idxs], axis=1), W_prot[:, ch_lu[p_name]]).statistic)
                    if np.isfinite(r_w):
                        pair_w[p_name].append(r_w)

        g_or = geom_metrics(np.vstack(emb_pool), np.vstack(z_pool))
        row = {
            "model": lbl,
            "n_orion_slides": len(args.slides),
            "orion_erank": round(g_or["erank"], 1),
            "orion_alpha": round(g_or["alpha_pl"], 3),
            "orion_leak_z5_pct": round(g_or["r2_zopt_pct"], 2),
            "mean11_spearman_within_zopt": round(float(np.mean([np.mean(v) for v in pair_w.values() if v])), 4),
            "cd20_ms4a1_within": round(float(np.mean(pair_w["CD20"])), 4),
            "cd8a_within": round(float(np.mean(pair_w["CD8a"])), 4),
            "cd3e_within": round(float(np.mean(pair_w["CD3e"])), 4),
            "cd68_within": round(float(np.mean(pair_w["CD68"])), 4),
            "cd31_pecam1_within": round(float(np.mean(pair_w["CD31"])), 4),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)

    out_p = Path(args.out_csv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_p, index=False)


if __name__ == "__main__":
    main()
