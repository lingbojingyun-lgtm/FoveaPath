"""Standalone Zero-Leakage Evaluator for From-Scratch 22M ViT-S/16 (`Scratch-A / B1 / B2 / B3`).

Runs directly against the compact cloud `eval_bundle` directory (zero external repo imports!):
  - `--gate_h1_only`: Fast ~2-minute Gate-H1 sanity check right after `Scratch-A` finishes
                      (checks `CRC-VAL-HE-7K >= 90%` and `COAD heldout 8 donors >= 0.11`).
  - Full Gate-H3 evaluation:
      1. Unseen VHD 8um Geometry (`Full112` & `Zoom24`: Erank, Rényi-2, alpha, leak_z5_pct)
      2. Zero-Shot 55um COADREAD -> Unseen 8um Visium HD (`Full112`, Native `Pos32` [80:144], OOD `Zoom24`, Retention)
      3. In-Domain 3-Donor LOPO on Unseen VHD 8um (`Full112 / Pos32 / Zoom24`) & 16um Raw BigTIFF `Zoom24`
      4. Strictly Held-Out 8 Unseen COADREAD Donors (`r_within`, `f_intra`, `biopsy600`)
      5. Anti-Forgetting Guardrail: External `CRC-VAL-HE-7K` 9-Class Linear Probe (7,180 tiles)
      6. Optional Cross-Organ 4 Organs (`Lung_HD`, `Pancreas_HD`, `Lung_Xen5k`, `Breast_Xen` 8um)
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import math
import os
from pathlib import Path
import sys
import tarfile
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

import h5py
import numpy as np
import pandas as pd
from PIL import Image
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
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
from foveapath.model import ViTS16ScratchBranch
from foveapath.losses import normalize_imagenet_gpu

TAGS = ("P1CRC", "P2CRC", "P5CRC")
KATHER_CLASSES = ("ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM")
COAD_TEST_IDS = ("MISC67", "MISC68", "MISC69", "MISC70", "MISC71", "MISC72", "MISC73", "TENX152")


def _extract_h5_rows(h5_path: Path, row_idx: np.ndarray) -> np.ndarray:
    with h5py.File(str(h5_path), "r") as hf:
        k = next(x for x in ("img", "imgs", "images") if x in hf)
        ds = hf[k]
        uniq, inv = np.unique(row_idx, return_inverse=True)
        out_u = np.empty((len(uniq), 224, 224, 3), dtype=np.uint8)
        i, n_u = 0, len(uniq)
        while i < n_u:
            b0 = int(uniq[i])
            j = i + 1
            while j < n_u and (j - i) < 512 and (int(uniq[j]) - b0 + 1) <= 1024:
                j += 1
            b1 = int(uniq[j - 1]) + 1
            slab = np.asarray(ds[b0:b1], dtype=np.uint8)
            out_u[i:j] = slab[uniq[i:j] - b0]
            i = j
        return out_u[inv]


def _load_coad_eval_data(eval_dir: Path) -> dict:
    h5_dir = eval_dir / "coadread_h5"
    npz_dir = eval_dir / "coadread_wt_npz"
    idx_p = eval_dir / "coad40_h5_row_index.npz"
    if not idx_p.exists():
        raise FileNotFoundError(f"Missing {idx_p}")

    # Load row index (JSON-encoded or per-key npz)
    with np.load(idx_p, allow_pickle=True) as zidx:
        if "index_json" in zidx:
            raw_idx = json.loads(str(zidx["index_json"].item()))
            row_map = {k: np.asarray(v["row_idx"], dtype=np.int64) for k, v in raw_idx.items()}
        elif any(k.endswith("_rows") for k in zidx.files):
            row_map = {k[:-5]: np.asarray(zidx[k], dtype=np.int64) for k in zidx.files if k.endswith("_rows")}
        else:
            row_map = {k.replace("__row_idx", ""): np.asarray(zidx[k], dtype=np.int64) for k in zidx.files if k.endswith("__row_idx")}
            if not row_map:
                row_map = {k: np.asarray(zidx[k], dtype=np.int64) for k in zidx.files}

    npz_files = sorted(npz_dir.glob("*.npz"))
    test_set = set(COAD_TEST_IDS)
    train_items, test_items = [], []
    for p in npz_files:
        # Derive slide_id from filename (e.g. HEST_COADREAD_WT__MISC35.npz or MISC35.npz)
        stem = p.stem
        sid = stem.split("__")[-1]
        h5_p = h5_dir / f"{sid}.h5"
        if not h5_p.exists() or sid not in row_map:
            continue
        with np.load(p, allow_pickle=True) as z:
            item = {
                "slide_id": sid,
                "h5_path": h5_p,
                "row_idx": row_map[sid],
                "coords_um": np.asarray(z["coords_um"], dtype=np.float32),
                "morph_qc": np.asarray(z["morph_qc"], dtype=np.float32),
                "gene_expr": np.asarray(z["gene_expr"], dtype=np.float32),
                "panel_mask": np.asarray(z["panel_mask"], dtype=bool),
            }
        if sid in test_set:
            test_items.append(item)
        else:
            train_items.append(item)

    assert len(test_items) == 8, f"Expected 8 held-out COADREAD test slides, got {len(test_items)}"
    all_items = train_items + test_items
    patches = [_extract_h5_rows(it["h5_path"], it["row_idx"]) for it in all_items]
    return {"train_n": len(train_items), "items": all_items, "patches": patches}


def _load_kather_data(eval_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    k_dir = eval_dir / "kather"
    cls_to_id = {c: i for i, c in enumerate(KATHER_CLASSES)}
    resamp = getattr(Image, "Resampling", Image).BILINEAR
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for split_name, pq_name in [("train", "train-00000-of-00001.parquet"), ("val", "validation-00000-of-00001.parquet")]:
        tbl = pq.read_table(k_dir / pq_name)
        cols = tbl.column_names
        img_col = "image" if "image" in cols else cols[0]
        lbl_col = "label" if "label" in cols else cols[1]
        arrs, ys = [], []
        for im_e, lb in zip(tbl[img_col].to_pylist(), tbl[lbl_col].to_pylist()):
            b = im_e["bytes"] if isinstance(im_e, dict) else im_e
            with Image.open(io.BytesIO(b)) as im:
                rgb = im.convert("RGB")
                if rgb.size != (224, 224):
                    rgb = rgb.resize((224, 224), resamp)
                arrs.append(np.asarray(rgb, dtype=np.uint8))
            ys.append(int(lb) if isinstance(lb, (int, np.integer)) else cls_to_id[str(lb).strip().upper()])
        out[split_name] = (np.stack(arrs, axis=0), np.asarray(ys, dtype=np.int64))

    tar_p = k_dir / "CRC-VAL-HE-7K.tar.gz"
    imgs_ext, y_ext = [], []
    with tarfile.open(tar_p, "r:gz") as tf:
        members = sorted([m for m in tf.getmembers() if m.isfile() and m.name.lower().endswith((".png", ".tif", ".tiff", ".jpg"))], key=lambda m: m.name)
        for m in members:
            lbl = os.path.basename(m.name).split("-")[0].strip().upper()
            fobj = tf.extractfile(m)
            assert fobj is not None
            with Image.open(io.BytesIO(fobj.read())) as im:
                rgb = im.convert("RGB")
                if rgb.size != (224, 224):
                    rgb = rgb.resize((224, 224), resamp)
                imgs_ext.append(np.asarray(rgb, dtype=np.uint8))
                y_ext.append(cls_to_id[lbl])
    out["ext7k"] = (np.stack(imgs_ext, axis=0), np.asarray(y_ext, dtype=np.int64))
    return out


def _load_vhd_data(eval_dir: Path) -> dict:
    cm_dir = eval_dir / "vhd_constmag_050mpp"
    mr_dir = eval_dir / "visium_hd_multires"
    resamp = getattr(Image, "Resampling", Image).BILINEAR

    vhd8_meta, vhd16_meta = [], []
    vhd8_full, vhd8_zoom, vhd16_patches = [], [], []
    pm_vhd = None
    for tag in TAGS:
        with np.load(mr_dir / f"{tag}_8um.npz", allow_pickle=True) as z8:
            m8 = {k: np.asarray(z8[k]) for k in ("coords_um", "morph_qc", "gene_expr", "panel_mask")}
            vhd8_meta.append(m8)
            pm_vhd = m8["panel_mask"].astype(bool) if pm_vhd is None else (pm_vhd & m8["panel_mask"].astype(bool))
        with np.load(mr_dir / f"{tag}_16um.npz", allow_pickle=True) as z16:
            m16 = {k: np.asarray(z16[k]) for k in ("coords_um", "morph_qc", "gene_expr", "panel_mask")}
            vhd16_meta.append(m16)
            pm_vhd = pm_vhd & m16["panel_mask"].astype(bool)
        with np.load(cm_dir / f"{tag}_8um_constmag050_patches.npz", allow_pickle=False) as zp:
            pf = np.asarray(zp["patches_full112"], dtype=np.uint8)
        p_c48 = pf[:, 88:136, 88:136, :]
        pz = np.stack([np.asarray(Image.fromarray(im).resize((224, 224), resamp), dtype=np.uint8) for im in p_c48])
        vhd8_full.append(pf)
        vhd8_zoom.append(pz)
        with np.load(mr_dir / f"{tag}_16um_patches.npz", allow_pickle=False) as zp16:
            vhd16_patches.append(np.asarray(zp16["patches"], dtype=np.uint8))

    return {
        "vhd8_meta": vhd8_meta,
        "vhd16_meta": vhd16_meta,
        "pm_vhd": pm_vhd,
        "vhd8_full112": vhd8_full,
        "vhd8_zoom24": vhd8_zoom,
        "vhd16_patches": vhd16_patches,
    }


def _sample_biopsy_masks(coords_um: np.ndarray, radius_um: float = 300.0, n_biopsies: int = 8, seed: int = 42) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    masks = []
    for idx in rng.permutation(len(coords_um)):
        mk = np.linalg.norm(coords_um - coords_um[idx], axis=1) <= radius_um
        if int(mk.sum()) >= 25:
            masks.append(mk)
            if len(masks) >= n_biopsies:
                break
    return masks


def load_scratch_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[ViTS16ScratchBranch, str]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    use_adaln = bool(ck.get("use_adaln_mpp", False))
    mode = str(ck.get("mode", "scratch_b2"))
    branch = ViTS16ScratchBranch(n_prototypes=16, use_adaln_mpp=use_adaln, grad_ckpt=False)
    branch.vit.load_state_dict(ck["teacher_vit"], strict=True)
    if use_adaln and ck.get("teacher_adaln") is not None and branch.adaln_mpp is not None:
        branch.adaln_mpp.load_state_dict(ck["teacher_adaln"], strict=True)
    return branch.to(device).eval(), mode


@torch.no_grad()
def extract_scratch_embs(
    branch: ViTS16ScratchBranch,
    imgs_u8: np.ndarray,
    device: torch.device,
    mpp_val: float = 0.50,
    batch_size: int = 256,
    pos_slice: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    bs = min(512, batch_size * 2) if imgs_u8.shape[1] <= 64 else batch_size
    outs = []
    with torch.inference_mode():
        for st in range(0, len(imgs_u8), bs):
            xb = torch.from_numpy(np.asarray(imgs_u8[st:st + bs], dtype=np.uint8)).to(device, non_blocking=True)
            xb = normalize_imagenet_gpu(xb.permute(0, 3, 1, 2).float() / 255.0)
            lm = torch.full((len(xb), 1), math.log(mpp_val), device=device, dtype=torch.float32) if branch.adaln_mpp is not None else None
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                toks = branch.forward_tokens(xb, patch_mask=None, log_mpp=lm, pos_slice=pos_slice)
                emb = branch.pool_768(toks)
            outs.append(emb.float().cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float32)


def eval_linear_probe_9class(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, y_va: np.ndarray, x_te: np.ndarray, y_te: np.ndarray) -> float:
    mu = x_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(x_tr.std(axis=0, keepdims=True), 1e-6)
    xtr_s, xva_s, xte_s = (x_tr - mu) / sd, (x_va - mu) / sd, (x_te - mu) / sd
    try:
        from sklearn.linear_model import LogisticRegression

        best_acc, best_clf = -1.0, None
        for C in (0.01, 0.1, 1.0, 10.0):
            clf = LogisticRegression(C=C, max_iter=2000, random_state=42).fit(xtr_s, y_tr)
            va_acc = float(np.mean(clf.predict(xva_s) == y_va))
            if va_acc > best_acc:
                best_acc, best_clf = va_acc, clf
        assert best_clf is not None
        return float(np.mean(best_clf.predict(xte_s) == y_te))
    except ImportError:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        xt = torch.from_numpy(xtr_s.astype(np.float32)).to(dev)
        yt = torch.from_numpy(y_tr.astype(np.int64)).to(dev)
        xv = torch.from_numpy(xva_s.astype(np.float32)).to(dev)
        xe = torch.from_numpy(xte_s.astype(np.float32)).to(dev)
        best_va, best_te = -1.0, 0.0
        for wd in (1e-4, 1e-3, 1e-2, 1e-1):
            torch.manual_seed(42)
            lin = nn.Linear(xt.shape[1], 9).to(dev)
            opt = torch.optim.LBFGS(lin.parameters(), lr=0.8, max_iter=80)
            def _closure():
                opt.zero_grad()
                loss = F.cross_entropy(lin(xt), yt) + 0.5 * wd * lin.weight.pow(2).sum()
                loss.backward()
                return loss
            opt.step(_closure)
            with torch.no_grad():
                va_acc = float((lin(xv).argmax(-1).cpu().numpy() == y_va).mean())
                if va_acc > best_va:
                    best_va = va_acc
                    best_te = float((lin(xe).argmax(-1).cpu().numpy() == y_te).mean())
        return best_te


def evaluate_checkpoint(
    label: str,
    ckpt_path: Path,
    coad_ctx: dict,
    kather_ctx: dict,
    vhd_ctx: dict | None,
    device: torch.device,
    gate_h1_only: bool = False,
) -> dict:
    t0 = time.time()
    print(f"\n--- [SCRATCH EVAL] {label} ({ckpt_path}) ---", flush=True)
    branch, arm_mode = load_scratch_checkpoint(ckpt_path, device)
    pos32_slice = (5, 9, 5, 9) if arm_mode != "scratch_a" else None

    # 1. CRC-VAL-HE-7K 9-class linear probe
    ek_tr = extract_scratch_embs(branch, kather_ctx["train"][0], device, mpp_val=0.50)
    ek_va = extract_scratch_embs(branch, kather_ctx["val"][0], device, mpp_val=0.50)
    ek_ext = extract_scratch_embs(branch, kather_ctx["ext7k"][0], device, mpp_val=0.50)
    ext7k_acc = eval_linear_probe_9class(ek_tr, kather_ctx["train"][1], ek_va, kather_ctx["val"][1], ek_ext, kather_ctx["ext7k"][1])

    # 2. COADREAD 40 slides (32 train -> 8 strictly held-out test)
    items = coad_ctx["items"]
    n_tr = coad_ctx["train_n"]
    coad_f1, coad_f2 = [], []
    for i, it in enumerate(items):
        f1 = extract_scratch_embs(branch, coad_ctx["patches"][i], device, mpp_val=0.50)
        f2 = compute_2x_spatial_context_features(f1, it["coords_um"], radius_um=150.0)
        coad_f1.append(f1)
        coad_f2.append(f2)

    ref4_c32 = fit_stain_ref([it["morph_qc"] for it in items[:n_tr]], 4)
    of_c32 = StandaloneMorphFitter(5, 6, seed=42).fit(
        np.vstack([align_morph_to_ref(it["morph_qc"], ref4_c32, 4)[:, :6] for it in items[:n_tr]])
    )
    Z_c32 = [of_c32.transform_matrix(align_morph_to_ref(it["morph_qc"], ref4_c32, 4)) for it in items[:n_tr]]
    Z_c8 = [of_c32.transform_matrix(align_morph_to_ref(it["morph_qc"], ref4_c32, 4)) for it in items[n_tr:]]
    mod_c = StandaloneFWLRidge().fit(
        [np.hstack([coad_f1[i], coad_f2[i]]) for i in range(n_tr)],
        [items[i]["gene_expr"] for i in range(n_tr)],
        Z_c32,
        device=device.type,
    )
    rw_c8, fi_c8, bio_c8 = [], [], []
    for j, it in enumerate(items[n_tr:]):
        idx = n_tr + j
        pm = it["panel_mask"]
        yp = mod_c.predict(np.hstack([coad_f1[idx], coad_f2[idx]]))[:, pm]
        yt = it["gene_expr"][:, pm]
        wt, wp = project_within(yt, Z_c8[j]), project_within(yp, Z_c8[j])
        rw_c8.append(float(np.mean(col_pearson(wt, wp))))
        fi_c8.append(spot_mean_cos(wt, wp))
        bms = _sample_biopsy_masks(it["coords_um"])
        if bms:
            bio_c8.append(float(np.mean([float(np.mean(col_pearson(yt[mk], yp[mk]))) for mk in bms])))

    row = {
        "model": label,
        "ext7k_acc9_pct": round(ext7k_acc * 100.0, 2),
        "coad_heldout8_rwithin": round(float(np.mean(rw_c8)), 4),
        "coad_heldout8_fintra": round(float(np.mean(fi_c8)), 4),
        "coad_heldout8_biopsy600": round(float(np.mean(bio_c8)), 4),
    }

    if gate_h1_only or vhd_ctx is None:
        del branch
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        row["eval_sec"] = round(time.time() - t0, 1)
        pass_h1 = (row["ext7k_acc9_pct"] >= 88.0) and (row["coad_heldout8_rwithin"] >= 0.11)
        print(f"  [GATE-H1 {'PASS' if pass_h1 else 'CHECK'}] {json.dumps(row)}", flush=True)
        return row

    # 3. Unseen VHD 8um (Full112, Native Pos32 [80:144], OOD Zoom24) & 16um Raw BigTIFF Zoom24
    vhd8_full, vhd8_pos32, vhd8_zoom = [], [], []
    vhd8_full_2x, vhd8_pos32_2x, vhd8_zoom_2x = [], [], []
    vhd16_zoom = []
    for i in range(3):
        pf = vhd_ctx["vhd8_full112"][i]
        p32 = pf[:, 80:144, 80:144, :].copy()  # exact ViT-S/16 4x4 tokens @ 0.50 mpp (32 um)
        pz = vhd_ctx["vhd8_zoom24"][i]
        coords8 = vhd_ctx["vhd8_meta"][i]["coords_um"]

        ff = extract_scratch_embs(branch, pf, device, mpp_val=0.50, pos_slice=None)
        f32 = extract_scratch_embs(branch, p32, device, mpp_val=0.50, pos_slice=pos32_slice)
        fz = extract_scratch_embs(branch, pz, device, mpp_val=0.107, pos_slice=None)

        vhd8_full.append(ff)
        vhd8_pos32.append(f32)
        vhd8_zoom.append(fz)
        vhd8_full_2x.append(compute_2x_spatial_context_features(ff, coords8, radius_um=64.0))
        vhd8_pos32_2x.append(compute_2x_spatial_context_features(f32, coords8, radius_um=64.0))
        vhd8_zoom_2x.append(compute_2x_spatial_context_features(fz, coords8, radius_um=64.0))
        vhd16_zoom.append(extract_scratch_embs(branch, vhd_ctx["vhd16_patches"][i], device, mpp_val=0.107))

    del branch
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Geometry audit on unseen VHD 8um
    ref4_v8 = fit_stain_ref([m["morph_qc"] for m in vhd_ctx["vhd8_meta"]], 4)
    of_v8 = StandaloneMorphFitter(5, 6, seed=42).fit(
        np.vstack([align_morph_to_ref(m["morph_qc"], ref4_v8, 4)[:, :6] for m in vhd_ctx["vhd8_meta"]])
    )
    Z_v8_all = np.vstack([of_v8.transform_matrix(align_morph_to_ref(m["morph_qc"], ref4_v8, 4)) for m in vhd_ctx["vhd8_meta"]])
    g_full = geom_metrics(np.vstack(vhd8_full), Z_v8_all)
    g_zoom = geom_metrics(np.vstack(vhd8_zoom), Z_v8_all)

    # Zero-Shot COADREAD (40 slides) -> Unseen VHD 8um
    ref4_ca = fit_stain_ref([it["morph_qc"] for it in items], 4)
    of_ca = StandaloneMorphFitter(5, 6, seed=42).fit(
        np.vstack([align_morph_to_ref(it["morph_qc"], ref4_ca, 4)[:, :6] for it in items])
    )
    Z_ca = [of_ca.transform_matrix(align_morph_to_ref(it["morph_qc"], ref4_ca, 4)) for it in items]
    Z_v8_ca = [of_ca.transform_matrix(align_morph_to_ref(m["morph_qc"], ref4_ca, 4)) for m in vhd_ctx["vhd8_meta"]]
    pm_vhd = vhd_ctx["pm_vhd"]

    zs = {}
    for fam, u2x in (("r1x", False), ("r2x", True)):
        X_tr = [np.hstack([coad_f1[i], coad_f2[i]]) if u2x else coad_f1[i] for i in range(len(items))]
        mod_zs = StandaloneFWLRidge().fit(X_tr, [it["gene_expr"] for it in items], Z_ca, device=device.type)
        for cname, fl1, fl2 in [("full112", vhd8_full, vhd8_full_2x), ("pos32", vhd8_pos32, vhd8_pos32_2x), ("zoom24", vhd8_zoom, vhd8_zoom_2x)]:
            rws = []
            for i in range(3):
                xt = np.hstack([fl1[i], fl2[i]]) if u2x else fl1[i]
                yp = mod_zs.predict(xt)[:, pm_vhd]
                yt = vhd_ctx["vhd8_meta"][i]["gene_expr"][:, pm_vhd]
                rws.append(float(np.mean(col_pearson(project_within(yt, Z_v8_ca[i]), project_within(yp, Z_v8_ca[i])))))
            zs[f"zs8_{cname}_{fam}"] = float(np.mean(rws))

    # 3-Donor LOPO on Unseen VHD 8um & 16um
    lopo = {}
    for cname, fl1 in [("full112", vhd8_full), ("pos32", vhd8_pos32), ("zoom24", vhd8_zoom)]:
        rws = []
        for te_i in range(3):
            tr_i = [k for k in range(3) if k != te_i]
            r4 = fit_stain_ref([vhd_ctx["vhd8_meta"][k]["morph_qc"] for k in tr_i], 4)
            of = StandaloneMorphFitter(5, 6, seed=42).fit(np.vstack([align_morph_to_ref(vhd_ctx["vhd8_meta"][k]["morph_qc"], r4, 4)[:, :6] for k in tr_i]))
            z_tr = [of.transform_matrix(align_morph_to_ref(vhd_ctx["vhd8_meta"][k]["morph_qc"], r4, 4)) for k in tr_i]
            z_te = of.transform_matrix(align_morph_to_ref(vhd_ctx["vhd8_meta"][te_i]["morph_qc"], r4, 4))
            m1 = StandaloneFWLRidge().fit([fl1[k] for k in tr_i], [vhd_ctx["vhd8_meta"][k]["gene_expr"] for k in tr_i], z_tr, device=device.type)
            yp = m1.predict(fl1[te_i])[:, pm_vhd]
            yt = vhd_ctx["vhd8_meta"][te_i]["gene_expr"][:, pm_vhd]
            rws.append(float(np.mean(col_pearson(project_within(yt, z_te), project_within(yp, z_te)))))
        lopo[f"lopo8_{cname}_r1x"] = float(np.mean(rws))

    rws16 = []
    for te_i in range(3):
        tr_i = [k for k in range(3) if k != te_i]
        r4 = fit_stain_ref([vhd_ctx["vhd16_meta"][k]["morph_qc"] for k in tr_i], 4)
        of = StandaloneMorphFitter(5, 6, seed=42).fit(np.vstack([align_morph_to_ref(vhd_ctx["vhd16_meta"][k]["morph_qc"], r4, 4)[:, :6] for k in tr_i]))
        z_tr = [of.transform_matrix(align_morph_to_ref(vhd_ctx["vhd16_meta"][k]["morph_qc"], r4, 4)) for k in tr_i]
        z_te = of.transform_matrix(align_morph_to_ref(vhd_ctx["vhd16_meta"][te_i]["morph_qc"], r4, 4))
        m16 = StandaloneFWLRidge().fit([vhd16_zoom[k] for k in tr_i], [vhd_ctx["vhd16_meta"][k]["gene_expr"] for k in tr_i], z_tr, device=device.type)
        yp = m16.predict(vhd16_zoom[te_i])[:, pm_vhd]
        yt = vhd_ctx["vhd16_meta"][te_i]["gene_expr"][:, pm_vhd]
        rws16.append(float(np.mean(col_pearson(project_within(yt, z_te), project_within(yp, z_te)))))
    lopo["lopo16_rawzoom24_r1x"] = float(np.mean(rws16))

    row.update({
        "zoom24_erank": round(g_zoom["erank"], 1),
        "zoom24_renyi2": round(g_zoom["renyi2"], 1),
        "zoom24_alpha": round(g_zoom["alpha_pl"], 3),
        "zoom24_leak_z5_pct": round(g_zoom["r2_zopt_pct"], 2),
        "full112_erank": round(g_full["erank"], 1),
        "full112_leak_z5_pct": round(g_full["r2_zopt_pct"], 2),
        "zs8_full112_r2x": round(zs["zs8_full112_r2x"], 4),
        "zs8_pos32_r2x": round(zs["zs8_pos32_r2x"], 4),
        "zs8_zoom24_r2x": round(zs["zs8_zoom24_r2x"], 4),
        "zoom_retention_ratio": round(zs["zs8_zoom24_r2x"] / max(zs["zs8_full112_r2x"], 1e-6), 3),
        "zs8_full112_r1x": round(zs["zs8_full112_r1x"], 4),
        "zs8_zoom24_r1x": round(zs["zs8_zoom24_r1x"], 4),
        "lopo8_full112_r1x": round(lopo["lopo8_full112_r1x"], 4),
        "lopo8_pos32_r1x": round(lopo["lopo8_pos32_r1x"], 4),
        "lopo8_zoom24_r1x": round(lopo["lopo8_zoom24_r1x"], 4),
        "lopo16_rawzoom24_r1x": round(lopo["lopo16_rawzoom24_r1x"], 4),
        "eval_sec": round(time.time() - t0, 1),
    })
    print(f"  => {json.dumps(row)}", flush=True)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", type=str, required=True, help="Compact cloud eval bundle directory")
    ap.add_argument("--ckpts", nargs="+", required=True, help="Pairs of label=path/to/final.pt")
    ap.add_argument("--out_csv", type=str, default="eval_scratch_main.csv")
    ap.add_argument("--gate_h1_only", action="store_true", help="Fast 2-min Gate-H1 baseline check (Ext7K + COAD8)")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_dir = Path(args.eval_dir)
    coad_ctx = _load_coad_eval_data(eval_dir)
    kather_ctx = _load_kather_data(eval_dir)
    vhd_ctx = None if args.gate_h1_only else _load_vhd_data(eval_dir)

    out_p = Path(args.out_csv)
    rows = pd.read_csv(out_p).to_dict(orient="records") if out_p.exists() else []
    done = {str(r["model"]) for r in rows}

    for spec in args.ckpts:
        lbl, p_str = spec.split("=", 1) if "=" in spec else (Path(spec).parent.name, spec)
        if lbl in done:
            print(f"[Skip] {lbl} already in {out_p}", flush=True)
            continue
        row = evaluate_checkpoint(lbl, Path(p_str), coad_ctx, kather_ctx, vhd_ctx, dev, gate_h1_only=args.gate_h1_only)
        rows.append(row)
        pd.DataFrame(rows).to_csv(out_p, index=False)

    df = pd.DataFrame(rows)
    print(f"\n=== [SCRATCH EVALUATION SAVED -> {out_p}] ===", flush=True)
    print(df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
