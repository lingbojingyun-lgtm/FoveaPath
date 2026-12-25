"""Phase 2 (Cloud CPU) & Phase 1 (Local Smoke): Zero-Leakage Multi-Organ HEST `.h5` Prep & `morph6` Index Builder.

Key guarantees:
  1. Hardcoded ZERO-LEAKAGE BLACKLIST (both slide_id AND patient_id assertions):
     Excludes COADREAD 8 held-out donors (MISC67..MISC73, TENX152), all Visium HD CRC
     (P1CRC/P2CRC/P5CRC/GSE280315), all 4 cross-organ S47 slides (TENX189, TENX202,
     Lung_HD, Pancreas_HD), ORION, and BIONIKK (GSE175540).
  2. Strict physical-resolution filter: `pixel_size_um_estimated <= 0.55` so zero low-res
     10x upsampled blur contaminates Scratch-B1/B2's constant 0.50 um/px pretraining pool!
  3. Organ-stratified selection across 10+ human organs (150-250 slides, ~250k-450k patches).
  4. Multiprocessing CPU offline 6D `morph6` extraction + QC filtering + compact index `.npz`.
  5. Supports `--local_coad32_smoke` to immediately build a smoke index from local 32 COADREAD
     training slides on Windows RTX 5080 with zero downloads.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import h5py
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from foveapath.morph6_utils import compute_morph8_and_qc

# ==============================================================================
# HARD ZERO-LEAKAGE BLACKLIST (NEVER ALLOWED IN FROM-SCRATCH PRETRAINING!)
# ==============================================================================
BLACKLIST_SLIDE_IDS: frozenset[str] = frozenset({
    # 8 strictly held-out COADREAD test slides
    "MISC67", "MISC68", "MISC69", "MISC70", "MISC71", "MISC72", "MISC73", "TENX152",
    # Visium HD CRC & Cross-Organ Xenium/HD test slides
    "P1CRC", "P2CRC", "P5CRC",
    "TENX189", "TENX202",
    "TENX156", "TENX171", "TENX180", "TENX185", "TENX190",
})

BLACKLIST_SUBSTRINGS: tuple[str, ...] = (
    "GSE280315",
    "GSE175540",
    "BIONIKK",
    "ORION",
    "CRC01", "CRC02", "CRC03", "CRC04", "CRC05",
    "Visium_HD_Human_Lung_Cancer",
    "Visium_HD_Human_Pancreas",
    "Visium_HD_Human_Colon",
)


def _is_blacklisted_row(row: pd.Series, banned_patients: set[str]) -> bool:
    sid = str(row.get("id", "")).strip()
    if sid in BLACKLIST_SLIDE_IDS:
        return True
    pat = str(row.get("patient", "")).strip()
    if pat and pat.lower() not in ("nan", "none", "unknown", "") and pat in banned_patients:
        return True
    # Also reject any slide whose metadata strings match protected cohorts/datasets
    hay = " | ".join(
        str(row.get(c, "")) for c in ("id", "dataset_title", "subseries", "study_link", "image_filename", "patient")
    )
    for sub in BLACKLIST_SUBSTRINGS:
        if sub.lower() in hay.lower():
            return True
    return False


def _select_stratified_hest_slides(
    df: pd.DataFrame,
    *,
    target_slides: int = 200,
    min_spots: int = 500,
    max_spots_filter: int = 12000,
    max_mpp: float = 0.55,
    include_non_cancer: bool = False,
) -> tuple[pd.DataFrame, set[str]]:
    """Select clean, multi-organ human slides with strict zero-leakage blacklist enforcement."""
    # Collect patient IDs of all blacklisted slide IDs in the metadata table
    banned_patients: set[str] = set()
    for _, r in df[df["id"].astype(str).isin(BLACKLIST_SLIDE_IDS)].iterrows():
        p = str(r.get("patient", "")).strip()
        if p and p.lower() not in ("nan", "none", "unknown", ""):
            banned_patients.add(p)

    # Filter human, valid resolution <= max_mpp, spots in [min_spots, max_spots_filter] (blocks giant 50k+ spot 8GB h5!)
    m_hum = df["species"].astype(str).str.contains("Homo", case=False, na=False)
    mpp_est = pd.to_numeric(df["pixel_size_um_estimated"], errors="coerce")
    spots = pd.to_numeric(df["spots_under_tissue"], errors="coerce")
    m_ok = m_hum & (spots >= min_spots) & (spots <= max_spots_filter) & (mpp_est > 0.05) & (mpp_est <= max_mpp)

    cand = df[m_ok].copy()
    keep_clean = [not _is_blacklisted_row(r, banned_patients) for _, r in cand.iterrows()]
    cand = cand[keep_clean].copy()

    if not include_non_cancer and "disease_state" in cand.columns:
        # Prefer cancer + diseased tissues, but keep diverse organs if needed
        is_ca = cand["disease_state"].astype(str).str.contains("Cancer|Tumor|Carcinoma", case=False, na=False)
        if int(is_ca.sum()) >= target_slides:
            cand = cand[is_ca].copy()

    # Exclude Heart (non-oncology muscle) if we already have plenty of oncology organs
    if "organ" in cand.columns:
        non_heart = cand[cand["organ"].astype(str).str.lower() != "heart"]
        if len(non_heart) >= target_slides:
            cand = non_heart.copy()

    # Round-robin organ-stratified selection prioritizing slides with 1000-4500 spots (rich tissue, compact h5)
    cand["_spot_score"] = np.abs(pd.to_numeric(cand["spots_under_tissue"], errors="coerce").fillna(1500) - 2200.0)
    cand = cand.sort_values(["organ", "_spot_score", "id"]).reset_index(drop=True)

    org_groups = {org: list(g.index) for org, g in cand.groupby("organ", sort=True)}
    org_order = sorted(org_groups.keys(), key=lambda o: -len(org_groups[o]))
    picked_idxs: list[int] = []
    ptrs = {o: 0 for o in org_order}
    while len(picked_idxs) < min(target_slides, len(cand)):
        progressed = False
        for o in org_order:
            if ptrs[o] < len(org_groups[o]):
                picked_idxs.append(org_groups[o][ptrs[o]])
                ptrs[o] += 1
                progressed = True
                if len(picked_idxs) >= target_slides:
                    break
        if not progressed:
            break

    sel = cand.loc[picked_idxs].reset_index(drop=True)

    # HARD ZERO-LEAKAGE ASSERTION
    sel_sids = set(sel["id"].astype(str))
    sel_pats = {
        str(p).strip() for p in sel["patient"].tolist()
        if str(p).strip().lower() not in ("nan", "none", "unknown", "")
    }
    assert len(sel_sids & BLACKLIST_SLIDE_IDS) == 0, f"LEAKAGE DETECTED in slide IDs: {sel_sids & BLACKLIST_SLIDE_IDS}"
    assert len(sel_pats & banned_patients) == 0, f"LEAKAGE DETECTED in patients: {sel_pats & banned_patients}"
    return sel, banned_patients


def _download_one_h5(args_t: tuple[str, Path, str]) -> tuple[str, str | None, str | None]:
    sid, out_dir, token = args_t
    from huggingface_hub import hf_hub_download

    dst = out_dir / f"{sid}.h5"
    if dst.exists() and dst.stat().st_size > 100_000:
        return sid, str(dst), None

    for att in range(5):
        try:
            p = hf_hub_download(
                repo_id="MahmoodLab/hest",
                filename=f"patches/{sid}.h5",
                repo_type="dataset",
                local_dir=str(out_dir.parent),
                token=(token or None),
            )
            p_path = Path(p)
            if p_path.exists() and p_path.stat().st_size > 100_000:
                return sid, str(p_path), None
        except Exception as exc:
            if att == 4:
                return sid, None, f"{type(exc).__name__}: {exc}"
            time.sleep(min(12.0, 2.0 * (att + 1)))
    return sid, None, "download_failed"


def _process_one_h5_morph6(args_t: tuple[str, str, int]) -> dict | None:
    """CPU worker: verify (N,224,224,3) uint8 H5, subsample up to max_spots, compute exact morph6 + QC."""
    sid, h5_path, max_spots = args_t
    try:
        with h5py.File(h5_path, "r") as hf:
            img_key = next((k for k in ("img", "imgs", "images") if k in hf), None)
            if img_key is None:
                return None
            ds = hf[img_key]
            if ds.ndim != 4 or ds.shape[1:] != (224, 224, 3):
                return None
            n_tot = int(ds.shape[0])
            if n_tot < 200:
                return None
            if n_tot > max_spots:
                rng = np.random.default_rng(abs(hash(sid)) % (2**32))
                sel_rows = np.sort(rng.choice(n_tot, size=max_spots, replace=False)).astype(np.int32)
            else:
                sel_rows = np.arange(n_tot, dtype=np.int32)

            # Read in contiguous chunks for fast HDF5 I/O
            m6_chunks, keep_chunks = [], []
            for st in range(0, len(sel_rows), 512):
                r_sub = sel_rows[st:st + 512]
                b0, b1 = int(r_sub[0]), int(r_sub[-1]) + 1
                if (b1 - b0) <= 1024:
                    slab = np.asarray(ds[b0:b1], dtype=np.uint8)
                    imgs = slab[r_sub - b0]
                else:
                    imgs = np.stack([np.asarray(ds[int(ri)], dtype=np.uint8) for ri in r_sub], axis=0)
                m8, kp = compute_morph8_and_qc(imgs, max_ink_frac=0.08, min_tissue_frac=0.15, min_sharpness=8.0, chunk_size=256)
                m6_chunks.append(m8[:, :6].astype(np.float32))
                keep_chunks.append(kp)

        m6_all = np.vstack(m6_chunks)
        kp_all = np.concatenate(keep_chunks)
        fin = np.all(np.isfinite(m6_all), axis=1)
        valid = kp_all & fin
        if int(valid.sum()) < 150:
            # Fallback to finite rows if slide is lightly stained
            valid = fin
        if int(valid.sum()) < 150:
            return None

        return {
            "slide_id": sid,
            "h5_path": str(h5_path),
            "img_key": img_key,
            "row_idx": sel_rows[valid].astype(np.int32),
            "morph6": m6_all[valid].astype(np.float32),
        }
    except Exception:
        return None


def build_local_coad32_smoke_index(out_dir: Path) -> Path:
    """Build a fast local smoke-test index directly from the 32 COADREAD training slides (zero downloads)."""
    root = THIS_DIR.parent
    h5_dir = root / "data_cache" / "nm_pilot" / "hest_coadread_patches" / "patches"
    if not h5_dir.exists():
        raise FileNotFoundError(f"Local COADREAD h5 directory not found: {h5_dir}")

    h5_files = sorted(p for p in h5_dir.glob("*.h5") if p.stem not in BLACKLIST_SLIDE_IDS)
    assert len(h5_files) >= 30, f"Expected >=30 non-test COADREAD h5 slides, got {len(h5_files)}"
    assert all(p.stem not in BLACKLIST_SLIDE_IDS for p in h5_files)

    print(f"[Smoke Index] Processing {len(h5_files)} local COADREAD training slides (0 test overlap)...", flush=True)
    records = []
    for p in h5_files[:16]:  # 16 slides is plenty for fast 15-step smoke test!
        rec = _process_one_h5_morph6((p.stem, str(p), 512))
        if rec is not None:
            rec["organ"] = "Bowel"
            rec["patient_id"] = f"COAD_{p.stem}"
            records.append(rec)

    return _save_master_index(records, out_dir, banned_overlap=0)


def _save_master_index(records: list[dict], out_dir: Path, banned_overlap: int) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    idx_path = out_dir / "scratch_train_index.npz"

    slide_ids = np.array([r["slide_id"] for r in records], dtype=str)
    patient_ids = np.array([r.get("patient_id", r["slide_id"]) for r in records], dtype=str)
    organs = np.array([r.get("organ", "Unknown") for r in records], dtype=str)
    h5_paths = np.array([r["h5_path"] for r in records], dtype=str)
    img_keys = np.array([r["img_key"] for r in records], dtype=str)

    offsets = [0]
    row_cat, m6_cat = [], []
    for r in records:
        row_cat.append(r["row_idx"].astype(np.int32))
        m6_cat.append(r["morph6"].astype(np.float32))
        offsets.append(offsets[-1] + len(r["row_idx"]))

    all_rows = np.concatenate(row_cat, axis=0)
    all_m6 = np.vstack(m6_cat)
    assert np.all(np.isfinite(all_m6)), "Non-finite morph6 detected!"
    assert len(set(slide_ids.tolist()) & BLACKLIST_SLIDE_IDS) == 0, "LEAKAGE DETECTED before saving index!"

    np.savez_compressed(
        idx_path,
        slide_ids=slide_ids,
        patient_ids=patient_ids,
        organs=organs,
        h5_paths=h5_paths,
        img_keys=img_keys,
        offsets=np.asarray(offsets, dtype=np.int64),
        row_idx=all_rows,
        morph6=all_m6,
    )

    org_counts = pd.Series(organs).value_counts().to_dict()
    manifest = {
        "n_slides": int(len(records)),
        "n_patches_total": int(len(all_rows)),
        "min_spots_per_slide": int(min(len(r["row_idx"]) for r in records)),
        "median_spots_per_slide": int(np.median([len(r["row_idx"]) for r in records])),
        "organ_distribution": {str(k): int(v) for k, v in org_counts.items()},
        "test_overlap_count": int(banned_overlap),
        "index_path": str(idx_path),
    }
    (out_dir / "scratch_train_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n=== [SCRATCH TRAIN INDEX SAVED -> {idx_path}] ===", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)
    return idx_path


def fetch_public_eval_assets(eval_dir: Path, dl_workers: int = 6) -> None:
    """Download public COADREAD 40 .h5 + Kather CRC-VAL-HE-7K / mini-NCTCRCHE100K directly on cloud CPU (~3 min)."""
    from huggingface_hub import get_token, hf_hub_download

    tok = os.environ.get("HF_TOKEN", "").strip() or (get_token() or "")
    coad_dir = eval_dir / "coadread_h5"
    kather_dir = eval_dir / "kather"
    hf_cache = eval_dir / "_hf_cache"
    coad_dir.mkdir(parents=True, exist_ok=True)
    kather_dir.mkdir(parents=True, exist_ok=True)
    hf_cache.mkdir(parents=True, exist_ok=True)

    coad40_ids = [f"MISC{i}" for i in range(35, 74)] + ["TENX152"]
    print(f"[Phase 2 Eval] Fetching {len(coad40_ids)} public COADREAD .h5 slides -> {coad_dir}...", flush=True)

    def _dl_eval_h5(sid: str) -> tuple[str, bool]:
        dst = coad_dir / f"{sid}.h5"
        if dst.exists() and dst.stat().st_size > 100_000:
            return sid, True
        for att in range(5):
            try:
                p = Path(
                    hf_hub_download(
                        "MahmoodLab/hest",
                        f"patches/{sid}.h5",
                        repo_type="dataset",
                        cache_dir=str(hf_cache),
                        token=(tok or None),
                    )
                )
                if not dst.exists():
                    try:
                        os.symlink(p, dst)
                    except OSError:
                        import shutil
                        shutil.copy2(p, dst)
                return sid, True
            except Exception:
                time.sleep(min(10.0, 2.0 * (att + 1)))
        return sid, False

    ok = 0
    with ThreadPoolExecutor(max_workers=dl_workers) as pool:
        for sid, res in pool.map(_dl_eval_h5, coad40_ids):
            ok += int(res)
    assert ok == len(coad40_ids), f"Only fetched {ok}/{len(coad40_ids)} COADREAD eval .h5 slides!"

    print(f"[Phase 2 Eval] Fetching Kather mini-NCTCRCHE100K & CRC-VAL-HE-7K.tar.gz -> {kather_dir}...", flush=True)
    for pq_n in ("train-00000-of-00001.parquet", "validation-00000-of-00001.parquet"):
        dst = kather_dir / pq_n
        if not dst.exists():
            p = Path(
                hf_hub_download(
                    "junyeong-nero/mini-NCTCRCHE100K",
                    f"data/{pq_n}",
                    repo_type="dataset",
                    cache_dir=str(hf_cache),
                    token=(tok or None),
                )
            )
            try:
                os.symlink(p, dst)
            except OSError:
                import shutil
                shutil.copy2(p, dst)
    tar_dst = kather_dir / "CRC-VAL-HE-7K.tar.gz"
    if not tar_dst.exists():
        p = Path(
            hf_hub_download(
                "DykeF/NCTCRCHE100K",
                "CRC-VAL-HE-7K.tar.gz",
                repo_type="dataset",
                cache_dir=str(hf_cache),
                token=(tok or None),
            )
        )
        try:
            os.symlink(p, tar_dst)
        except OSError:
            import shutil
            shutil.copy2(p, tar_dst)
    print(f"[Phase 2 Eval] All public eval assets ready in {eval_dir}!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare Zero-Leakage Multi-Organ HEST `.h5` Pool + 6D `morph6` Index")
    ap.add_argument("--out_dir", type=str, required=True, help="Local NVMe output directory (e.g. ./work/hest_train)")
    ap.add_argument("--eval_dir", type=str, default="", help="If set with --fetch_eval_public, downloads COAD40 .h5 + Kather into eval_dir")
    ap.add_argument("--fetch_eval_public", action="store_true", help="Also download public COAD40 .h5 + Kather into --eval_dir on cloud CPU")
    ap.add_argument("--target_slides", type=int, default=200)
    ap.add_argument("--min_spots", type=int, default=500)
    ap.add_argument("--max_spots_filter", type=int, default=12000, help="Skip giant 50k+ spot Xenium .h5 (6-10 GB single file)")
    ap.add_argument("--max_spots_per_slide", type=int, default=2500)
    ap.add_argument("--max_mpp", type=float, default=0.55)
    ap.add_argument("--dl_workers", type=int, default=6)
    ap.add_argument("--cpu_workers", type=int, default=8)
    ap.add_argument("--local_coad32_smoke", action="store_true", help="Build fast local smoke index from 16 COADREAD train slides")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if args.local_coad32_smoke:
        build_local_coad32_smoke_index(out_dir)
        return
    if args.fetch_eval_public:
        assert args.eval_dir, "--fetch_eval_public requires --eval_dir"
        fetch_public_eval_assets(Path(args.eval_dir), dl_workers=args.dl_workers)

    from huggingface_hub import get_token, hf_hub_download

    tok = os.environ.get("HF_TOKEN", "").strip() or (get_token() or "")
    out_dir.mkdir(parents=True, exist_ok=True)
    patches_dir = out_dir / "patches"
    patches_dir.mkdir(parents=True, exist_ok=True)

    print("[Phase 2] Fetching MahmoodLab/hest HEST_v1_3_0.csv metadata...", flush=True)
    try:
        csv_p = hf_hub_download("MahmoodLab/hest", "HEST_v1_3_0.csv", repo_type="dataset", token=(tok or None))
    except Exception:
        csv_p = hf_hub_download("MahmoodLab/hest", "HEST_v1_1_0.csv", repo_type="dataset", token=(tok or None))
    df = pd.read_csv(csv_p)

    sel_df, banned_pats = _select_stratified_hest_slides(
        df,
        target_slides=args.target_slides,
        min_spots=args.min_spots,
        max_spots_filter=args.max_spots_filter,
        max_mpp=args.max_mpp,
    )
    print(
        f"[Phase 2] Selected {len(sel_df)} clean human slides (mpp<={args.max_mpp}, spots>={args.min_spots}, test_overlap=0):\n"
        f"  Organs: {sel_df['organ'].value_counts().to_dict()}",
        flush=True,
    )

    t0 = time.time()
    dl_tasks = [(str(sid), patches_dir, tok) for sid in sel_df["id"].astype(str).tolist()]
    dl_ok: dict[str, str] = {}
    dl_fail: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=args.dl_workers) as pool:
        futs = [pool.submit(_download_one_h5, t) for t in dl_tasks]
        for idx, fut in enumerate(as_completed(futs), 1):
            sid, path_s, err = fut.result()
            if path_s is not None:
                dl_ok[sid] = path_s
            else:
                dl_fail.append((sid, str(err)))
            if idx % 20 == 0 or idx == len(dl_tasks):
                print(f"  [Download {idx:3d}/{len(dl_tasks)}] ok={len(dl_ok)} fail={len(dl_fail)} ({time.time()-t0:.1f}s)", flush=True)

    meta_lu = {str(r["id"]): (str(r.get("organ", "Unknown")), str(r.get("patient", r["id"]))) for _, r in sel_df.iterrows()}
    proc_tasks = [(sid, p, args.max_spots_per_slide) for sid, p in sorted(dl_ok.items())]
    print(f"[Phase 2] Computing 6D morph6 & QC across {len(proc_tasks)} slides using {args.cpu_workers} CPU workers...", flush=True)
    t1 = time.time()
    records: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.cpu_workers) as pool:
        futs = [pool.submit(_process_one_h5_morph6, t) for t in proc_tasks]
        for idx, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            if rec is not None:
                org, pat = meta_lu[rec["slide_id"]]
                rec["organ"] = org
                rec["patient_id"] = pat
                records.append(rec)
            if idx % 25 == 0 or idx == len(proc_tasks):
                print(f"  [Morph6 {idx:3d}/{len(proc_tasks)}] kept={len(records)} ({time.time()-t1:.1f}s)", flush=True)

    records.sort(key=lambda r: r["slide_id"])
    assert len(records) > 0, "Zero valid HEST slides processed!"
    _save_master_index(records, out_dir, banned_overlap=0)


if __name__ == "__main__":
    main()
