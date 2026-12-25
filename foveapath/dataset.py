"""Worker-safe multi-slide HDF5 / RAM-disk IterableDataset and hard zero-leakage blacklist."""

from __future__ import annotations

from pathlib import Path
import time

import h5py
import numpy as np
import torch
from torch.utils.data import IterableDataset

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
    "CRC01", "CRC02", "CRC03", "CRC04", "CRC05", "CRC06",
    "Visium_HD_Human_Lung_Cancer",
    "Visium_HD_Human_Pancreas",
    "Visium_HD_Human_Colon",
)


class SingleSlideH5IterableDataset(IterableDataset):
    """Yields exact multi-slide (S x M) batches with worker-local lazy HDF5 or /dev/shm mmap loading."""

    def __init__(
        self,
        index_npz: str | Path,
        spots_per_slide: int = 128,
        slides_per_batch: int = 4,
        steps_total: int = 12000,
        seed: int = 42,
        shm_npy_path: str | Path = "/dev/shm/hest_patches_u8.npy",
    ) -> None:
        super().__init__()
        self.index_npz = Path(index_npz)
        self.spots_per_slide = int(spots_per_slide)
        self.slides_per_batch = int(max(1, slides_per_batch))
        self.steps_total = int(steps_total)
        self.seed = int(seed)
        self.shm_npy_path = Path(shm_npy_path)

        with np.load(self.index_npz, allow_pickle=False) as z:
            self.slide_ids = [str(s) for s in z["slide_ids"].tolist()]
            self.h5_paths = [str(s) for s in z["h5_paths"].tolist()]
            self.img_keys = [str(s) for s in z["img_keys"].tolist()]
            self.offsets = np.asarray(z["offsets"], dtype=np.int64)
            self.row_idx = np.asarray(z["row_idx"], dtype=np.int32)
            self.morph6 = np.asarray(z["morph6"], dtype=np.float32)

        self.n_slides = len(self.slide_ids)
        assert self.n_slides > 0, f"Empty index: {index_npz}"
        overlap = set(self.slide_ids) & BLACKLIST_SLIDE_IDS
        assert not overlap, f"ZERO-LEAKAGE VIOLATION: blacklisted slides in training index: {sorted(overlap)}"

        counts = np.diff(self.offsets).astype(np.float64)
        w = np.sqrt(np.maximum(counts, 1.0))
        self.slide_probs = w / w.sum()

    def _read_slide_spots(self, handles: dict[int, h5py.File], s_i: int, local_idx: np.ndarray) -> np.ndarray:
        if s_i not in handles:
            if len(handles) >= 64:
                old_k = next(iter(handles))
                try:
                    handles.pop(old_k).close()
                except Exception:
                    pass
            handles[s_i] = h5py.File(self.h5_paths[s_i], "r")

        ds = handles[s_i][self.img_keys[s_i]]
        off0 = int(self.offsets[s_i])
        rows = self.row_idx[off0 + local_idx]
        uniq, inv = np.unique(rows, return_inverse=True)
        n_u = len(uniq)
        out_u = np.empty((n_u, 224, 224, 3), dtype=np.uint8)
        i = 0
        while i < n_u:
            b0 = int(uniq[i])
            j = i + 1
            while j < n_u and (j - i) < 128 and (int(uniq[j]) - b0 + 1) <= 512:
                j += 1
            b1 = int(uniq[j - 1]) + 1
            slab = np.asarray(ds[b0:b1], dtype=np.uint8)
            out_u[i:j] = slab[uniq[i:j] - b0]
            i = j
        return out_u[inv]

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        rng = np.random.default_rng(self.seed + 1009 * wid + int(time.time() * 1000) % 997)
        mm_arr = np.load(str(self.shm_npy_path), mmap_mode="r") if (self.shm_npy_path.exists() and len(self.offsets) > 1) else None
        if mm_arr is not None and mm_arr.shape[0] != int(self.offsets[-1]):
            mm_arr = None
        handles: dict[int, h5py.File] = {}
        n_spb = min(self.slides_per_batch, self.n_slides)
        try:
            while True:
                s_ids = rng.choice(self.n_slides, size=n_spb, replace=(self.n_slides < n_spb), p=self.slide_probs)
                img_parts, m6_parts = [], []
                for s_i in s_ids:
                    s_int = int(s_i)
                    off0, off1 = int(self.offsets[s_int]), int(self.offsets[s_int + 1])
                    n_sp = off1 - off0
                    replace = n_sp < self.spots_per_slide
                    loc = rng.choice(n_sp, size=self.spots_per_slide, replace=replace)
                    if mm_arr is not None:
                        img_parts.append(np.array(mm_arr[off0 + loc], dtype=np.uint8, copy=True))
                    else:
                        img_parts.append(self._read_slide_spots(handles, s_int, loc))
                    m6_parts.append(self.morph6[off0 + loc].copy())
                imgs = np.concatenate(img_parts, axis=0) if len(img_parts) > 1 else img_parts[0]
                m6 = np.concatenate(m6_parts, axis=0) if len(m6_parts) > 1 else m6_parts[0]
                yield torch.from_numpy(imgs), torch.from_numpy(m6), n_spb
        finally:
            for fh in handles.values():
                try:
                    fh.close()
                except Exception:
                    pass
