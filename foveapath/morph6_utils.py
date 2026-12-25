"""Standalone NumPy/SciPy/PyTorch utilities for From-Scratch ViT-S/16 Pretraining & Evaluation.

Zero external PathoSpatial repo dependencies so the `scratch_retrain/` bundle runs cleanly
on any fresh Linux H800 cloud container with standard PyTorch + timm + h5py + scipy + sklearn.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy import stats
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

# Exact Ruifrok-Johnston H&E optical density inverse unmixing matrix (identical to PathoSpatial)
_HE_MATRIX = np.array(
    [
        [0.650, 0.704, 0.286],  # Hematoxylin
        [0.072, 0.990, 0.105],  # Eosin
        [0.268, 0.570, 0.776],  # Residual orthogonal basis
    ],
    dtype=np.float64,
)
_HE_MATRIX = _HE_MATRIX / np.linalg.norm(_HE_MATRIX, axis=1, keepdims=True)
_HE_INV = np.linalg.inv(_HE_MATRIX).astype(np.float32)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _rgb_to_hsv_vec(rgb01: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r, g, b = rgb01[..., 0], rgb01[..., 1], rgb01[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    s = np.where(cmax > 1e-8, delta / np.maximum(cmax, 1e-8), 0.0)
    h = np.zeros_like(cmax)
    nz = delta > 1e-8
    mr = nz & (cmax == r)
    mg = nz & (cmax == g)
    mb = nz & (cmax == b)
    h[mr] = 60.0 * (((g[mr] - b[mr]) / delta[mr]) % 6.0)
    h[mg] = 60.0 * (((b[mg] - r[mg]) / delta[mg]) + 2.0)
    h[mb] = 60.0 * (((r[mb] - g[mb]) / delta[mb]) + 4.0)
    return h, s, cmax


def compute_morph8_and_qc(
    patches_u8: np.ndarray,
    *,
    max_ink_frac: float = 0.05,
    min_tissue_frac: float = 0.20,
    min_sharpness: float = 10.0,
    chunk_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact 8D Beer-Lambert morph_qc (first 6 cols = morph6) and boolean QC keep mask."""
    n = len(patches_u8)
    morph = np.zeros((n, 8), dtype=np.float32)
    keep = np.zeros(n, dtype=bool)
    for st in range(0, n, chunk_size):
        arr = np.asarray(patches_u8[st:st + chunk_size], dtype=np.uint8)
        bsz = len(arr)
        rgb01 = arr.astype(np.float32) / 255.0
        gray255 = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]

        od = -np.log10(np.clip(rgb01, 1.0 / 255.0, 1.0))
        he_conc = np.maximum(od @ _HE_INV, 0.0)
        od_h, od_e = he_conc[..., 0], he_conc[..., 1]

        hue, sat, val = _rgb_to_hsv_vec(rgb01)
        rgb255 = rgb01 * 255.0
        rgb_spread = np.max(rgb255, axis=-1) - np.min(rgb255, axis=-1)
        rgb_mean = np.mean(rgb255, axis=-1)

        colored_ink = ((sat > 0.35) & (hue >= 75.0) & (hue <= 245.0) & (val < 0.92)) | (
            (sat > 0.75) & ((hue < 40.0) | (hue > 345.0))
        )
        black_ink = (rgb_mean < 45.0) & (rgb_spread < 20.0)
        ink_mask = colored_ink | black_ink
        luminal_mask = (rgb_mean > 222.0) & (sat < 0.12) & (~ink_mask)
        tissue_mask = (~ink_mask) & (~luminal_mask)

        ink_frac = ink_mask.mean(axis=(1, 2)).astype(np.float32)
        lum_frac = luminal_mask.mean(axis=(1, 2)).astype(np.float32)
        tis_frac = tissue_mask.mean(axis=(1, 2)).astype(np.float32)
        nuc_frac = (tissue_mask & (od_h > 0.35) & (od_h > 0.85 * od_e)).mean(axis=(1, 2)).astype(np.float32)

        lap = (
            gray255[:, :-2, 1:-1]
            + gray255[:, 2:, 1:-1]
            + gray255[:, 1:-1, :-2]
            + gray255[:, 1:-1, 2:]
            - 4.0 * gray255[:, 1:-1, 1:-1]
        )
        sharp = np.var(lap, axis=(1, 2)).astype(np.float32)

        h_m = np.zeros(bsz, dtype=np.float32)
        h_s = np.zeros(bsz, dtype=np.float32)
        e_m = np.zeros(bsz, dtype=np.float32)
        e_s = np.zeros(bsz, dtype=np.float32)
        bg_l = np.zeros(bsz, dtype=np.float32)
        for i in range(bsz):
            tm = tissue_mask[i]
            if np.any(tm):
                hv, ev = od_h[i][tm], od_e[i][tm]
                h_m[i], h_s[i] = float(hv.mean()), float(hv.std())
                e_m[i], e_s[i] = float(ev.mean()), float(ev.std())
            lm = luminal_mask[i]
            bg_l[i] = float(np.median(val[i][lm])) if np.any(lm) else float(np.percentile(val[i], 95))

        morph[st:st + bsz] = np.column_stack([h_m, h_s, e_m, e_s, nuc_frac, lum_frac, sharp, bg_l])
        keep[st:st + bsz] = (ink_frac <= max_ink_frac) & (tis_frac >= min_tissue_frac) & (sharp >= min_sharpness)
    return morph, keep


def compute_2x_spatial_context_features(
    features_1x: np.ndarray,
    coords_um: np.ndarray,
    radius_um: float = 150.0,
) -> np.ndarray:
    """Distance-weighted spatial neighborhood pooling (exact PathoSpatial 2x context)."""
    feats = np.asarray(features_1x, dtype=np.float32)
    coords = np.asarray(coords_um, dtype=np.float64)
    n, d = feats.shape
    if n == 0:
        return np.empty((0, d), dtype=np.float32)
    tree = cKDTree(coords)
    nbrs = tree.query_ball_point(coords, r=float(radius_um))
    out = np.empty_like(feats)
    sigma = max(float(radius_um) * 0.5, 1e-3)
    for i, js in enumerate(nbrs):
        if len(js) <= 1:
            out[i] = feats[i]
            continue
        js_arr = np.asarray(js, dtype=np.int64)
        dists = np.linalg.norm(coords[js_arr] - coords[i], axis=1)
        w = np.exp(-0.5 * (dists / sigma) ** 2)
        w_sum = float(w.sum())
        out[i] = (w[:, None].astype(np.float32) * feats[js_arr]).sum(axis=0) / max(w_sum, 1e-8)
    return out


# ==============================================================================
# Standalone FWL Compartment Projection & Fast GPU Ridge Evaluator
# ==============================================================================
def fit_stain_ref(morph_list: Sequence[np.ndarray], n_cols: int = 4) -> tuple[np.ndarray, np.ndarray]:
    mat = np.vstack([np.asarray(m, dtype=np.float64)[:, :n_cols] for m in morph_list])
    mu = np.nanmean(mat, axis=0)
    sd = np.maximum(np.nanstd(mat, axis=0), 1e-6)
    return mu, sd


def align_morph_to_ref(morph: np.ndarray, ref: tuple[np.ndarray, np.ndarray], n_cols: int = 4) -> np.ndarray:
    m = np.asarray(morph, dtype=np.float64).copy()
    mu_r, sd_r = ref
    sub = m[:, :n_cols]
    mu_s = np.nanmean(sub, axis=0)
    sd_s = np.maximum(np.nanstd(sub, axis=0), 1e-6)
    m[:, :n_cols] = (sub - mu_s) / sd_s * sd_r + mu_r
    return np.nan_to_num(m, nan=0.0, posinf=0.0, neginf=0.0)


class StandaloneMorphFitter:
    """5-cluster KMeans optical compartment basis Z_opt (pure NumPy fallback if sklearn absent)."""

    def __init__(self, n_clusters: int = 5, n_dims: int = 6, seed: int = 42) -> None:
        self.n_clusters = int(n_clusters)
        self.n_dims = int(n_dims)
        self.seed = int(seed)
        self.mu_: np.ndarray | None = None
        self.sd_: np.ndarray | None = None
        self.centers_: np.ndarray | None = None

    def fit(self, morph6: np.ndarray) -> "StandaloneMorphFitter":
        x = np.asarray(morph6, dtype=np.float64)[:, :self.n_dims]
        self.mu_ = x.mean(axis=0)
        self.sd_ = np.maximum(x.std(axis=0), 1e-6)
        xz = (x - self.mu_) / self.sd_
        try:
            from sklearn.cluster import KMeans

            km = KMeans(n_clusters=self.n_clusters, random_state=self.seed, n_init=10).fit(xz)
            self.centers_ = np.asarray(km.cluster_centers_, dtype=np.float64)
        except ImportError:
            from scipy.cluster.vq import kmeans2

            rng = np.random.default_rng(self.seed)
            init_c = xz[rng.choice(len(xz), size=self.n_clusters, replace=(len(xz) < self.n_clusters))]
            cents, _ = kmeans2(xz, init_c, minit="matrix", iter=30)
            self.centers_ = np.asarray(cents, dtype=np.float64)
        return self

    def transform_matrix(self, morph_aligned: np.ndarray) -> np.ndarray:
        assert self.mu_ is not None and self.sd_ is not None and self.centers_ is not None
        x = np.asarray(morph_aligned, dtype=np.float64)[:, :self.n_dims]
        xz = (x - self.mu_) / self.sd_
        d2 = np.sum((xz[:, None, :] - self.centers_[None, :, :]) ** 2, axis=-1)
        lbls = np.argmin(d2, axis=1)
        oh = np.eye(self.n_clusters, dtype=np.float64)[lbls]
        return oh


def project_within(Y: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Exact orthogonal FWL within-compartment residual: Y - Z (Z^+ Y)."""
    Yf = np.asarray(Y, dtype=np.float64)
    Zf = np.asarray(Z, dtype=np.float64)
    u, s, _ = np.linalg.svd(Zf, full_matrices=False)
    Q = u[:, s > 1e-8 * (s[0] if len(s) else 1.0)]
    return Yf - Q @ (Q.T @ Yf)


def col_pearson(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    a = np.asarray(A, dtype=np.float64)
    b = np.asarray(B, dtype=np.float64)
    ac = a - a.mean(axis=0, keepdims=True)
    bc = b - b.mean(axis=0, keepdims=True)
    num = np.sum(ac * bc, axis=0)
    den = np.sqrt(np.sum(ac ** 2, axis=0) * np.sum(bc ** 2, axis=0))
    return np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)


def spot_mean_cos(A: np.ndarray, B: np.ndarray) -> float:
    a = np.asarray(A, dtype=np.float64)
    b = np.asarray(B, dtype=np.float64)
    num = np.sum(a * b, axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    v = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)
    return float(np.mean(v))


def geom_metrics(X: np.ndarray, Z_opt: np.ndarray) -> dict[str, float]:
    """Exact PathoSpatial geometry audit: Shannon Erank, Rényi-2, alpha_pl, R^2(Z_opt)."""
    X64 = np.asarray(X, dtype=np.float64)
    Xc = X64 - X64.mean(axis=0, keepdims=True)
    tot_ss = float(np.sum(Xc ** 2))
    cov = (Xc.T @ Xc) / float(len(Xc))
    ev = np.sort(np.maximum(np.linalg.eigvalsh(cov), 0.0))[::-1]
    ev_pos = ev[ev > 1e-12]
    p = ev_pos / ev_pos.sum()
    shannon = float(np.exp(-np.sum(p * np.log(p))))
    renyi2 = float((ev_pos.sum() ** 2) / np.sum(ev_pos ** 2))
    k_max = min(64, len(ev_pos))
    ranks = np.log(np.arange(2, k_max + 1, dtype=np.float64))
    vals = np.log(np.maximum(ev_pos[1:k_max], 1e-15))
    alpha_pl = float(-stats.linregress(ranks, vals).slope)

    Zc = Z_opt - Z_opt.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(Zc, full_matrices=False)
    Q = u[:, s > 1e-8 * (s[0] if len(s) else 1.0)]
    r2_zopt = float(np.sum((Q.T @ Xc) ** 2) / max(tot_ss, 1e-12))
    return {"erank": shannon, "renyi2": renyi2, "alpha_pl": alpha_pl, "r2_zopt_pct": r2_zopt * 100.0}


class StandaloneFWLRidge:
    """Exact PathoSpatial GPU/CPU slide-grouped CV FWL Ridge decoder (100% matched to fit_fwl_ridge_fast_gpu).

    Critical normalization match:
      1. Globally standardize raw X on training slides first: Xt = (X_i - mu) / sd
      2. Within each slide i, project Xt and Y_i orthogonal to Z_i: Xp, Yp
      3. Accumulate equal-slide-weighted Gram matrices with w = 1.0 / N_i!
      4. Slide-grouped K-fold CV over lam_grid = (1e-2, 0.1, 1.0, 10.0, 50.0, 250.0, 1000.0, 5000.0)
         scoring mean per-slide within-slide Pearson.
    """

    def __init__(
        self,
        lam_grid: Sequence[float] = (1e-2, 0.1, 1.0, 10.0, 50.0, 250.0, 1000.0, 5000.0),
        n_folds: int = 3,
    ) -> None:
        self.lam_grid = tuple(float(v) for v in lam_grid)
        self.n_folds = int(n_folds)
        self.x_mu_: np.ndarray | None = None
        self.x_sd_: np.ndarray | None = None
        self.W_: np.ndarray | None = None
        self.b_: np.ndarray | None = None
        self.best_lam_: float = 10.0

    @staticmethod
    def _orthonormal_basis(Z: np.ndarray) -> np.ndarray:
        Z64 = np.asarray(Z, dtype=np.float64)
        u, s, _ = np.linalg.svd(Z64, full_matrices=False)
        if len(s) == 0:
            return np.zeros((Z64.shape[0], 0), dtype=np.float64)
        return u[:, s > 1e-8 * s[0]]

    def fit(
        self,
        X_list: Sequence[np.ndarray],
        Y_list: Sequence[np.ndarray],
        Z_list: Sequence[np.ndarray],
        device: str = "cuda",
    ) -> "StandaloneFWLRidge":
        dev = torch.device(device if torch.cuda.is_available() else "cpu")
        n_sl = len(X_list)
        X_t = [torch.from_numpy(np.asarray(x, dtype=np.float32)).to(dev) for x in X_list]
        Y_t = [torch.from_numpy(np.asarray(y, dtype=np.float32)).to(dev) for y in Y_list]
        Q_t = [torch.from_numpy(self._orthonormal_basis(z).astype(np.float32)).to(dev) for z in Z_list]

        D = X_t[0].shape[1]
        G = Y_t[0].shape[1]
        n_vec = [float(x.shape[0]) for x in X_t]
        x_sum = [x.sum(dim=0, dtype=torch.float64) for x in X_t]
        x_sq = [x.double().pow(2).sum(dim=0) for x in X_t]
        y_sum = [y.sum(dim=0, dtype=torch.float64) for y in Y_t]

        def _moments(idxs: list[int]):
            nt = sum(n_vec[i] for i in idxs)
            xm = sum(x_sum[i] for i in idxs) / nt
            ex2 = sum(x_sq[i] for i in idxs) / nt
            xs = torch.sqrt(torch.clamp(ex2 - xm * xm, min=0.0)).clamp(min=1e-6)
            ym = sum(y_sum[i] for i in idxs) / nt
            return xm.float().unsqueeze(0), xs.float().unsqueeze(0), ym.float().unsqueeze(0)

        def _accum(idxs: list[int], xm: torch.Tensor, xs: torch.Tensor):
            XtX = torch.zeros((D, D), dtype=torch.float64, device=dev)
            XtY = torch.zeros((D, G), dtype=torch.float64, device=dev)
            for i in idxs:
                w = 1.0 / max(X_t[i].shape[0], 1)
                Xt = (X_t[i] - xm) / xs
                Yt = Y_t[i]
                Qt = Q_t[i]
                if Qt.shape[1] > 0:
                    Xp = Xt - Qt @ (Qt.T @ Xt)
                    Yp = Yt - Qt @ (Qt.T @ Yt)
                else:
                    Xp, Yp = Xt, Yt
                XtX.addmm_(Xp.double().T, Xp.double(), alpha=w)
                XtY.addmm_(Xp.double().T, Yp.double(), alpha=w)
            XtX = 0.5 * (XtX + XtX.T)
            return XtX, XtY

        def _gpu_mean_pearson(A: torch.Tensor, B: torch.Tensor) -> float:
            Ac = A - A.mean(dim=0, keepdim=True)
            Bc = B - B.mean(dim=0, keepdim=True)
            num = (Ac * Bc).sum(dim=0)
            den = torch.sqrt(Ac.pow(2).sum(dim=0) * Bc.pow(2).sum(dim=0))
            val = den > 1e-12
            return float((num[val] / den[val]).mean().item()) if torch.any(val) else 0.0

        n_f = min(self.n_folds, max(2, n_sl))
        folds = [[i for i in range(n_sl) if i % n_f == f] for f in range(n_f)]
        folds = [fl for fl in folds if len(fl) > 0 and len(fl) < n_sl]
        eye_d = torch.eye(D, dtype=torch.float64, device=dev)

        if not folds:
            best_lam = self.lam_grid[len(self.lam_grid) // 2]
        else:
            scores = np.zeros(len(self.lam_grid), dtype=np.float64)
            for val_idxs in folds:
                val_set = set(val_idxs)
                tr_idxs = [i for i in range(n_sl) if i not in val_set]
                xm_f, xs_f, _ = _moments(tr_idxs)
                XtX_f, XtY_f = _accum(tr_idxs, xm_f, xs_f)

                val_prep = []
                for vi in val_idxs:
                    Xv = (X_t[vi] - xm_f) / xs_f
                    Yv = Y_t[vi]
                    Qv = Q_t[vi]
                    if Qv.shape[1] > 0:
                        Xp_v = Xv - Qv @ (Qv.T @ Xv)
                        Yp_v = Yv - Qv @ (Qv.T @ Yv)
                    else:
                        Xp_v, Yp_v = Xv, Yv
                    val_prep.append((Xp_v.double(), Yp_v.double()))

                for li, lam in enumerate(self.lam_grid):
                    W_f = torch.linalg.solve(XtX_f + lam * eye_d, XtY_f)
                    fold_r = float(np.mean([_gpu_mean_pearson(Yp_v, Xp_v @ W_f) for Xp_v, Yp_v in val_prep]))
                    scores[li] += fold_r / float(len(folds))
            best_lam = self.lam_grid[int(np.argmax(scores))]

        self.best_lam_ = float(best_lam)
        all_idxs = list(range(n_sl))
        xm_all, xs_all, ym_all = _moments(all_idxs)
        XtX_tot, XtY_tot = _accum(all_idxs, xm_all, xs_all)
        W_final = torch.linalg.solve(XtX_tot + best_lam * eye_d, XtY_tot).cpu().numpy()

        self.x_mu_ = xm_all.cpu().numpy().astype(np.float64)
        self.x_sd_ = xs_all.cpu().numpy().astype(np.float64)
        self.W_ = W_final.astype(np.float64)
        self.b_ = ym_all.cpu().numpy().astype(np.float64)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.W_ is not None and self.b_ is not None and self.x_mu_ is not None and self.x_sd_ is not None
        xs = (np.asarray(X, dtype=np.float64) - self.x_mu_) / self.x_sd_
        return xs @ self.W_ + self.b_
