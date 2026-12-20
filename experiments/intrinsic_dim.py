"""Intrinsic dimension estimation on frozen SEMASIA representations (r << m << d).

Estimates the intrinsic manifold dimension m of frozen ResNet-18 (d=512) and
MobileNetV3-Small (d=1024) test representations on CIFAR-100 (n=10,000) and
ImageNet-1K (n=20,000) using three complementary non-parametric estimators:
  1. TwoNN (Facco et al., Sci. Rep. 2017): MLE and 90%-trimmed regression;
  2. Levina-Bickel MLE (NeurIPS 2004) with MacKay-Ghahramani harmonic correction
     for k in {10, 20, 32};
  3. Local PCA spectral participation rank and 90%/95% energy dimensions (k=64),
     plus global PCA participation rank for ambient reference.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch

from feature_splits import load, MOBILE, RESNET


def knn_distances_gpu(x_np, k_max=64, batch_size=2048):
    """Exact squared-Euclidean top-(k_max+1) neighbor distances and indices on GPU."""
    x = torch.as_tensor(x_np, device="cuda", dtype=torch.float32)
    n = x.shape[0]
    dists = np.empty((n, k_max), dtype=np.float64)
    indices = np.empty((n, k_max), dtype=np.int64)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        d = torch.cdist(x[start:end], x, p=2.0)
        # Mask self-distances so exact duplicates or self don't take rank 0
        row_idx = torch.arange(start, end, device="cuda")
        d[torch.arange(end - start, device="cuda"), row_idx] = float("inf")
        vals, idx = torch.topk(d, k=k_max, dim=1, largest=False, sorted=True)
        dists[start:end] = vals.cpu().numpy()
        indices[start:end] = idx.cpu().numpy()
    return dists, indices


def twonn_estimate(dists):
    """TwoNN intrinsic dimension: MLE and Facco et al. 90%-trimmed linear fit."""
    r1 = dists[:, 0]
    r2 = dists[:, 1]
    valid = (r1 > 1e-12) & (r2 > r1)
    mu = r2[valid] / r1[valid]
    log_mu = np.log(mu)
    # Exact Pareto MLE
    m_mle = float(len(log_mu) / np.sum(log_mu))
    # Facco et al. trimmed empirical CDF linear fit (drop top 10% largest mu)
    order = np.sort(mu)
    n = len(order)
    f_emp = np.arange(1, n + 1, dtype=np.float64) / (n + 1.0)
    keep = int(0.90 * n)
    x_reg = np.log(order[:keep])
    y_reg = -np.log(1.0 - f_emp[:keep])
    # Through-origin least squares slope
    m_reg90 = float(np.dot(x_reg, y_reg) / np.dot(x_reg, x_reg))
    return dict(mle=m_mle, reg90=m_reg90, valid_fraction=float(valid.mean()))


def levina_bickel_estimate(dists, ks=(10, 20, 32)):
    """Levina-Bickel local MLE (arithmetic mean and MacKay-Ghahramani harmonic mean)."""
    out = {}
    for k in ks:
        rk = dists[:, k - 1 : k]
        rj = dists[:, : k - 1]
        valid = (rj[:, 0] > 1e-12) & (rk[:, 0] > rj[:, -1])
        ratios = np.log(rk[valid] / rj[valid])
        inv_m_local = ratios.mean(axis=1)  # 1 / m_hat(x_i)
        m_local = 1.0 / np.maximum(inv_m_local, 1e-12)
        out[str(k)] = dict(
            mle_mean=float(m_local.mean()),
            mle_median=float(np.median(m_local)),
            harmonic_mg=float(1.0 / inv_m_local.mean()),
        )
    return out


def local_and_global_pca(x_np, indices, k_pca=64, n_probe=2048, seed=20261219):
    """Local PCA spectral participation rank and variance dimensions + global PCA."""
    rng = np.random.default_rng(seed)
    n, d = x_np.shape
    probe = rng.choice(n, size=min(n_probe, n), replace=False)
    x_gpu = torch.as_tensor(x_np, device="cuda", dtype=torch.float32)

    # Global PCA via covariance eigenvalues
    xc = x_gpu - x_gpu.mean(dim=0, keepdim=True)
    cov = (xc.T @ xc) / (n - 1)
    g_eigs = torch.linalg.eigvalsh(cov).clamp_min(0).flip(0).cpu().numpy()
    g_pr = float((g_eigs.sum() ** 2) / np.maximum((g_eigs ** 2).sum(), 1e-30))
    g_cum = np.cumsum(g_eigs) / np.maximum(g_eigs.sum(), 1e-30)
    g_d90 = int(np.searchsorted(g_cum, 0.90) + 1)
    g_d95 = int(np.searchsorted(g_cum, 0.95) + 1)

    # Local PCA on k_pca nearest neighbors
    pr_list, d90_list, d95_list = [], [], []
    batch = 256
    for s in range(0, len(probe), batch):
        sub = probe[s : s + batch]
        nbrs = torch.as_tensor(indices[sub, :k_pca], device="cuda", dtype=torch.long)
        patches = x_gpu[nbrs]  # (B, k_pca, d)
        patches = patches - patches.mean(dim=1, keepdim=True)
        # Gram matrix (B, k_pca, k_pca) has same nonzero eigenvalues as covariance
        gram = torch.bmm(patches, patches.transpose(1, 2))
        eigs = torch.linalg.eigvalsh(gram).clamp_min(0).flip(1).cpu().numpy()
        pr = (eigs.sum(axis=1) ** 2) / np.maximum((eigs ** 2).sum(axis=1), 1e-30)
        cum = np.cumsum(eigs, axis=1) / np.maximum(eigs.sum(axis=1, keepdims=True), 1e-30)
        d90 = (cum < 0.90).sum(axis=1) + 1
        d95 = (cum < 0.95).sum(axis=1) + 1
        pr_list.append(pr)
        d90_list.append(d90)
        d95_list.append(d95)

    pr_all = np.concatenate(pr_list)
    d90_all = np.concatenate(d90_list)
    d95_all = np.concatenate(d95_list)
    return dict(
        global_participation_rank=g_pr,
        global_dim_90=g_d90,
        global_dim_95=g_d95,
        local_k=k_pca,
        local_participation_rank_mean=float(pr_all.mean()),
        local_participation_rank_median=float(np.median(pr_all)),
        local_dim_90_mean=float(d90_all.mean()),
        local_dim_95_mean=float(d95_all.mean()),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    results = {}
    csv_rows = []
    for dataset in ("cifar100", "imagenet-1k"):
        for model in (RESNET, MOBILE):
            splits = load(dataset, model)
            test_x, _, _ = splits["test"]
            # Normalize to unit sphere (matching Paper 1's unit-feature representation)
            norms = np.linalg.norm(test_x, axis=1, keepdims=True)
            unit_x = test_x / np.maximum(norms, 1e-12)
            n, d = unit_x.shape

            dists, indices = knn_distances_gpu(unit_x, k_max=64)
            twonn = twonn_estimate(dists)
            lb = levina_bickel_estimate(dists, ks=(10, 20, 32))
            pca = local_and_global_pca(unit_x, indices, k_pca=64)

            key = f"{dataset}__{model}"
            results[key] = dict(
                dataset=dataset,
                model=model,
                n_test=int(n),
                ambient_dim=int(d),
                twonn=twonn,
                levina_bickel=lb,
                pca=pca,
            )
            row = dict(
                dataset=dataset,
                model=model,
                n_test=n,
                ambient_dim=d,
                twonn_mle=round(twonn["mle"], 2),
                twonn_reg90=round(twonn["reg90"], 2),
                lb_k10_mg=round(lb["10"]["harmonic_mg"], 2),
                lb_k20_mg=round(lb["20"]["harmonic_mg"], 2),
                lb_k32_mg=round(lb["32"]["harmonic_mg"], 2),
                lb_k20_mean=round(lb["20"]["mle_mean"], 2),
                local_pca_pr=round(pca["local_participation_rank_mean"], 2),
                local_pca_d90=round(pca["local_dim_90_mean"], 2),
                global_pca_pr=round(pca["global_participation_rank"], 2),
                global_pca_d90=pca["global_dim_90"],
            )
            csv_rows.append(row)
            print(
                f"{dataset:12s} {model:22s} d={d:4d} | "
                f"TwoNN={twonn['reg90']:.2f} (MLE {twonn['mle']:.2f}) | "
                f"LB20-MG={lb['20']['harmonic_mg']:.2f} | "
                f"LocPCA-PR={pca['local_participation_rank_mean']:.2f} "
                f"(90%={pca['local_dim_90_mean']:.1f}) | "
                f"GlobPCA-PR={pca['global_participation_rank']:.1f}",
                flush=True,
            )

    (args.out / "intrinsic_dim.json").write_text(json.dumps(results, indent=2))
    with (args.out / "intrinsic_dim.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"Saved results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
