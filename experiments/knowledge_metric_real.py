"""Real-feature verification of Theorem 2(ii) (knowledge metric term & sign flip)
and Corollary 2 (joint knowledge-task sign flip) on frozen SEMASIA representations.

Part A (High-resolution real posterior manifolds, r=1 and r=2):
  Uses real held-out CIFAR-100 (n=10,000) and ImageNet-1K (n=16,000) SEMASIA
  representations from ResNet-18 and MobileNetV3-Small. A real semantic macro-
  context K in {0, 1} is genuinely correlated with the c-way task Y (c=2 -> r=1;
  c=3 -> r=2) while keeping full support on the posterior simplex. We evaluate
  dual-certified GPU Blahut-Arimoto rate-distortion curves under four regimes:
    1. law_only:       w_K = 1 (pure statistical side information I(Q; K))
    2. coarser:        context coarsens resolution where likely (gain > I(Q; K))
    3. finer:          context refines resolution where likely (gain flips NEGATIVE!)
    4. bayes_update:   zero-parameter Bayesian posterior update phi_K(q_0), whose
                       exact Fisher-Rao Jacobian determinant is
                       (prod_i a_{K,i})^{1/2} / (sum_i a_{K,i} q_i)^{c/2}.

Part B (Real 2-D joint manifold, m=2, r=1, Corollary 2 sweep over eta):
  Pairs the real task posterior coordinate theta = 2 arcsin(sqrt(q_1)) with the
  leading task-null principal component z_perp of the frozen feature representation,
  and sweeps the joint fidelity weight eta to demonstrate positive-to-negative
  knowledge gain reversal on real visual features.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
import torch
from scipy.special import digamma
from scipy.spatial import cKDTree

from feature_splits import ROOT, load, MOBILE, RESNET
sys.path.insert(0, str(ROOT / "manifold_rd/research"))
from knowledge_cifar100 import calibrated_head


# ---------------------------------------------------------------------------
# GPU Dual-Certified Blahut-Arimoto (general cost matrix, conditional or not)
# ---------------------------------------------------------------------------

def solve_ba_cost_gpu(cost_gpu, betas, max_iter=2000, tol=5e-5):
    """Dual-certified BA on an n x n GPU float64 cost matrix with warm-started prior.
    Returns list of dicts with rate_bits, distortion, dual_bits, gap_bits.
    """
    n = cost_gpu.shape[0]
    row_min = cost_gpu.min(dim=1, keepdim=True).values
    c_shift = cost_gpu - row_min
    out = []
    prior = cost_gpu.new_full((n,), 1.0 / n)
    for beta in betas:
        bf = float(beta)
        kernel = torch.exp2(-bf * c_shift)
        # Warm-start from previous beta prior (blended slightly with uniform to avoid zero-support lock)
        prior = (0.98 * prior + 0.02 / n).clamp_min(1e-250)
        prior = prior / prior.sum()
        log_gain = cost_gpu.new_zeros(())
        for it in range(max_iter):
            z = kernel @ prior
            gain = (kernel.T @ z.reciprocal()) / n
            log_gain = gain.max().log2()
            if it % 20 == 0 and float(log_gain) <= tol:
                break
            if it + 1 < max_iter:
                prior = (prior * gain).clamp_min(1e-250)
                prior = prior / prior.sum()
        # Final exact evaluation
        z = kernel @ prior
        gain = (kernel.T @ z.reciprocal()) / n
        log_gain = gain.max().log2()
        marginal = (prior * gain).clamp_min(1e-300)
        distortion = cost_gpu.new_zeros(())
        for start in range(0, n, 1024):
            sl = slice(start, min(start + 1024, n))
            w = kernel[sl] * prior / z[sl, None]
            distortion = distortion + (w * cost_gpu[sl]).sum() / n
        dual = bf * row_min.mean() - z.log2().mean() - log_gain
        rate = (
            -bf * (distortion - row_min.mean())
            - z.log2().mean()
            + (marginal * (prior.log2() - marginal.log2())).sum()
        )
        gap = float((rate + bf * distortion - dual).clamp_min(0.0))
        out.append(
            dict(
                beta=bf,
                rate_bits=float(rate),
                distortion=float(distortion),
                dual_bits=float(dual),
                gap_bits=gap,
                iterations=it + 1,
            )
        )
        del kernel
    return out


def combine_conditional(probs, curves_per_k):
    """Combine per-context curves at matching slopes beta (Lemma 2(i))."""
    n_b = len(curves_per_k[0])
    combined = []
    for i in range(n_b):
        beta = curves_per_k[0][i]["beta"]
        rate = sum(p * c[i]["rate_bits"] for p, c in zip(probs, curves_per_k))
        dist = sum(p * c[i]["distortion"] for p, c in zip(probs, curves_per_k))
        dual = sum(p * c[i]["dual_bits"] for p, c in zip(probs, curves_per_k))
        gap = max(0.0, rate + beta * dist - dual)
        combined.append(
            dict(
                beta=beta,
                rate_bits=float(rate),
                distortion=float(dist),
                dual_bits=float(dual),
                gap_bits=float(gap),
            )
        )
    return combined


def bracket_at_d(points, d_target):
    """Exact [dual lower bound, time-sharing upper bound] in bits at distortion d_target."""
    # Dual lower bound: max_beta (dual_beta - beta * d_target)
    lo = max(p["dual_bits"] - p["beta"] * d_target for p in points)
    # Time-sharing upper bound: lower convex envelope of achievable (D, R)
    pts = sorted(points, key=lambda p: p["distortion"])
    ds = [p["distortion"] for p in pts]
    rs = [p["rate_bits"] for p in pts]
    if d_target < ds[0] or d_target > ds[-1]:
        return None
    # Linear interpolation on sorted points (upper bound by convexity)
    hi = float(np.interp(d_target, ds, rs))
    return float(lo), float(hi)


def kl_matrix_gpu(q_np, weights_row=None):
    """Pairwise KL_2(q_i || q_j) in bits on GPU, optionally scaled row-wise by weights_row."""
    p = torch.as_tensor(q_np, device="cuda", dtype=torch.float64).clamp_min(1e-12)
    p = p / p.sum(dim=1, keepdim=True)
    logp = p.log2()
    n = len(p)
    c = p.new_empty((n, n))
    for start in range(0, n, 512):
        sl = slice(start, min(start + 512, n))
        c[sl] = ((p[sl] * logp[sl]).sum(dim=1, keepdim=True) - p[sl] @ logp.T).clamp_min(0.0)
    if weights_row is not None:
        w = torch.as_tensor(weights_row, device="cuda", dtype=torch.float64)
        c.mul_(w[:, None])
    return c


# ---------------------------------------------------------------------------
# Continuous Mutual Information & Exact Fisher-Rao Bayes Metric Ratio
# ---------------------------------------------------------------------------

def ksg_mi_discrete_continuous(x_cont, k_disc, k_nn=15):
    """Ross (PLoS ONE 2014) exact kNN mutual information I_2(X_cont; K_disc) in bits."""
    x = np.asarray(x_cont, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    n = len(x)
    tree_all = cKDTree(x)
    vals, counts = np.unique(k_disc, return_counts=True)
    psi_n = digamma(n)
    mi_nats = 0.0
    for v, nv in zip(vals, counts):
        xv = x[k_disc == v]
        tree_v = cKDTree(xv)
        # k_nn-th nearest neighbor inside class v (exclude self -> index k_nn)
        radii, _ = tree_v.query(xv, k=k_nn + 1, p=np.inf)
        r = np.nextafter(radii[:, -1], 0.0)
        # Count neighbors within r in full dataset (excluding self)
        m_counts = np.array(
            [max(1, len(tree_all.query_ball_point(pt, rad, p=np.inf)) - 1) for pt, rad in zip(xv, r)],
            dtype=np.float64,
        )
        mi_nats += (nv / n) * (psi_n - digamma(nv) + digamma(k_nn) - np.mean(digamma(m_counts)))
    return float(max(0.0, mi_nats) / np.log(2.0))


def bayes_update_and_metric_term(q0, k_labels, a_ratios):
    """Apply exact Bayesian context update phi_k(q)_i = a_{k,i} q_i / Z_k(q).

    Returns:
      q_updated: (n, c) updated posteriors
      metric_bits: exact E[ 0.5 * log2 det(g_0^{-1} g_K) ]
                   = E[ 0.5 * sum_i log2 a_{K,i} - (c/2) * log2 Z_K(Q) ]
    """
    n, c = q0.shape
    q_upd = np.empty_like(q0)
    log2_sqrt_det = np.empty(n, dtype=np.float64)
    for k_val, a in a_ratios.items():
        mask = k_labels == k_val
        a_arr = np.asarray(a, dtype=np.float64)
        num = q0[mask] * a_arr[None, :]
        z = num.sum(axis=1, keepdims=True)
        q_upd[mask] = num / z
        log2_sqrt_det[mask] = 0.5 * np.sum(np.log2(a_arr)) - 0.5 * c * np.log2(z[:, 0])
    return q_upd, float(log2_sqrt_det.mean())


def sanity_check_bayes_jacobian():
    """Verify exact closed-form Fisher-Rao Jacobian determinant against finite differences."""
    rng = np.random.default_rng(42)
    for c in (2, 3):
        q = rng.dirichlet(np.ones(c), size=16)
        a = rng.uniform(0.3, 3.0, size=c)
        # Map in isometric spherical coordinates s = 2 sqrt(q)
        def phi_sphere(s):
            qq = (s / 2.0) ** 2
            num = qq * a
            qq2 = num / num.sum()
            return 2.0 * np.sqrt(qq2)

        for row in q:
            s = 2.0 * np.sqrt(row)
            # Tangent basis orthogonal to s on the sphere of radius 2
            basis = np.linalg.svd(s[:, None], full_matrices=True)[0][:, 1:]  # (c, c-1)
            eps = 1e-6
            jac = np.zeros((c, c - 1))
            for j in range(c - 1):
                sp = s + eps * basis[:, j]
                sm = s - eps * basis[:, j]
                sp = 2.0 * sp / np.linalg.norm(sp)
                sm = 2.0 * sm / np.linalg.norm(sm)
                jac[:, j] = (phi_sphere(sp) - phi_sphere(sm)) / (2.0 * eps)
            num_sqrt_det = np.sqrt(np.linalg.det(jac.T @ jac))
            z = float(np.dot(a, row))
            exact_sqrt_det = np.sqrt(np.prod(a)) / (z ** (0.5 * c))
            np.testing.assert_allclose(num_sqrt_det, exact_sqrt_det, rtol=1e-4)
    print("[Sanity Check] Exact Fisher-Rao Bayesian Jacobian determinant verified for c=2,3.", flush=True)


# ---------------------------------------------------------------------------
# Real Correlated Semantic Task Y & Context K Construction
# ---------------------------------------------------------------------------

def build_task_and_context(y_orig, num_orig_classes, c_task, seed=20261219):
    """Partition real semantic classes into c_task task classes Y and correlated
    binary context K in {0, 1} with 80/20 (c=2) or 70/15/15 (c=3) class mix.
    Both K=0 and K=1 contain real classes from every task category -> full support!
    """
    rng = np.random.default_rng(seed + 100 * c_task)
    perm = rng.permutation(num_orig_classes)
    y_map = np.empty(num_orig_classes, dtype=np.int64)
    k_map = np.empty(num_orig_classes, dtype=np.int64)
    chunks = np.array_split(perm, c_task)
    for t_idx, ch in enumerate(chunks):
        y_map[ch] = t_idx
        n_ch = len(ch)
        if c_task == 2:
            # 80% of task 0 -> K=0, 20% -> K=1; vice versa for task 1
            split = int(round(0.8 * n_ch))
            if t_idx == 0:
                k_map[ch[:split]] = 0
                k_map[ch[split:]] = 1
            else:
                k_map[ch[: n_ch - split]] = 0
                k_map[ch[n_ch - split :]] = 1
        else:
            # c_task == 3: K=0 favors class 0 (70/15/15); K=1 favors class 1,2
            if t_idx == 0:
                split = int(round(0.75 * n_ch))
                k_map[ch[:split]] = 0
                k_map[ch[split:]] = 1
            else:
                split = int(round(0.25 * n_ch))
                k_map[ch[:split]] = 0
                k_map[ch[split:]] = 1
    return y_map[y_orig], k_map[y_orig]


# ---------------------------------------------------------------------------
# Part A: Real Posterior Manifold Knowledge Metric Term & Sign Flip
# ---------------------------------------------------------------------------

def run_part_a(dataset, model, splits, n_test_cap=16000):
    fit_x, fit_y_orig, _ = splits["fit"]
    cal_x, cal_y_orig, _ = splits["cal"]
    test_x, test_y_orig, _ = splits["test"]
    test_x = test_x[:n_test_cap]
    test_y_orig = test_y_orig[:n_test_cap]
    num_orig = 20 if dataset == "cifar100" else 1000

    out_a = {}
    for c_task in (2, 3):
        r = c_task - 1
        y_fit, k_fit = build_task_and_context(fit_y_orig, num_orig, c_task)
        y_cal, k_cal = build_task_and_context(cal_y_orig, num_orig, c_task)
        y_test, k_test = build_task_and_context(test_y_orig, num_orig, c_task)

        head, temp = calibrated_head(fit_x, y_fit, cal_x, y_cal, c_task)
        q0 = np.clip(head(test_x), 1e-9, 1.0)
        q0 /= q0.sum(axis=1, keepdims=True)
        acc = float((q0.argmax(1) == y_test).mean())

        # Intrinsic r-D coordinates for continuous MI estimate
        if r == 1:
            mi_coords = 2.0 * np.arcsin(np.sqrt(q0[:, 0]))
        else:
            mi_coords = 2.0 * np.sqrt(q0[:, :2])
        mi_ksg = ksg_mi_discrete_continuous(mi_coords, k_test, k_nn=20)

        # Empirical prior ratios a_{k,i} = P(Y=i|K=k)/P(Y=i) estimated from fit+cal
        y_tr = np.concatenate([y_fit, y_cal])
        k_tr = np.concatenate([k_fit, k_cal])
        p_y = np.bincount(y_tr, minlength=c_task) / len(y_tr)
        a_ratios = {}
        for kv in (0, 1):
            p_yk = np.bincount(y_tr[k_tr == kv], minlength=c_task) / np.sum(k_tr == kv)
            a_ratios[kv] = (p_yk / np.maximum(p_y, 1e-12)).tolist()

        # Context probabilities on test cloud
        probs = [float(np.mean(k_test == 0)), float(np.mean(k_test == 1))]
        # Beta grid spanning low to high resolution
        betas = np.geomspace(0.5, 2048.0, 18)

        # Baseline R_0(D): unconditional KL_2
        c0_gpu = kl_matrix_gpu(q0)
        base_curve = solve_ba_cost_gpu(c0_gpu, betas)
        del c0_gpu

        # Target distortion: choose where base_curve rate is near 4.5 bits (r=1) or 6.0 bits (r=2),
        # well inside the continuous high-res regime (far below log2(n) ~ 13.3-14 bits).
        target_rate = 4.5 if r == 1 else 6.0
        ds_base = [p["distortion"] for p in base_curve][::-1]
        rs_base = [p["rate_bits"] for p in base_curve][::-1]
        d_eval = float(np.interp(target_rate, rs_base[::-1], ds_base[::-1]))
        # Double-check interpolation direction (as beta grows, rate grows, distortion drops)
        order_r = np.argsort([p["rate_bits"] for p in base_curve])
        r_sorted = np.array([base_curve[i]["rate_bits"] for i in order_r])
        d_sorted = np.array([base_curve[i]["distortion"] for i in order_r])
        d_eval = float(np.interp(target_rate, r_sorted, d_sorted))
        r0_lo, r0_hi = bracket_at_d(base_curve, d_eval)

        # State-dependent alignment variable in [-1, 1]: positive when sample matches K's favored class
        # For c=2: K=0 favors class 0 (q[:,0]), K=1 favors class 1 (q[:,1]).
        # For c=3: K=0 favors class 0 (q[:,0]), K=1 favors classes 1,2 (1 - q[:,0]).
        align = np.where(k_test == 0, 2.0 * q0[:, 0] - 1.0, 1.0 - 2.0 * q0[:, 0])

        # Define 4 regimes
        regimes = {}

        # 1. Law only: w_K = 1
        w_law = np.ones(len(q0), dtype=np.float64)
        # 2. Coarser where likely: w_K(q) = 0.5 * (1 - 0.5 * align) -> E[log2 w_K] < 0
        w_coarser = 0.5 * (1.0 - 0.5 * align)
        # 3. Finer where likely: w_K(q) = 3.0 * (1 + 0.5 * align) -> (r/2)*E[log2 w_K] > I(Q;K)
        w_finer = 3.0 * (1.0 + 0.5 * align)

        for name, w_vec in [("law_only", w_law), ("coarser", w_coarser), ("finer", w_finer)]:
            # Rescaling cost by w shifts optimal slope beta = -dR/dD by 1/w.
            betas_reg = betas / float(np.mean(w_vec))
            per_k = []
            for kv in (0, 1):
                mask = k_test == kv
                ck_gpu = kl_matrix_gpu(q0[mask], weights_row=w_vec[mask])
                per_k.append(solve_ba_cost_gpu(ck_gpu, betas_reg))
                del ck_gpu
            cond_curve = combine_conditional(probs, per_k)
            rk_br = bracket_at_d(cond_curve, d_eval)
            metric_term = float(0.5 * r * np.mean(np.log2(w_vec)))
            pred_gain = mi_ksg - metric_term
            gain_br = None if rk_br is None else [r0_lo - rk_br[1], r0_hi - rk_br[0]]
            max_gap = max(p["gap_bits"] for p in cond_curve)
            regimes[name] = dict(
                metric_term_bits=metric_term,
                pred_gain_ksg_bits=pred_gain,
                measured_gain_bracket=gain_br,
                rk_bracket=list(rk_br) if rk_br is not None else None,
                max_gap_bits=max_gap,
            )

        # 4. Data-driven Bayesian context posterior update (ZERO free weights!)
        q_bayes, bayes_metric_term = bayes_update_and_metric_term(q0, k_test, a_ratios)
        betas_bayes = np.geomspace(0.25, 4096.0, 18)
        per_k_bayes = []
        for kv in (0, 1):
            mask = k_test == kv
            ck_gpu = kl_matrix_gpu(q_bayes[mask])
            per_k_bayes.append(solve_ba_cost_gpu(ck_gpu, betas_bayes))
            del ck_gpu
        cond_bayes = combine_conditional(probs, per_k_bayes)
        rk_b = bracket_at_d(cond_bayes, d_eval)
        gain_b = None if rk_b is None else [r0_lo - rk_b[1], r0_hi - rk_b[0]]
        regimes["bayes_update"] = dict(
            a_ratios=a_ratios,
            metric_term_bits=bayes_metric_term,
            pred_gain_ksg_bits=mi_ksg - bayes_metric_term,
            measured_gain_bracket=gain_b,
            rk_bracket=list(rk_b) if rk_b is not None else None,
            max_gap_bits=max(p["gap_bits"] for p in cond_bayes),
        )

        # Also compute law-only anchored prediction: use law_only mid-bracket as empirical I(Q;K)
        law_mid = 0.5 * sum(regimes["law_only"]["measured_gain_bracket"])
        for name, info in regimes.items():
            info["pred_gain_from_law_bits"] = law_mid - info["metric_term_bits"]
            if info["measured_gain_bracket"] is not None:
                mid = 0.5 * sum(info["measured_gain_bracket"])
                info["measured_gain_mid"] = mid
                info["abs_err_vs_law_pred"] = abs(mid - info["pred_gain_from_law_bits"])
                info["abs_err_vs_ksg_pred"] = abs(mid - info["pred_gain_ksg_bits"])
            else:
                info["measured_gain_mid"] = float("nan")
                info["abs_err_vs_law_pred"] = float("nan")
                info["abs_err_vs_ksg_pred"] = float("nan")

        out_a[f"r{r}"] = dict(
            classes=c_task,
            rank=r,
            n_test=len(q0),
            accuracy=acc,
            temperature=temp,
            d_eval_bits=d_eval,
            target_r0_bits=target_rate,
            r0_bracket=[r0_lo, r0_hi],
            base_max_gap_bits=max(p["gap_bits"] for p in base_curve),
            mi_ksg_bits=mi_ksg,
            regimes=regimes,
        )
        print(
            f"[Part A] {dataset:11s} {model:20s} r={r} | I_ksg={mi_ksg:.4f} "
            f"Law={regimes['law_only']['measured_gain_mid']:+.4f} | "
            f"Coarser={regimes['coarser']['measured_gain_mid']:+.4f} (pred {regimes['coarser']['pred_gain_from_law_bits']:+.4f}) | "
            f"Finer={regimes['finer']['measured_gain_mid']:+.4f} (pred {regimes['finer']['pred_gain_from_law_bits']:+.4f}) | "
            f"Bayes={regimes['bayes_update']['measured_gain_mid']:+.4f} (pred {regimes['bayes_update']['pred_gain_from_law_bits']:+.4f})",
            flush=True,
        )
    return out_a


# ---------------------------------------------------------------------------
# Part B: Real 2-D Joint Knowledge-Task Sweep over eta (Corollary 2)
# ---------------------------------------------------------------------------

def run_part_b(dataset, model, splits, n_test_cap=8192):
    """Real 2-D semantic manifold (theta, z_perp) with m=2, r=1.
    Task cost: KL_nats(q_i || q_j) (metric 0.5 * d theta^2).
    Knowledge metric: g_K = w_K(theta)^2 d theta^2 + dz_perp^2, refining resolution
    on theta while leaving task-null z_perp unchanged (matching Corollary 2).
    """
    fit_x, fit_y_orig, _ = splits["fit"]
    cal_x, cal_y_orig, _ = splits["cal"]
    test_x, test_y_orig, _ = splits["test"]
    test_x = test_x[:n_test_cap]
    test_y_orig = test_y_orig[:n_test_cap]
    num_orig = 20 if dataset == "cifar100" else 1000

    y_fit, k_fit = build_task_and_context(fit_y_orig, num_orig, c_task=2)
    y_cal, k_cal = build_task_and_context(cal_y_orig, num_orig, c_task=2)
    y_test, k_test = build_task_and_context(test_y_orig, num_orig, c_task=2)

    head, temp = calibrated_head(fit_x, y_fit, cal_x, y_cal, 2)
    q0 = np.clip(head(test_x), 1e-9, 1.0)
    q0 /= q0.sum(axis=1, keepdims=True)
    theta = 2.0 * np.arcsin(np.sqrt(q0[:, 0]))  # exact Fisher-Rao arc-length in (0, pi)

    # Leading task-null direction z_perp: orthogonalize centered unit features against
    # correlation with theta on fit split, then take top PC scaled to match theta's std.
    u_fit = fit_x / np.maximum(np.linalg.norm(fit_x, axis=1, keepdims=True), 1e-12)
    u_test = test_x / np.maximum(np.linalg.norm(test_x, axis=1, keepdims=True), 1e-12)
    mu_u = u_fit.mean(axis=0, keepdims=True)
    uf_c = u_fit - mu_u
    ut_c = u_test - mu_u
    q_fit = np.clip(head(fit_x), 1e-9, 1.0)
    th_fit = 2.0 * np.arcsin(np.sqrt(q_fit[:, 0] / q_fit.sum(axis=1)))
    th_fc = th_fit - th_fit.mean()
    # Linear direction correlated with theta
    dir_th = (uf_c.T @ th_fc)
    dir_th /= np.linalg.norm(dir_th)
    uf_null = uf_c - np.outer(uf_c @ dir_th, dir_th)
    ut_null = ut_c - np.outer(ut_c @ dir_th, dir_th)
    # Top PC of null space
    _, _, vt = np.linalg.svd(uf_null, full_matrices=False)
    v1 = vt[0]
    z_perp = ut_null @ v1
    z_perp = (z_perp - z_perp.mean()) * (np.std(theta) / np.maximum(np.std(z_perp), 1e-12))

    # Continuous MI on 2-D manifold (theta, z_perp) and 1-D task theta
    mi_1d = ksg_mi_discrete_continuous(theta, k_test, k_nn=15)
    mi_2d = ksg_mi_discrete_continuous(np.column_stack([theta, z_perp]), k_test, k_nn=15)

    # Refining context weight w_K(theta) on task coordinate (same spirit as Table IV)
    align = np.where(k_test == 0, 2.0 * q0[:, 0] - 1.0, 1.0 - 2.0 * q0[:, 0])
    w_k = 1.8 * (1.0 + 0.5 * align)  # w_k^2 refines theta metric where likely

    # Precompute base matrices on GPU (in nats)
    th_gpu = torch.as_tensor(theta, device="cuda", dtype=torch.float64)
    zp_gpu = torch.as_tensor(z_perp, device="cuda", dtype=torch.float64)
    kl_nats_gpu = kl_matrix_gpu(q0) * np.log(2.0)  # nats
    dth2_gpu = (th_gpu[:, None] - th_gpu[None, :]) ** 2
    dzp2_gpu = (zp_gpu[:, None] - zp_gpu[None, :]) ** 2
    wk2_gpu = torch.as_tensor(w_k ** 2, device="cuda", dtype=torch.float64)

    probs = [float(np.mean(k_test == 0)), float(np.mean(k_test == 1))]
    etas = [0.0, 0.02, 0.1, 0.5, 2.0, 10.0]
    base_betas = np.geomspace(0.5, 2048.0, 18)
    rows = []

    for eta in etas:
        # Scale beta inversely with characteristic cost scale so target rate stays centered
        scale_0 = 1.0 + 2.0 * eta
        scale_k = 1.0 + eta * (float(np.mean(w_k ** 2)) + 1.0)
        betas_0 = base_betas / scale_0
        betas_k = base_betas / scale_k
        if eta == 0.0:
            c0 = kl_nats_gpu
        else:
            c0 = kl_nats_gpu + eta * (dth2_gpu + dzp2_gpu)
        base_curve = solve_ba_cost_gpu(c0, betas_0)

        # Evaluate at matched baseline rate ~5.5 bits (for eta=0, ~4.5 bits since r=1)
        target_r = 4.5 if eta == 0.0 else 5.5
        order_r = np.argsort([p["rate_bits"] for p in base_curve])
        r_sorted = np.array([base_curve[i]["rate_bits"] for i in order_r])
        d_sorted = np.array([base_curve[i]["distortion"] for i in order_r])
        d_eval = float(np.interp(target_r, r_sorted, d_sorted))
        r0_lo, r0_hi = bracket_at_d(base_curve, d_eval)

        per_k = []
        for kv in (0, 1):
            idx = torch.as_tensor(np.flatnonzero(k_test == kv), device="cuda", dtype=torch.long)
            kl_sub = kl_nats_gpu.index_select(0, idx).index_select(1, idx)
            if eta == 0.0:
                ck = kl_sub
            else:
                dth2_sub = dth2_gpu.index_select(0, idx).index_select(1, idx)
                dzp2_sub = dzp2_gpu.index_select(0, idx).index_select(1, idx)
                wk2_sub = wk2_gpu.index_select(0, idx)
                ck = kl_sub + eta * (wk2_sub[:, None] * dth2_sub + dzp2_sub)
            per_k.append(solve_ba_cost_gpu(ck, betas_k))
            del ck, kl_sub
        cond_curve = combine_conditional(probs, per_k)
        rk_br = bracket_at_d(cond_curve, d_eval)
        if rk_br is None:
            rk_lo, rk_hi = float("nan"), float("nan")
        else:
            rk_lo, rk_hi = rk_br

        # Exact Corollary 2 metric term: 0.5 * E[ log2( (0.5 + eta * w_K^2) / (0.5 + eta) ) ]
        metric_term = float(0.5 * np.mean(np.log2((0.5 + eta * (w_k ** 2)) / (0.5 + eta))))
        mi_ref = mi_1d if eta == 0.0 else mi_2d
        pred = mi_ref - metric_term
        gain_lo, gain_hi = r0_lo - rk_hi, r0_hi - rk_lo
        gain_mid = 0.5 * (gain_lo + gain_hi)
        rows.append(
            dict(
                eta=eta,
                d_eval_nats=d_eval,
                r0_bracket=[r0_lo, r0_hi],
                rk_bracket=[rk_lo, rk_hi],
                measured_gain_bracket=[gain_lo, gain_hi],
                measured_gain_mid=gain_mid,
                metric_term_bits=metric_term,
                pred_cor2_bits=pred,
                max_gap_bits=max(
                    max(p["gap_bits"] for p in base_curve),
                    max(p["gap_bits"] for p in cond_curve),
                ),
            )
        )
        print(
            f"[Part B] {dataset:11s} {model:20s} eta={eta:5.2f} | "
            f"meas={gain_mid:+.4f} [{gain_lo:+.4f}, {gain_hi:+.4f}] | "
            f"pred={pred:+.4f} (metric={metric_term:.4f})",
            flush=True,
        )

    del kl_nats_gpu, dth2_gpu, dzp2_gpu, wk2_gpu
    torch.cuda.empty_cache()
    return dict(n_test=len(q0), mi_1d_bits=mi_1d, mi_2d_bits=mi_2d, sweep=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--datasets", nargs="+", default=["cifar100", "imagenet-1k"])
    ap.add_argument("--models", nargs="+", default=[RESNET, MOBILE])
    ap.add_argument("--merge-only", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    if not args.merge_only:
        sanity_check_bayes_jacobian()
        for dataset in args.datasets:
            for model in args.models:
                key = f"{dataset}__{model}"
                ckpt = args.out / f"km_{key}.json"
                if ckpt.exists():
                    print(f"[Skip] {ckpt} already exists.", flush=True)
                    continue
                splits = load(dataset, model)
                res_a = run_part_a(dataset, model, splits, n_test_cap=12000)
                res_b = run_part_b(dataset, model, splits, n_test_cap=8192)
                tmp = ckpt.with_suffix(".tmp")
                tmp.write_text(json.dumps(dict(dataset=dataset, model=model, part_a=res_a, part_b=res_b), indent=2))
                tmp.replace(ckpt)
                print(f"[Saved] {ckpt}", flush=True)

    # Merge any available checkpoints into unified JSON + CSVs
    all_results = dict(part_a={}, part_b={})
    csv_a, csv_b = [], []
    for ckpt in sorted(args.out.glob("km_*.json")):
        blob = json.loads(ckpt.read_text())
        dataset, model = blob["dataset"], blob["model"]
        key = f"{dataset}__{model}"
        res_a, res_b = blob["part_a"], blob["part_b"]
        all_results["part_a"][key] = res_a
        all_results["part_b"][key] = res_b
        for r_key, r_data in res_a.items():
            for reg_name, reg in r_data["regimes"].items():
                csv_a.append(
                    dict(
                        dataset=dataset,
                        model=model,
                        rank=r_data["rank"],
                        n_test=r_data["n_test"],
                        regime=reg_name,
                        mi_ksg=round(r_data["mi_ksg_bits"], 4),
                        metric_term=round(reg["metric_term_bits"], 4),
                        pred_from_law=round(reg["pred_gain_from_law_bits"], 4),
                        pred_from_ksg=round(reg["pred_gain_ksg_bits"], 4),
                        gain_lo=round(reg["measured_gain_bracket"][0], 4),
                        gain_hi=round(reg["measured_gain_bracket"][1], 4),
                        gain_mid=round(reg["measured_gain_mid"], 4),
                        err_vs_law=round(reg["abs_err_vs_law_pred"], 4),
                        max_gap=f"{reg['max_gap_bits']:.2e}",
                    )
                )
        for row in res_b["sweep"]:
            csv_b.append(
                dict(
                    dataset=dataset,
                    model=model,
                    n_test=res_b["n_test"],
                    eta=row["eta"],
                    mi_2d=round(res_b["mi_2d_bits"], 4),
                    metric_term=round(row["metric_term_bits"], 4),
                    pred_cor2=round(row["pred_cor2_bits"], 4),
                    gain_lo=round(row["measured_gain_bracket"][0], 4),
                    gain_hi=round(row["measured_gain_bracket"][1], 4),
                    gain_mid=round(row["measured_gain_mid"], 4),
                    max_gap=f"{row['max_gap_bits']:.2e}",
                )
            )

    if csv_a:
        (args.out / "knowledge_metric_real.json").write_text(json.dumps(all_results, indent=2))
        with (args.out / "knowledge_metric_part_a.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_a[0].keys()))
            w.writeheader()
            w.writerows(csv_a)
        with (args.out / "knowledge_metric_part_b.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_b[0].keys()))
            w.writeheader()
            w.writerows(csv_b)
        print(f"Merged {len(all_results['part_a'])} combos to {args.out}", flush=True)


if __name__ == "__main__":
    main()
