"""Patch any out-of-bracket NaN/None entries in km_*.json checkpoints using a wider beta grid,
then emit merged knowledge_metric_real.json and CSV tables.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch

from feature_splits import load
from knowledge_cifar100 import calibrated_head
from knowledge_metric_real import (
    bracket_at_d,
    build_task_and_context,
    combine_conditional,
    kl_matrix_gpu,
    solve_ba_cost_gpu,
)


def patch_checkpoint(ckpt: Path):
    blob = json.loads(ckpt.read_text())
    dataset, model = blob["dataset"], blob["model"]
    num_orig = 20 if dataset == "cifar100" else 1000
    changed = False

    # Check Part A for any None/NaN
    need_a = []
    for r_key, r_data in blob["part_a"].items():
        for reg_name, reg in r_data["regimes"].items():
            if reg["measured_gain_bracket"] is None or not np.isfinite(reg.get("measured_gain_mid", float("nan"))):
                need_a.append((r_key, reg_name))

    # Check Part B for any NaN
    need_b = []
    for idx, row in enumerate(blob["part_b"]["sweep"]):
        if not np.isfinite(row["measured_gain_mid"]):
            need_b.append((idx, row["eta"]))

    if not need_a and not need_b:
        print(f"[OK] {ckpt.name}: no NaNs to patch.", flush=True)
        return

    print(f"[Patch] {ckpt.name}: Part A={need_a}, Part B={need_b}", flush=True)
    splits = load(dataset, model)
    fit_x, fit_y_orig, _ = splits["fit"]
    cal_x, cal_y_orig, _ = splits["cal"]
    test_x_all, test_y_all, _ = splits["test"]

    # Patch Part A
    if need_a:
        test_x = test_x_all[:12000]
        test_y_orig = test_y_all[:12000]
        for r_key, reg_name in need_a:
            r_data = blob["part_a"][r_key]
            c_task = r_data["classes"]
            r = r_data["rank"]
            d_eval = r_data["d_eval_bits"]
            r0_lo, r0_hi = r_data["r0_bracket"]
            y_fit, _ = build_task_and_context(fit_y_orig, num_orig, c_task)
            y_cal, _ = build_task_and_context(cal_y_orig, num_orig, c_task)
            _, k_test = build_task_and_context(test_y_orig, num_orig, c_task)
            head, _ = calibrated_head(fit_x, y_fit, cal_x, y_cal, c_task)
            q0 = np.clip(head(test_x), 1e-9, 1.0)
            q0 /= q0.sum(axis=1, keepdims=True)
            probs = [float(np.mean(k_test == 0)), float(np.mean(k_test == 1))]
            align = np.where(k_test == 0, 2.0 * q0[:, 0] - 1.0, 1.0 - 2.0 * q0[:, 0])
            if reg_name == "finer":
                w_vec = 3.0 * (1.0 + 0.5 * align)
            elif reg_name == "coarser":
                w_vec = 0.5 * (1.0 - 0.5 * align)
            else:
                w_vec = np.ones(len(q0), dtype=np.float64)

            # Wide unscaled beta grid covering both low and high resolution cleanly
            betas_wide = np.geomspace(0.25, 4096.0, 22)
            per_k = []
            for kv in (0, 1):
                mask = k_test == kv
                ck_gpu = kl_matrix_gpu(q0[mask], weights_row=w_vec[mask])
                per_k.append(solve_ba_cost_gpu(ck_gpu, betas_wide))
                del ck_gpu
            cond_curve = combine_conditional(probs, per_k)
            rk_br = bracket_at_d(cond_curve, d_eval)
            assert rk_br is not None, f"Still out of bracket for {ckpt.name} {r_key} {reg_name}"
            gain_br = [r0_lo - rk_br[1], r0_hi - rk_br[0]]
            mid = 0.5 * sum(gain_br)
            reg = r_data["regimes"][reg_name]
            reg["measured_gain_bracket"] = gain_br
            reg["rk_bracket"] = list(rk_br)
            reg["measured_gain_mid"] = mid
            reg["abs_err_vs_law_pred"] = abs(mid - reg["pred_gain_from_law_bits"])
            reg["abs_err_vs_ksg_pred"] = abs(mid - reg["pred_gain_ksg_bits"])
            reg["max_gap_bits"] = max(p["gap_bits"] for p in cond_curve)
            changed = True
            print(
                f"  -> Patched Part A {r_key} {reg_name}: {mid:+.4f} [{gain_br[0]:+.4f}, {gain_br[1]:+.4f}] "
                f"(pred {reg['pred_gain_from_law_bits']:+.4f})",
                flush=True,
            )

    # Patch Part B
    if need_b:
        test_x = test_x_all[:8192]
        test_y_orig = test_y_all[:8192]
        y_fit, _ = build_task_and_context(fit_y_orig, num_orig, 2)
        y_cal, _ = build_task_and_context(cal_y_orig, num_orig, 2)
        _, k_test = build_task_and_context(test_y_orig, num_orig, 2)
        head, _ = calibrated_head(fit_x, y_fit, cal_x, y_cal, 2)
        q0 = np.clip(head(test_x), 1e-9, 1.0)
        q0 /= q0.sum(axis=1, keepdims=True)
        theta = 2.0 * np.arcsin(np.sqrt(q0[:, 0]))

        u_fit = fit_x / np.maximum(np.linalg.norm(fit_x, axis=1, keepdims=True), 1e-12)
        u_test = test_x / np.maximum(np.linalg.norm(test_x, axis=1, keepdims=True), 1e-12)
        mu_u = u_fit.mean(axis=0, keepdims=True)
        uf_c, ut_c = u_fit - mu_u, u_test - mu_u
        q_fit = np.clip(head(fit_x), 1e-9, 1.0)
        th_fit = 2.0 * np.arcsin(np.sqrt(q_fit[:, 0] / q_fit.sum(axis=1)))
        dir_th = uf_c.T @ (th_fit - th_fit.mean())
        dir_th /= np.linalg.norm(dir_th)
        uf_null = uf_c - np.outer(uf_c @ dir_th, dir_th)
        ut_null = ut_c - np.outer(ut_c @ dir_th, dir_th)
        _, _, vt = np.linalg.svd(uf_null, full_matrices=False)
        z_perp = ut_null @ vt[0]
        z_perp = (z_perp - z_perp.mean()) * (np.std(theta) / np.maximum(np.std(z_perp), 1e-12))

        align = np.where(k_test == 0, 2.0 * q0[:, 0] - 1.0, 1.0 - 2.0 * q0[:, 0])
        w_k = 1.8 * (1.0 + 0.5 * align)
        probs = [float(np.mean(k_test == 0)), float(np.mean(k_test == 1))]

        th_gpu = torch.as_tensor(theta, device="cuda", dtype=torch.float64)
        zp_gpu = torch.as_tensor(z_perp, device="cuda", dtype=torch.float64)
        kl_nats_gpu = kl_matrix_gpu(q0) * np.log(2.0)
        dth2_gpu = (th_gpu[:, None] - th_gpu[None, :]) ** 2
        dzp2_gpu = (zp_gpu[:, None] - zp_gpu[None, :]) ** 2
        wk2_gpu = torch.as_tensor(w_k ** 2, device="cuda", dtype=torch.float64)

        betas_wide = np.geomspace(0.25, 4096.0, 22)
        for row_idx, eta in need_b:
            row = blob["part_b"]["sweep"][row_idx]
            d_eval = row["d_eval_nats"]
            r0_lo, r0_hi = row["r0_bracket"]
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
                per_k.append(solve_ba_cost_gpu(ck, betas_wide))
                del ck, kl_sub
            cond_curve = combine_conditional(probs, per_k)
            rk_br = bracket_at_d(cond_curve, d_eval)
            assert rk_br is not None, f"Still out of bracket for {ckpt.name} Part B eta={eta}"
            gain_lo, gain_hi = r0_lo - rk_br[1], r0_hi - rk_br[0]
            mid = 0.5 * (gain_lo + gain_hi)
            row["rk_bracket"] = list(rk_br)
            row["measured_gain_bracket"] = [gain_lo, gain_hi]
            row["measured_gain_mid"] = mid
            row["max_gap_bits"] = max(row["max_gap_bits"], max(p["gap_bits"] for p in cond_curve))
            changed = True
            print(
                f"  -> Patched Part B eta={eta}: {mid:+.4f} [{gain_lo:+.4f}, {gain_hi:+.4f}] "
                f"(pred {row['pred_cor2_bits']:+.4f})",
                flush=True,
            )

    if changed:
        tmp = ckpt.with_suffix(".tmp")
        tmp.write_text(json.dumps(blob, indent=2))
        tmp.replace(ckpt)
        print(f"[Updated] {ckpt.name}", flush=True)


def merge_all(out_dir: Path):
    all_results = dict(part_a={}, part_b={})
    csv_a, csv_b = [], []
    for ckpt in sorted(out_dir.glob("km_*.json")):
        blob = json.loads(ckpt.read_text())
        dataset, model = blob["dataset"], blob["model"]
        key = f"{dataset}__{model}"
        res_a, res_b = blob["part_a"], blob["part_b"]
        all_results["part_a"][key] = res_a
        all_results["part_b"][key] = res_b
        for r_key, r_data in res_a.items():
            for reg_name, reg in r_data["regimes"].items():
                br = reg["measured_gain_bracket"] or [float("nan"), float("nan")]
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
                        gain_lo=round(br[0], 4),
                        gain_hi=round(br[1], 4),
                        gain_mid=round(reg["measured_gain_mid"], 4),
                        err_vs_law=round(reg["abs_err_vs_law_pred"], 4),
                        max_gap=f"{reg['max_gap_bits']:.2e}",
                    )
                )
        for row in res_b["sweep"]:
            br = row["measured_gain_bracket"]
            csv_b.append(
                dict(
                    dataset=dataset,
                    model=model,
                    n_test=res_b["n_test"],
                    eta=row["eta"],
                    mi_2d=round(res_b["mi_2d_bits"], 4),
                    metric_term=round(row["metric_term_bits"], 4),
                    pred_cor2=round(row["pred_cor2_bits"], 4),
                    gain_lo=round(br[0], 4),
                    gain_hi=round(br[1], 4),
                    gain_mid=round(row["measured_gain_mid"], 4),
                    max_gap=f"{row['max_gap_bits']:.2e}",
                )
            )
    (out_dir / "knowledge_metric_real.json").write_text(json.dumps(all_results, indent=2))
    with (out_dir / "knowledge_metric_part_a.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_a[0].keys()))
        w.writeheader()
        w.writerows(csv_a)
    with (out_dir / "knowledge_metric_part_b.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_b[0].keys()))
        w.writeheader()
        w.writerows(csv_b)
    print(f"[Merged] {len(all_results['part_a'])} combos -> {out_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    for ckpt in sorted(args.out.glob("km_*.json")):
        patch_checkpoint(ckpt)
    merge_all(args.out)


if __name__ == "__main__":
    main()
