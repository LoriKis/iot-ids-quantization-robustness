"""Milestone 3 multi-seed analyzer: mean ± sample SD, ablations, transferability, efficiency, 27-class error analysis, and plots."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .common import ROOT, atomic_json

DEFAULT_CONFIG = ROOT / "configs" / "m3" / "m3_config.json"

ATTACK_CATEGORY_MAP = {
    "Benign_Final": "Benign",
    "DDoS-ACK_Fragmentation": "DDoS",
    "DDoS-HTTP_Flood": "DDoS",
    "DDoS-ICMP_Flood": "DDoS",
    "DDoS-ICMP_Fragmentation": "DDoS",
    "DDoS-PSHACK_Flood": "DDoS",
    "DDoS-RSTFINFlood": "DDoS",
    "DDoS-SYN_Flood": "DDoS",
    "DDoS-SlowLoris": "DDoS",
    "DDoS-SynonymousIP_Flood": "DDoS",
    "DDoS-TCP_Flood": "DDoS",
    "DDoS-UDP_Flood": "DDoS",
    "DDoS-UDP_Fragmentation": "DDoS",
    "DoS-HTTP_Flood": "DoS",
    "DoS-SYN_Flood": "DoS",
    "DoS-TCP_Flood": "DoS",
    "DoS-UDP_Flood": "DoS",
    "Mirai-greeth_flood": "Mirai",
    "Mirai-greip_flood": "Mirai",
    "Mirai-udpplain": "Mirai",
    "Recon-HostDiscovery": "Recon",
    "Recon-OSScan": "Recon",
    "Recon-PingSweep": "Recon",
    "Recon-PortScan": "Recon",
    "VulnerabilityScan": "Recon",
    "DNS_Spoofing": "Spoofing/MITM",
    "MITM-ArpSpoofing": "Spoofing/MITM",
}


def _mean_sd(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) <= 1:
        return float(arr.mean()), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))


def _fmt_pct(mean: float, sd: float) -> str:
    return f"{100.0 * mean:.2f} ± {100.0 * sd:.2f}"


def aggregate_metrics(run_dir: Path, seeds: list[int]) -> pd.DataFrame:
    rows = []
    for s in seeds:
        p = run_dir / "seeds" / f"s{s}" / "test_eval" / "metrics.json"
        if not p.is_file():
            raise FileNotFoundError(f"Missing seed {s} test metrics: {p}")
        rows.extend(json.loads(p.read_text(encoding="utf-8")))
    df = pd.DataFrame(rows)
    grouped = []
    for (model, kind, scope, source, attack, eps), sub in df.groupby(
        ["model", "kind", "scope", "source", "attack", "epsilon"], sort=False
    ):
        c_m, c_s = _mean_sd(sub["clean_accuracy"].tolist())
        a_m, a_s = _mean_sd(sub["accuracy_under_attack"].tolist())
        r_m, r_s = _mean_sd(sub["robust_accuracy"].tolist())
        f_m, f_s = _mean_sd(sub["macro_f1"].tolist())
        asr_vals = sub["attack_success_rate"].dropna().tolist()
        asr_m, asr_s = _mean_sd(asr_vals) if asr_vals else (np.nan, np.nan)
        grouped.append({
            "model": model, "kind": kind, "scope": scope, "source": source,
            "attack": attack, "epsilon": eps, "n_seeds": len(sub),
            "clean_acc_mean": c_m, "clean_acc_sd": c_s, "clean_acc_fmt": _fmt_pct(c_m, c_s),
            "adv_acc_mean": a_m, "adv_acc_sd": a_s, "adv_acc_fmt": _fmt_pct(a_m, a_s),
            "robust_acc_mean": r_m, "robust_acc_sd": r_s, "robust_acc_fmt": _fmt_pct(r_m, r_s),
            "macro_f1_mean": f_m, "macro_f1_sd": f_s, "macro_f1_fmt": _fmt_pct(f_m, f_s),
            "asr_mean": asr_m, "asr_sd": asr_s,
            "asr_fmt": _fmt_pct(asr_m, asr_s) if not np.isnan(asr_m) else "N/A",
        })
    return pd.DataFrame(grouped)


def aggregate_paired_deltas(run_dir: Path, seeds: list[int]) -> pd.DataFrame:
    rows = []
    for s in seeds:
        rows.extend(json.loads((run_dir / "seeds" / f"s{s}" / "test_eval" / "metrics.json").read_text(encoding="utf-8")))
    df = pd.DataFrame(rows)

    pairs = [
        ("PTQ-Ord-All - FP32-Ord", "PTQ-Ord-All", "FP32-Ord"),
        ("PTQ-Ord-Classifier - FP32-Ord", "PTQ-Ord-Classifier", "FP32-Ord"),
        ("PTQ-Ord-FFN - FP32-Ord", "PTQ-Ord-FFN", "FP32-Ord"),
        ("PTQ-Ord-Attention - FP32-Ord", "PTQ-Ord-Attention", "FP32-Ord"),
        ("PTQ-AT-All - FP32-AT", "PTQ-AT-All", "FP32-AT"),
        ("PTQ-AT-Classifier - FP32-AT", "PTQ-AT-Classifier", "FP32-AT"),
        ("PTQ-AT-FFN - FP32-AT", "PTQ-AT-FFN", "FP32-AT"),
        ("PTQ-AT-Attention - FP32-AT", "PTQ-AT-Attention", "FP32-AT"),
        ("QAT-Ord - PTQ-Ord-FT (QAT gain)", "QAT-Ord", "PTQ-Ord-FT"),
        ("AT-QAT - PTQ-AT-FT (AT-QAT gain)", "AT-QAT", "PTQ-AT-FT"),
        ("FP32-AT - FP32-Ord (AT effect)", "FP32-AT", "FP32-Ord"),
        ("AT-QAT - QAT-Ord (AT+QAT effect)", "AT-QAT", "QAT-Ord"),
    ]
    out = []
    # Match on (attack, epsilon) using default source (clean / fp32_direct / bpda_int8)
    main_df = df[df["source"].isin(["clean", "fp32_direct", "bpda_int8"])].copy()
    for label, m_a, m_b in pairs:
        for (atk, eps), sub in main_df.groupby(["attack", "epsilon"]):
            a = sub[sub["model"] == m_a].set_index("seed")
            b = sub[sub["model"] == m_b].set_index("seed")
            common_seeds = sorted(set(a.index) & set(b.index))
            if not common_seeds:
                continue
            d_acc = (a.loc[common_seeds, "accuracy_under_attack"] - b.loc[common_seeds, "accuracy_under_attack"]).tolist()
            d_f1 = (a.loc[common_seeds, "macro_f1"] - b.loc[common_seeds, "macro_f1"]).tolist()
            am, asd = _mean_sd(d_acc)
            fm, fsd = _mean_sd(d_f1)
            out.append({
                "comparison": label, "attack": atk, "epsilon": eps, "n_seeds": len(common_seeds),
                "delta_acc_pp_mean": 100.0 * am, "delta_acc_pp_sd": 100.0 * asd,
                "delta_acc_pp_fmt": f"{100.0 * am:+.2f} ± {100.0 * asd:.2f}",
                "delta_f1_pp_mean": 100.0 * fm, "delta_f1_pp_sd": 100.0 * fsd,
                "delta_f1_pp_fmt": f"{100.0 * fm:+.2f} ± {100.0 * fsd:.2f}",
            })
    return pd.DataFrame(out)


def aggregate_transfer(run_dir: Path, seeds: list[int]) -> pd.DataFrame:
    rows = []
    for s in seeds:
        p = run_dir / "seeds" / f"s{s}" / "test_eval" / "transfer.json"
        if p.is_file():
            rows.extend(json.loads(p.read_text(encoding="utf-8")))
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    out = []
    for (src, grad_t, tgt, atk, eps), sub in df.groupby(
        ["source_model", "source_grad_type", "target_model", "attack", "epsilon"], sort=False
    ):
        acc_m, acc_s = _mean_sd(sub["target_accuracy_under_attack"].tolist())
        asr_t = sub["transfer_asr_on_target_clean_correct"].dropna().tolist()
        asr_m, asr_s = _mean_sd(asr_t) if asr_t else (np.nan, np.nan)
        mut_t = sub["transfer_asr_on_mutual_clean_correct"].dropna().tolist()
        mut_m, mut_s = _mean_sd(mut_t) if mut_t else (np.nan, np.nan)
        out.append({
            "source_model": src, "source_grad_type": grad_t, "target_model": tgt,
            "attack": atk, "epsilon": eps, "n_seeds": len(sub),
            "target_acc_mean": acc_m, "target_acc_sd": acc_s, "target_acc_fmt": _fmt_pct(acc_m, acc_s),
            "transfer_asr_mean": asr_m, "transfer_asr_sd": asr_s,
            "transfer_asr_fmt": _fmt_pct(asr_m, asr_s) if not np.isnan(asr_m) else "N/A",
            "mutual_asr_mean": mut_m, "mutual_asr_sd": mut_s,
            "mutual_asr_fmt": _fmt_pct(mut_m, mut_s) if not np.isnan(mut_m) else "N/A",
        })
    return pd.DataFrame(out)


def classwise_error_analysis(run_dir: Path, seeds: list[int], split_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    split = json.loads((split_dir / "split_m2.json").read_text(encoding="utf-8"))
    class_names = list(split["dataset"]["class_names"])
    test_counts = split["per_class_counts"]["test"]
    train_counts = split["per_class_counts"]["train"]
    # Load effective distinct groups in test from split_comparison_v1_v2.json if available
    comp_path = split_dir / "split_comparison_v1_v2.json"
    test_groups = {}
    if comp_path.is_file():
        comp = json.loads(comp_path.read_text(encoding="utf-8"))
        for row in comp.get("v2_per_class", []):
            test_groups[row["class"]] = row.get("test_groups", np.nan)

    focus_models = [
        ("FP32-Ord", "fp32_direct"),
        ("PTQ-Ord-All", "bpda_int8"),
        ("QAT-Ord", "bpda_int8"),
        ("FP32-AT", "fp32_direct"),
        ("PTQ-AT-All", "bpda_int8"),
        ("AT-QAT", "bpda_int8"),
    ]
    per_seed_records = []
    for s in seeds:
        tdir = run_dir / "seeds" / f"s{s}" / "test_eval"
        for mname, src in focus_models:
            c_npz = np.load(tdir / f"clean_{mname}.npz")
            y = c_npz["y"]
            pred_c = c_npz["pred"]
            f1_clean = f1_score(y, pred_c, labels=list(range(27)), average=None, zero_division=0)
            pgd_path = tdir / f"atk_{mname}_{src}_pgd10_eps0.1.npz"
            if pgd_path.is_file():
                p_npz = np.load(pgd_path)
                f1_pgd = f1_score(p_npz["y"], p_npz["pred_adv"], labels=list(range(27)), average=None, zero_division=0)
            else:
                f1_pgd = np.full(27, np.nan)
            for c_idx, cname in enumerate(class_names):
                per_seed_records.append({
                    "seed": s, "model": mname, "class_id": c_idx, "class_name": cname,
                    "category": ATTACK_CATEGORY_MAP.get(cname, "Other"),
                    "train_rows": train_counts[c_idx], "test_rows": test_counts[c_idx],
                    "test_groups": test_groups.get(cname, np.nan),
                    "clean_f1": float(f1_clean[c_idx]),
                    "pgd10_eps0.1_f1": float(f1_pgd[c_idx]),
                })

    raw_df = pd.DataFrame(per_seed_records)
    # Pivot per seed to get clean and PGD deltas per class
    wide_rows = []
    for c_idx, cname in enumerate(class_names):
        sub_c = raw_df[raw_df["class_id"] == c_idx]
        rec = {
            "class_id": c_idx,
            "class_name": cname,
            "category": ATTACK_CATEGORY_MAP.get(cname, "Other"),
            "train_rows": train_counts[c_idx],
            "test_rows": test_counts[c_idx],
            "test_groups": test_groups.get(cname, np.nan),
        }
        for mname, _ in focus_models:
            sm = sub_c[sub_c["model"] == mname]
            cm, cs = _mean_sd(sm["clean_f1"].tolist())
            pm, ps = _mean_sd(sm["pgd10_eps0.1_f1"].dropna().tolist()) if sm["pgd10_eps0.1_f1"].notna().any() else (np.nan, np.nan)
            rec[f"{mname}_clean_f1"] = cm
            rec[f"{mname}_clean_f1_sd"] = cs
            rec[f"{mname}_pgd_f1"] = pm
            rec[f"{mname}_pgd_f1_sd"] = ps
        rec["ptq_ord_clean_drop_pp"] = 100.0 * (rec["PTQ-Ord-All_clean_f1"] - rec["FP32-Ord_clean_f1"])
        rec["ptq_ord_pgd_drop_pp"] = 100.0 * (rec["PTQ-Ord-All_pgd_f1"] - rec["FP32-Ord_pgd_f1"])
        rec["at_clean_delta_pp"] = 100.0 * (rec["FP32-AT_clean_f1"] - rec["FP32-Ord_clean_f1"])
        rec["at_pgd_gain_pp"] = 100.0 * (rec["FP32-AT_pgd_f1"] - rec["FP32-Ord_pgd_f1"])
        rec["at_qat_vs_ptq_pgd_pp"] = 100.0 * (rec["AT-QAT_pgd_f1"] - rec["PTQ-AT-All_pgd_f1"])
        wide_rows.append(rec)

    class_df = pd.DataFrame(wide_rows)
    cat_df = class_df.groupby("category", as_index=False)[
        ["FP32-Ord_clean_f1", "PTQ-Ord-All_clean_f1", "QAT-Ord_clean_f1",
         "FP32-AT_clean_f1", "PTQ-AT-All_clean_f1", "AT-QAT_clean_f1",
         "FP32-Ord_pgd_f1", "PTQ-Ord-All_pgd_f1", "FP32-AT_pgd_f1",
         "PTQ-AT-All_pgd_f1", "AT-QAT_pgd_f1",
         "ptq_ord_clean_drop_pp", "at_clean_delta_pp", "at_pgd_gain_pp"]
    ].mean()
    return class_df, cat_df


def _generate_figures(summary_df: pd.DataFrame, transfer_df: pd.DataFrame, class_df: pd.DataFrame,
                      eff_json: dict | None, out_dir: Path) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Layer-wise quantization ablation sensitivity (clean & PGD-10 eps 0.05 / 0.10)
    ord_models = ["FP32-Ord", "PTQ-Ord-Classifier", "PTQ-Ord-FFN", "PTQ-Ord-Attention", "PTQ-Ord-All", "QAT-Ord"]
    at_models = ["FP32-AT", "PTQ-AT-Classifier", "PTQ-AT-FFN", "PTQ-AT-Attention", "PTQ-AT-All", "AT-QAT"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, group_models, title in [
        (axes[0], ord_models, "Ordinary Parent: Component Sensitivity"),
        (axes[1], at_models, "Adversarially Trained Parent: Component Sensitivity"),
    ]:
        x = np.arange(len(group_models))
        width = 0.26
        for idx, (atk, eps, label) in enumerate([
            ("clean", 0.0, "Clean"),
            ("pgd10", 0.05, "PGD-10 (eps=0.05)"),
            ("pgd10", 0.10, "PGD-10 (eps=0.10)"),
        ]):
            means, sds = [], []
            for m in group_models:
                row = summary_df[
                    (summary_df["model"] == m)
                    & (summary_df["attack"] == atk)
                    & (np.isclose(summary_df["epsilon"], eps))
                    & (summary_df["source"].isin(["clean", "fp32_direct", "bpda_int8"]))
                ]
                if len(row):
                    means.append(100.0 * float(row.iloc[0]["macro_f1_mean"]))
                    sds.append(100.0 * float(row.iloc[0]["macro_f1_sd"]))
                else:
                    means.append(0.0)
                    sds.append(0.0)
            ax.bar(x + (idx - 1) * width, means, width, yerr=sds, capsize=3, label=label)
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace("PTQ-Ord-", "").replace("PTQ-AT-", "") for m in group_models], rotation=25, ha="right")
        ax.set_title(title)
        ax.set_ylabel("Macro-F1 (%)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "ablation_sensitivity.png", dpi=180)
    plt.close(fig)

    # 2. Robustness-Efficiency trade-off (clean & PGD-10 eps=0.10 vs serialized size and batch-256 latency)
    if eff_json is not None and "summary" in eff_json:
        eff_sum = eff_json["summary"]
        plot_models = [m for m in eff_sum.keys()]
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for m in plot_models:
            clean_row = summary_df[(summary_df["model"] == m) & (summary_df["attack"] == "clean")]
            pgd_row = summary_df[
                (summary_df["model"] == m) & (summary_df["attack"] == "pgd10")
                & (np.isclose(summary_df["epsilon"], 0.10))
                & (summary_df["source"].isin(["fp32_direct", "bpda_int8"]))
            ]
            if not len(clean_row) or not len(pgd_row):
                continue
            size_kb = eff_sum[m]["state_dict_bytes"] / 1024.0
            lat_b256 = eff_sum[m]["batch256_per_example_ms"]
            clean_acc = 100.0 * float(clean_row.iloc[0]["clean_acc_mean"])
            pgd_acc = 100.0 * float(pgd_row.iloc[0]["adv_acc_mean"])
            marker = "^" if ("AT" in m) else "o"
            axes[0].scatter(size_kb, pgd_acc, s=70, marker=marker)
            axes[0].annotate(m, (size_kb, pgd_acc), fontsize=7, xytext=(4, 3), textcoords="offset points")
            axes[1].scatter(lat_b256, clean_acc, s=70, marker=marker, alpha=0.6)
            axes[1].scatter(lat_b256, pgd_acc, s=70, marker=marker)
            axes[1].annotate(m, (lat_b256, pgd_acc), fontsize=7, xytext=(4, 3), textcoords="offset points")
        axes[0].set_xlabel("Serialized Model Size (KB)")
        axes[0].set_ylabel("PGD-10 Accuracy @ eps=0.10 (%)")
        axes[0].set_title("Model Size vs. Adversarial Robustness")
        axes[0].grid(alpha=0.3)
        axes[1].set_xlabel("Batch-256 Time per Example (ms, 1 CPU thread)")
        axes[1].set_ylabel("Accuracy (%) [filled=PGD-10, faded=Clean]")
        axes[1].set_title("CPU Inference Latency vs. Accuracy & Robustness")
        axes[1].grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_dir / "robustness_efficiency_tradeoff.png", dpi=180)
        plt.close(fig)

    # 3. Transferability heatmap (PGD-10 eps=0.10)
    if len(transfer_df):
        sub_t = transfer_df[(transfer_df["attack"] == "pgd10") & (np.isclose(transfer_df["epsilon"], 0.10))]
        if len(sub_t):
            piv = sub_t.pivot(index="source_model", columns="target_model", values="transfer_asr_mean") * 100.0
            fig, ax = plt.subplots(figsize=(10, 7))
            im = ax.imshow(piv.values, cmap="YlOrRd", vmin=0, vmax=100)
            ax.set_xticks(np.arange(len(piv.columns)))
            ax.set_xticklabels(piv.columns, rotation=35, ha="right", fontsize=8)
            ax.set_yticks(np.arange(len(piv.index)))
            ax.set_yticklabels(piv.index, fontsize=8)
            for i in range(piv.shape[0]):
                for j in range(piv.shape[1]):
                    val = piv.values[i, j]
                    if not np.isnan(val):
                        ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=7)
            fig.colorbar(im, ax=ax, label="Transfer ASR (%) on Target Clean-Correct")
            ax.set_title("Cross-Model Transfer ASR (PGD-10, eps=0.10, Pure Transfer)")
            fig.tight_layout()
            fig.savefig(fig_dir / "transfer_heatmap.png", dpi=180)
            plt.close(fig)

    # 4. Class-wise quantization & AT effect
    if len(class_df):
        ordered = class_df.sort_values("ptq_ord_clean_drop_pp")
        fig, ax = plt.subplots(figsize=(12, 7))
        y_pos = np.arange(len(ordered))
        ax.barh(y_pos - 0.18, ordered["ptq_ord_clean_drop_pp"], height=0.35, label="PTQ-Ord Clean F1 Delta (pp)")
        ax.barh(y_pos + 0.18, ordered["at_pgd_gain_pp"], height=0.35, label="FP32-AT PGD-10 Gain vs Ord (pp)")
        ax.axvline(0.0, color="black", linewidth=0.8)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(ordered["class_name"], fontsize=8)
        ax.set_xlabel("F1 Change (percentage points)")
        ax.set_title("Per-Class Quantization Clean Drop vs. Adversarial Training PGD Gain")
        ax.legend()
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_dir / "classwise_error_analysis.png", dpi=180)
        plt.close(fig)


def analyze_run(run_dir: Path, cfg_path: Path, out_dir: Path) -> dict:
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    seeds = [int(s) for s in cfg["seeds"]]
    split_dir = Path(cfg["split_dir"])
    if not split_dir.is_absolute():
        split_dir = ROOT / split_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_df = aggregate_metrics(run_dir, seeds)
    deltas_df = aggregate_paired_deltas(run_dir, seeds)
    transfer_df = aggregate_transfer(run_dir, seeds)
    class_df, cat_df = classwise_error_analysis(run_dir, seeds, split_dir)

    summary_df.to_csv(out_dir / "summary_metrics.csv", index=False)
    deltas_df.to_csv(out_dir / "paired_deltas.csv", index=False)
    if len(transfer_df):
        transfer_df.to_csv(out_dir / "transfer_summary.csv", index=False)
    class_df.to_csv(out_dir / "classwise_summary.csv", index=False)
    cat_df.to_csv(out_dir / "category_summary.csv", index=False)

    eff_path = run_dir / "efficiency" / "efficiency.json"
    eff_json = json.loads(eff_path.read_text(encoding="utf-8")) if eff_path.is_file() else None
    if eff_json is not None:
        pd.DataFrame.from_dict(eff_json["summary"], orient="index").reset_index().rename(
            columns={"index": "model"}
        ).to_csv(out_dir / "efficiency_summary.csv", index=False)

    _generate_figures(summary_df, transfer_df, class_df, eff_json, out_dir)
    manifest = {
        "run_dir": str(run_dir),
        "out_dir": str(out_dir),
        "seeds": seeds,
        "n_summary_rows": len(summary_df),
        "n_transfer_rows": len(transfer_df),
        "n_classes": len(class_df),
    }
    atomic_json(out_dir / "analysis_manifest.json", manifest)
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Analyze completed Milestone 3 run")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "milestone3" / "results")
    args = parser.parse_args(argv)
    res = analyze_run(args.run_dir, args.config, args.output)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
