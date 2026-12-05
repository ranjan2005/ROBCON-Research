"""Real-data publication figure generator (replaces synthetic demo plots)."""

import csv
from pathlib import Path
from typing import Optional
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False,
})


def generate_all_plots_from_results(results_dir: Path, plots_dir: Optional[Path] = None) -> None:
    """Read real CSV/JSON outputs from Stages 1-5 and render non-synthetic publication figures."""
    plots_dir = plots_dir or (results_dir / "plots")
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stage 1 Component Degradation & Relation-Collapse Taxonomy
    s1_json = results_dir / "stage1_summary.json"
    if s1_json.exists():
        s1 = json.loads(s1_json.read_text(encoding="utf-8"))
        gap = s1.get("overall_gap", {})
        comp_ci = gap.get("rg4_component_ci", {})
        if comp_ci:
            fig, ax = plt.subplots(figsize=(5.5, 4.0))
            names = ["OC", "AC", "RC"]
            means = [comp_ci[k][0] for k in names]
            errs = [[comp_ci[k][0] - comp_ci[k][1] for k in names], [comp_ci[k][2] - comp_ci[k][0] for k in names]]
            ax.bar(names, means, yerr=errs, capsize=5, color=["#4C72B0", "#DD8452", "#C44E52"])
            ax.set_ylim(0, 1.05)
            ax.set_ylabel("Consistency Score")
            ax.set_title("Stage 1: Component-Wise Adversarial Consistency (95% CI)")
            fig.savefig(plots_dir / "rg4_component_consistency.png")
            fig.savefig(plots_dir / "rg4_component_consistency.pdf")
            plt.close(fig)

        tax = gap.get("rg5_relation_taxonomy_pct", {})
        if tax:
            fig, ax = plt.subplots(figsize=(7.2, 4.0))
            keys = list(tax.keys())
            vals = [tax[k] for k in keys]
            ax.barh([k.replace("rel_", "") for k in keys], vals, color="#55A868")
            ax.set_xlabel("Percentage of Reference Relations (%)")
            ax.set_title("RG5: Relation-Collapse Failure Taxonomy")
            fig.savefig(plots_dir / "rg5_relation_taxonomy.png")
            fig.savefig(plots_dir / "rg5_relation_taxonomy.pdf")
            plt.close(fig)

    # 2. Stage 3 A+B vs AB Mechanism Comparison
    s3_csv = results_dir / "stage3_ab_vs_aplus_b_summary.csv"
    if s3_csv.exists():
        with s3_csv.open(encoding="utf-8") as f:
            rows3 = list(csv.DictReader(f))
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        x = range(len(rows3))
        ax.bar([i - 0.18 for i in x], [float(r["graph_F1_mean"]) for r in rows3], width=0.35, label="Graph F1", color="#4C72B0")
        ax.bar([i + 0.18 for i in x], [1.0 - float(r["dep_violation_rate"]) for r in rows3], width=0.35, label="1 - Dependency Violation", color="#55A868")
        ax.set_xticks(list(x))
        ax.set_xticklabels([r["mode"] for r in rows3], rotation=20, ha="right")
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("Score")
        ax.set_title("Stage 3: A+B Baselines vs. Coupled AB (Joint ROBCON)")
        ax.legend()
        fig.savefig(plots_dir / "stage3_ab_vs_aplus_b.png")
        fig.savefig(plots_dir / "stage3_ab_vs_aplus_b.pdf")
        plt.close(fig)

    # 3. Stage 4 Ablation A/B & 2^3 Factorial
    s4_csv = results_dir / "stage4_ablation_ab.csv"
    if s4_csv.exists():
        with s4_csv.open(encoding="utf-8") as f:
            rows4 = list(csv.DictReader(f))
        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        ax.barh([r["variant"] for r in rows4], [float(r["graph_F1"]) for r in rows4], color="#8172B3")
        ax.set_xlim(0, 1.05)
        ax.set_xlabel("Graph F1")
        ax.set_title("Stage 4: Mechanism Ablations (A & B)")
        fig.savefig(plots_dir / "stage4_ablations.png")
        fig.savefig(plots_dir / "stage4_ablations.pdf")
        plt.close(fig)

    # 4. Stage 5 Cross-Model & Cross-Dataset Portability
    s5_csv = results_dir / "stage5_cross_model_dataset_rows.csv"
    if s5_csv.exists():
        with s5_csv.open(encoding="utf-8") as f:
            rows5 = list(csv.DictReader(f))
        if rows5:
            base_models = sorted({r["model"].replace("+ROBCON-AB", "") for r in rows5})
            raw_os, rob_os = [], []
            raw_dv, rob_dv = [], []
            for bm in base_models:
                r_raw = [r for r in rows5 if r["model"] == bm]
                r_rob = [r for r in rows5 if r["model"] == f"{bm}+ROBCON-AB"]
                raw_os.append(sum(float(r["os_CHAIR"]) for r in r_raw) / max(1, len(r_raw)))
                rob_os.append(sum(float(r["os_CHAIR"]) for r in r_rob) / max(1, len(r_rob)))
                raw_dv.append(sum(float(r["dep_violation_rate"]) for r in r_raw) / max(1, len(r_raw)))
                rob_dv.append(sum(float(r["dep_violation_rate"]) for r in r_rob) / max(1, len(r_rob)))

            fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
            x = range(len(base_models))
            axes[0].bar([i - 0.18 for i in x], raw_os, width=0.35, label="Raw Backbone", color="#C44E52")
            axes[0].bar([i + 0.18 for i in x], rob_os, width=0.35, label="+ROBCON-AB", color="#4C72B0")
            axes[0].set_xticks(list(x))
            axes[0].set_xticklabels(base_models, rotation=18, ha="right")
            axes[0].set_ylim(0, 1.0)
            axes[0].set_ylabel("Open-Set CHAIR (Lower is Better)")
            axes[0].set_title("Stage 5: Open-Set Hallucination by VLM Backbone")
            axes[0].legend()

            s5_sum = results_dir / "stage5_summary.json"
            if s5_sum.exists():
                s5d = json.loads(s5_sum.read_text(encoding="utf-8")).get("stratified_generalization", {}).get("by_dataset", {})
                dsets = list(s5d.keys())
                axes[1].bar(dsets, [s5d[d]["ACC"] for d in dsets], color="#55A868", label="ACC")
                axes[1].bar(dsets, [s5d[d]["graph_F1"] for d in dsets], width=0.4, alpha=0.75, color="#8172B3", label="Graph F1")
                axes[1].set_ylim(0, 1.0)
                axes[1].set_ylabel("Score")
                axes[1].set_title("Stage 5: Cross-Dataset Generalization")
                axes[1].legend()

            fig.tight_layout()
            fig.savefig(plots_dir / "stage5_cross_model_dataset.png")
            fig.savefig(plots_dir / "stage5_cross_model_dataset.pdf")
            plt.close(fig)
