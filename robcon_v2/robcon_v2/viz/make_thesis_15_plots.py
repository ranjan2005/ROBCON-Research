"""Generate all 15 non-synthetic publication figures directly from verified ROBCON v2 outputs."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "legend.frameon": True,
    "legend.framealpha": 0.85,
})


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png")
    plt.close(fig)


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def generate_15_thesis_plots(
    run_dir: Path = Path("robcon_v2_outputs/unique_run"),
    fig_dir: Path = Path("robcon_v2_thesis/figures"),
) -> List[Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    s1 = json.loads((run_dir / "stage1/stage1_summary.json").read_text(encoding="utf-8"))
    s1_rows = _read_csv(run_dir / "stage1/stage1_rg1_rg12_rows.csv")
    s3 = json.loads((run_dir / "stage3/stage3_summary.json").read_text(encoding="utf-8"))
    s4 = json.loads((run_dir / "stage4/stage4_summary.json").read_text(encoding="utf-8"))
    s4_ab = _read_csv(run_dir / "stage4/stage4_ablation_ab.csv")
    s4_fac = _read_csv(run_dir / "stage4/stage4_factorial_2x2x2.csv")
    s5 = json.loads((run_dir / "stage5/stage5_summary.json").read_text(encoding="utf-8"))
    s5_rows = _read_csv(run_dir / "stage5/stage5_cross_model_dataset_rows.csv")
    train_hist = json.loads((run_dir / "robcon_ab_checkpoint/train_history.json").read_text(encoding="utf-8"))
    bacon_sub = json.loads((run_dir / "bacon_stage2_subset/comparison_summary.json").read_text(encoding="utf-8"))

    # Fig 01: RG3 Caption vs Graph Decoupling & Groups A/B/C/D
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    tsim = np.array([float(r["text_similarity"]) for r in s1_rows])
    acc_v = np.array([float(r["ACC"]) for r in s1_rows])
    grp = [r["stability_group"] for r in s1_rows]
    grp_colors = {"A": "#55A868", "B": "#DD8452", "C": "#8172B3", "D": "#C44E52"}
    for g in ("A", "B", "C", "D"):
        mask = np.array([x == g for x in grp])
        axes[0].scatter(tsim[mask], acc_v[mask], s=10, alpha=0.35, color=grp_colors[g], label=f"Group {g}")
    axes[0].axvline(0.55, color="black", ls="--", lw=1)
    axes[0].axhline(0.55, color="black", ls="--", lw=1)
    axes[0].set_xlabel("Caption Text Similarity (Clean vs. Adv)")
    axes[0].set_ylabel("All-Component Semantic Consistency (ACC)")
    corr = s1["overall_gap"]["rg3_caption_vs_graph_corr"]
    axes[0].set_title(f"RG3: Text vs. Graph (r={corr['pearson_r']:.3f}, rho={corr['spearman_rho']:.3f})")
    axes[0].legend(markerscale=1.8, loc="upper left", fontsize=8)

    g_pct = s1["overall_gap"]["rg3_stability_groups_pct"]
    g_names = ["A (Both OK)", "B (Text Bad)", "C (Graph Bad)", "D (Both Bad)"]
    g_vals = [g_pct["A"], g_pct["B"], g_pct["C"], g_pct["D"]]
    bars = axes[1].bar(g_names, g_vals, color=[grp_colors[k] for k in ("A", "B", "C", "D")])
    for b, v in zip(bars, g_vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.2f}%", ha="center", fontsize=8.5)
    axes[1].set_ylim(0, 50)
    axes[1].set_ylabel("Percentage of Rows (%)")
    axes[1].set_title(f"Stability Group Distribution (n={len(s1_rows)})")
    axes[1].tick_params(axis="x", rotation=12)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig01_rg3_stability_quadrants")

    # Fig 02: RG4 Overall Component Consistency (95% CI)
    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    comp_ci = s1["overall_gap"]["rg4_component_ci"]
    names = ["OC (Objects)", "AC (Attributes)", "RC (Relations)"]
    keys = ["OC", "AC", "RC"]
    means = [comp_ci[k][0] for k in keys]
    errs = [[comp_ci[k][0] - comp_ci[k][1] for k in keys], [comp_ci[k][2] - comp_ci[k][0] for k in keys]]
    bars = ax.bar(names, means, yerr=errs, capsize=5, color=["#4C72B0", "#DD8452", "#C44E52"])
    for b, m in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, m + 0.035, f"{m:.4f}", ha="center", fontsize=9)
    ax.set_ylim(0, 0.92)
    ax.set_ylabel("Adversarial Consistency (95% CI)")
    ax.set_title("Result 2 (RG4): Component-Wise Degradation Asymmetry")
    _save_fig(fig, fig_dir, "fig02_rg4_component_asymmetry")

    # Fig 03: RG4 Per-Model Component Breakdown across 5 VLMs
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    m_order = ["BLIP", "BLIP-2", "LLaVA-1.5-7B", "InstructBLIP", "Qwen2.5-VL-3B"]
    x = np.arange(len(m_order))
    w = 0.25
    oc_m = [s1["by_model"][m]["rg4_component_ci"]["OC"][0] for m in m_order]
    ac_m = [s1["by_model"][m]["rg4_component_ci"]["AC"][0] for m in m_order]
    rc_m = [s1["by_model"][m]["rg4_component_ci"]["RC"][0] for m in m_order]
    ax.bar(x - w, oc_m, width=w, label="OC (Objects)", color="#4C72B0")
    ax.bar(x, ac_m, width=w, label="AC (Attributes)", color="#DD8452")
    ax.bar(x + w, rc_m, width=w, label="RC (Relations)", color="#C44E52")
    ax.set_xticks(x)
    ax.set_xticklabels(m_order, rotation=15, ha="right")
    ax.set_ylim(0, 0.95)
    ax.set_ylabel("Mean Consistency")
    ax.set_title("Result 3 (RG4): Per-VLM Object, Attribute, and Relation Consistency")
    ax.legend()
    _save_fig(fig, fig_dir, "fig03_rg4_per_model_components")

    # Fig 04: RG5 Relation-Collapse Failure Taxonomy
    fig, ax = plt.subplots(figsize=(7.6, 4.1))
    tax = s1["overall_gap"]["rg5_relation_taxonomy_pct"]
    t_keys = list(tax.keys())
    t_vals = [tax[k] for k in t_keys]
    t_labels = [k.replace("rel_", "").replace("_", " ").title() for k in t_keys]
    bars = ax.barh(t_labels, t_vals, color=["#55A868" if "preservation" in k else "#C44E52" for k in t_keys])
    for b, v in zip(bars, t_vals):
        ax.text(v + 1.0, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", fontsize=8.5)
    ax.set_xlim(0, 88)
    ax.set_xlabel("Share of Clean Reference Relations (%)")
    ax.set_title("Result 4 (RG5): Relation-Collapse Failure Taxonomy (2,760 Rows)")
    _save_fig(fig, fig_dir, "fig04_rg5_relation_taxonomy")

    # Fig 05: RG8 Conditional Relation Reliability Given Endpoint Status
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    rg8 = s1["overall_gap"]["rg8_conditional_relation_reliability"]
    q_labels = ["CC\n(Both OK)", "CI\n(Obj Bad)", "IC\n(Subj Bad)", "II\n(Both Bad)"]
    q_keys = ["CC", "CI", "IC", "II"]
    q_rates = [rg8[k]["rate"] for k in q_keys]
    q_tots = [rg8[k]["total"] for k in q_keys]
    bars = axes[0].bar(q_labels, q_rates, color=["#4C72B0", "#C44E52", "#C44E52", "#C44E52"])
    for b, r, tot in zip(bars, q_rates, q_tots):
        axes[0].text(b.get_x() + b.get_width() / 2, r + 0.03, f"{r:.4f}\n(n={tot})", ha="center", fontsize=8)
    axes[0].set_ylim(0, 0.96)
    axes[0].set_ylabel("Relation Survival Rate")
    axes[0].set_title("RG8: Endpoint-Conditioned Relation Survival")

    cc_models = [s1["by_model"][m]["rg8_conditional_relation_reliability"]["CC"]["rate"] for m in m_order]
    prel_fail = [s1["by_model"][m]["rg5_p_rel_fail_given_entities_ok"] for m in m_order]
    xm = np.arange(len(m_order))
    axes[1].bar(xm - 0.18, cc_models, width=0.35, label="P(Rel OK | CC)", color="#55A868")
    axes[1].bar(xm + 0.18, prel_fail, width=0.35, label="P(Rel Fail | Entities OK)", color="#DD8452")
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels(m_order, rotation=18, ha="right")
    axes[1].set_ylim(0, 1.08)
    axes[1].set_ylabel("Conditional Probability")
    axes[1].set_title("Per-VLM Residual Relation Collapse Under Intact Entities")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig05_rg8_conditional_reliability")

    # Fig 06: PGD-20 Epsilon Budget Sweep (eps in {1,2,4,8,16}) on BLIP & BLIP-2
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    eps_vals = [1, 2, 4, 8, 16]
    for bm, col, mk in (("BLIP", "#4C72B0", "o"), ("BLIP-2", "#DD8452", "s")):
        oc_e, rc_e, acc_e = [], [], []
        for ep in eps_vals:
            sub = [r for r in s1_rows if r["model"] == bm and r["attack"] == "PGD-20" and int(r["eps_255"]) == ep]
            oc_e.append(sum(float(r["OC"]) for r in sub) / len(sub))
            rc_e.append(sum(float(r["RC"]) for r in sub) / len(sub))
            acc_e.append(sum(float(r["ACC"]) for r in sub) / len(sub))
        axes[0].plot(eps_vals, acc_e, marker=mk, color=col, lw=2, label=f"{bm} ACC")
        axes[0].plot(eps_vals, oc_e, marker=mk, ls="--", color=col, lw=1.6, label=f"{bm} OC")
        axes[1].plot(eps_vals, rc_e, marker=mk, color=col, lw=2, label=f"{bm} RC")
    axes[0].set_xticks(eps_vals)
    axes[0].set_xlabel(r"PGD-20 $L_\infty$ Budget ($\epsilon / 255$)")
    axes[0].set_ylabel("Consistency Score")
    axes[0].set_title("Result 6 (RG6): ACC & Object Sensitivity vs. Budget")
    axes[0].set_ylim(0.25, 0.96)
    axes[0].legend(fontsize=8)
    axes[1].set_xticks(eps_vals)
    axes[1].set_xlabel(r"PGD-20 $L_\infty$ Budget ($\epsilon / 255$)")
    axes[1].set_ylabel("Relation Consistency (RC)")
    axes[1].set_title("Relation Degradation Trajectory Across Budgets")
    axes[1].set_ylim(0.05, 0.62)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig06_pgd_eps_sweep")

    # Fig 07: RG9-RG11 Open-Set Vulnerability & Relation Quadrants
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2))
    xm = np.arange(len(m_order))
    seen_r = [s1["by_model"][m]["rg9_rg10_openset"]["seen_recall"] for m in m_order]
    nov_r = [s1["by_model"][m]["rg9_rg10_openset"]["novel_exact_recall"] for m in m_order]
    fam_s = [s1["by_model"][m]["rg9_rg10_openset"]["familiar_substitution_rate"] for m in m_order]
    axes[0].bar(xm - 0.25, seen_r, width=0.25, label="Seen Recall", color="#4C72B0")
    axes[0].bar(xm, nov_r, width=0.25, label="Novel Exact Recall", color="#55A868")
    axes[0].bar(xm + 0.25, fam_s, width=0.25, label="Familiar Sub. Rate", color="#C44E52")
    axes[0].set_xticks(xm)
    axes[0].set_xticklabels(m_order, rotation=18, ha="right")
    axes[0].set_ylim(0, 0.90)
    axes[0].set_ylabel("Rate")
    axes[0].set_title("RG9-10: Open-Set Collapse & Familiar Substitution")
    axes[0].legend(fontsize=8)

    oq = s1["overall_gap"]["rg11_openset_relation_quadrants"]
    oq_keys = ["SS", "SU", "US", "UU"]
    oq_vals = [oq[k]["rate"] for k in oq_keys]
    bars = axes[1].bar(["SS\n(Seen-Seen)", "SU\n(Seen-Unseen)", "US\n(Unseen-Seen)", "UU\n(Both Unseen)"], oq_vals, color=["#4C72B0", "#8172B3", "#DD8452", "#C44E52"])
    for b, v in zip(bars, oq_vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.4f}", ha="center", fontsize=8.5)
    axes[1].set_ylim(0, 0.50)
    axes[1].set_ylabel("Relation Survival Rate")
    axes[1].set_title("RG11: Open-Set Relation Quadrant Survival")
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig07_rg9_rg11_openset")

    # Fig 08: Attack Family Comparison (FGSM vs PGD-20 vs CoA-100 at eps=8)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
    atks = ["FGSM", "PGD-20", "CoA-100"]
    xa = np.arange(len(atks))
    atk_oc, atk_ac, atk_rc, atk_acc = [], [], [], []
    for ak in atks:
        sub = [r for r in s1_rows if r["attack"] == ak and int(r["eps_255"]) == 8]
        atk_oc.append(sum(float(r["OC"]) for r in sub) / len(sub))
        atk_ac.append(sum(float(r["AC"]) for r in sub) / len(sub))
        atk_rc.append(sum(float(r["RC"]) for r in sub) / len(sub))
        atk_acc.append(sum(float(r["ACC"]) for r in sub) / len(sub))
    axes[0].bar(xa - 0.27, atk_oc, width=0.18, label="OC", color="#4C72B0")
    axes[0].bar(xa - 0.09, atk_ac, width=0.18, label="AC", color="#DD8452")
    axes[0].bar(xa + 0.09, atk_rc, width=0.18, label="RC", color="#C44E52")
    axes[0].bar(xa + 0.27, atk_acc, width=0.18, label="ACC", color="#55A868")
    axes[0].set_xticks(xa)
    axes[0].set_xticklabels(atks)
    axes[0].set_ylim(0, 0.88)
    axes[0].set_ylabel("Mean Consistency (eps=8)")
    axes[0].set_title("Result 8: Attack Family Impact Across 5 VLMs (eps=8)")
    axes[0].legend(fontsize=8)

    # Heatmap of ACC (Model x Attack at eps=8)
    mat = np.zeros((len(m_order), len(atks)))
    for i, bm in enumerate(m_order):
        for j, ak in enumerate(atks):
            sub = [r for r in s1_rows if r["model"] == bm and r["attack"] == ak and int(r["eps_255"]) == 8]
            mat[i, j] = sum(float(r["ACC"]) for r in sub) / max(1, len(sub))
    im = axes[1].imshow(mat, cmap="YlGnBu", vmin=0.25, vmax=0.75, aspect="auto")
    axes[1].set_xticks(range(len(atks)))
    axes[1].set_xticklabels(atks)
    axes[1].set_yticks(range(len(m_order)))
    axes[1].set_yticklabels(m_order)
    for i in range(len(m_order)):
        for j in range(len(atks)):
            axes[1].text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", color="black" if mat[i, j] < 0.55 else "white", fontsize=8.5)
    axes[1].set_title("ACC Matrix: VLM Backbone x Attack (eps=8)")
    axes[1].grid(False)
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig08_by_attack_comparison")

    # Fig 09: Stage 2 Training Loss + 13B BACON vs ROBCON-BACON Subset
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1))
    eps_t = [h["epoch"] for h in train_hist]
    loss_t = [h["mean_loss"] for h in train_hist]
    axes[0].plot(eps_t, loss_t, marker="o", lw=2.5, markersize=8, color="#4C72B0")
    for ep_i, lv in zip(eps_t, loss_t):
        axes[0].text(ep_i, lv + 0.08, f"{lv:.4f}", ha="center", fontsize=9)
    axes[0].set_xticks(eps_t)
    axes[0].set_ylim(4.4, 6.0)
    axes[0].set_xlabel("Training Epoch (24 Paired Samples x 2 Views)")
    axes[0].set_ylabel("Mean Coupled LoRA + Equilibrium Loss")
    axes[0].set_title("Stage 2 Convergence (BACON 13B, 8GB VRAM)")

    v_keys = ["BACON_raw", "BACON_plus_ROBCON_AB", "ROBCON_BACON_Stage2_raw", "ROBCON_BACON_Stage2_plus_AB"]
    v_lbls = ["BACON\n(raw)", "BACON+\nROBCON-AB", "ROBCON-\nBACON (S2)", "ROBCON-BACON\n+ROBCON-AB"]
    xv = np.arange(len(v_keys))
    ac_v = [bacon_sub["variants"][k]["AC_mean"] for k in v_keys]
    ch_v = [bacon_sub["variants"][k]["CHAIR_mean"] for k in v_keys]
    os_v = [bacon_sub["variants"][k]["os_CHAIR_mean"] for k in v_keys]
    axes[1].bar(xv - 0.25, ac_v, width=0.25, label="AC (Higher Better)", color="#55A868")
    axes[1].bar(xv, ch_v, width=0.25, label="CHAIR (Lower Better)", color="#DD8452")
    axes[1].bar(xv + 0.25, os_v, width=0.25, label="os_CHAIR (Lower Better)", color="#C44E52")
    axes[1].set_xticks(xv)
    axes[1].set_xticklabels(v_lbls, fontsize=8)
    axes[1].set_ylim(0, 1.25)
    axes[1].set_ylabel("Score")
    axes[1].set_title("13B BACON vs. Stage-2 ROBCON-BACON (n=4 Subset)")
    axes[1].legend(fontsize=7.5, loc="upper center", ncol=3)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig09_stage2_bacon_subset")

    # Fig 10: Stage 3 Solver Modes (A+B vs Coupled AB)
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    xs = np.arange(len(s3))
    s3_lbls = ["Raw", "Independent\n(A+B)", "Sequential\n(E->R)", "Reverse Seq\n(R->E)", "Iterative", "Joint ROBCON\n(Coupled AB)"]
    ax.bar(xs - 0.27, [r["ACC_mean"] for r in s3], width=0.18, label="ACC", color="#4C72B0")
    ax.bar(xs - 0.09, [r["RC_mean"] for r in s3], width=0.18, label="RC", color="#DD8452")
    ax.bar(xs + 0.09, [r["graph_F1_mean"] for r in s3], width=0.18, label="Graph F1", color="#8172B3")
    ax.bar(xs + 0.27, [1.0 - r["dep_violation_rate"] for r in s3], width=0.18, label="1 - Dep. Viol.", color="#55A868")
    ax.set_xticks(xs)
    ax.set_xticklabels(s3_lbls, fontsize=8.5)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Metric Score")
    ax.set_title("Result 10 (Stage 3): Uncoupled A+B vs. Coupled AB Solvers (LLaVA-1.5-7B CoA-100, n=120)")
    ax.legend(ncol=4, fontsize=8, loc="upper center")
    _save_fig(fig, fig_dir, "fig10_stage3_solver_modes")

    # Fig 11: Stage 3 Hallucination, Substitution & Coupling Gain Tradeoff
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    axes[0].plot(xs, [r["os_CHAIR_mean"] for r in s3], marker="o", lw=2, color="#C44E52", label="os_CHAIR")
    axes[0].plot(xs, [r["familiar_sub_rate"] for r in s3], marker="s", lw=2, color="#DD8452", label="Familiar Sub. Rate")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(s3_lbls, rotation=18, ha="right", fontsize=8)
    axes[0].set_ylim(0.10, 0.58)
    axes[0].set_ylabel("Error Rate (Lower is Better)")
    axes[0].set_title("Open-Set Hallucination & Substitution Suppression")
    axes[0].legend(fontsize=8)

    cg_vals = [r["coupling_gain"] for r in s3]
    bars = axes[1].bar(s3_lbls, cg_vals, color=["#8C8C8C", "#8C8C8C", "#4C72B0", "#DD8452", "#8172B3", "#55A868"])
    for b, v in zip(bars, cg_vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.3f}", ha="center", fontsize=8)
    axes[1].set_ylim(0, 1.42)
    axes[1].set_ylabel("Coupling Gain")
    axes[1].set_title("Entity-Relation Bidirectional Coupling Gain")
    axes[1].tick_params(axis="x", rotation=18, labelsize=8)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig11_stage3_hallucination_tradeoff")

    # Fig 12: Stage 4 Mechanism Ablations (A1-A9, B1, B7)
    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    y4 = np.arange(len(s4_ab))
    v4_names = [r["variant"] for r in s4_ab]
    v4_acc = [float(r["ACC"]) for r in s4_ab]
    v4_gf1 = [float(r["graph_F1"]) for r in s4_ab]
    v4_dep = [float(r["dep_violation_rate"]) for r in s4_ab]
    ax.barh(y4 + 0.18, v4_acc, height=0.34, label="ACC", color="#4C72B0")
    ax.barh(y4 - 0.18, v4_gf1, height=0.34, label="Graph F1", color="#8172B3")
    for yi, dv in zip(y4, v4_dep):
        if dv > 0:
            ax.text(max(v4_acc[yi], v4_gf1[yi]) + 0.015, yi, f"dep_viol={dv:.4f}", va="center", color="#C44E52", fontsize=8, fontweight="bold")
    ax.set_yticks(y4)
    ax.set_yticklabels(v4_names, fontsize=8.5)
    ax.set_xlim(0, 0.65)
    ax.set_xlabel("Score (n=120)")
    ax.set_title("Result 12 (Stage 4): Systematic Mechanism Ablations (A & B)")
    ax.legend(loc="lower right", fontsize=8.5)
    _save_fig(fig, fig_dir, "fig12_stage4_ablations")

    # Fig 13: Stage 4 2^3 Factorial Cells (A x O x D) & Beta_AOD Coefficients
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2))
    cell_lbls = [f"A{r['A_attack_unc']}O{r['O_openset']}D{r['D_dependency']}" for r in s4_fac]
    cell_vals = [float(r["mean_graph_F1"]) for r in s4_fac]
    bars = axes[0].bar(cell_lbls, cell_vals, color=["#4C72B0" if r["O_openset"] == "0" else "#55A868" for r in s4_fac])
    for b, v in zip(bars, cell_vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.4f}", ha="center", fontsize=7.5, rotation=0)
    axes[0].set_ylim(0, 0.44)
    axes[0].set_ylabel("Mean Graph F1")
    axes[0].set_title(r"$2^3$ Factorial Cells ($A \times O \times D$)")
    axes[0].tick_params(axis="x", rotation=25, labelsize=8)

    anova4 = s4["factorial_anova_AOD"]
    b_keys = ["beta_A", "beta_O", "beta_D", "beta_AO", "beta_AD", "beta_OD", "beta_AOD"]
    b_coefs = [anova4[k]["coef"] for k in b_keys]
    b_ses = [anova4[k]["se"] for k in b_keys]
    xb = np.arange(len(b_keys))
    axes[1].bar(xb, b_coefs, yerr=b_ses, capsize=4, color=["#C44E52" if anova4[k]["p_value"] < 0.05 else "#8172B3" for k in b_keys])
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels([k.replace("beta_", "b_") for k in b_keys], fontsize=8.5)
    axes[1].set_ylabel("OLS Effect Coefficient (+/- SE)")
    axes[1].set_title(r"Factorial ANOVA Effects ($\beta_O=-0.1043, p=0.0004$)")
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig13_stage4_factorial_anova")

    # Fig 14: Stage 5 Cross-Model Portability (5 VLMs, 3,600 Rows)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2))
    raw_os, rob_os, raw_fam, rob_fam = [], [], [], []
    for bm in m_order:
        r0 = [r for r in s5_rows if r["model"] == bm]
        r1 = [r for r in s5_rows if r["model"] == f"{bm}+ROBCON-AB"]
        raw_os.append(sum(float(r["os_CHAIR"]) for r in r0) / len(r0))
        rob_os.append(sum(float(r["os_CHAIR"]) for r in r1) / len(r1))
        raw_fam.append(sum(float(r["novel_familiar_sub"]) for r in r0) / max(1.0, sum(float(r["novel_count"]) for r in r0)))
        rob_fam.append(sum(float(r["novel_familiar_sub"]) for r in r1) / max(1.0, sum(float(r["novel_count"]) for r in r1)))
    axes[0].bar(xm - 0.18, raw_os, width=0.35, label="Raw Backbone", color="#C44E52")
    axes[0].bar(xm + 0.18, rob_os, width=0.35, label="+ROBCON-AB", color="#4C72B0")
    axes[0].set_xticks(xm)
    axes[0].set_xticklabels(m_order, rotation=18, ha="right")
    axes[0].set_ylim(0, 0.72)
    axes[0].set_ylabel("Open-Set CHAIR (Lower is Better)")
    axes[0].set_title("Result 14 (Stage 5): os_CHAIR Reduction Across 5 VLMs")
    axes[0].legend(fontsize=8.5)

    axes[1].bar(xm - 0.18, raw_fam, width=0.35, label="Raw Backbone", color="#DD8452")
    axes[1].bar(xm + 0.18, rob_fam, width=0.35, label="+ROBCON-AB", color="#55A868")
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels(m_order, rotation=18, ha="right")
    axes[1].set_ylim(0, 0.32)
    axes[1].set_ylabel("Familiar-Category Substitution Rate")
    axes[1].set_title("Familiar-Label Collapse Suppression Across 5 VLMs")
    axes[1].legend(fontsize=8.5)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig14_stage5_cross_model")

    # Fig 15: Stage 5 Cross-Dataset, NoCaps Domain & Complexity Stratification
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0))
    strat = s5["stratified_generalization"]
    ds_keys = list(strat["by_dataset"].keys())
    xd = np.arange(len(ds_keys))
    axes[0].bar(xd - 0.18, [strat["by_dataset"][k]["ACC"] for k in ds_keys], width=0.35, label="ACC", color="#4C72B0")
    axes[0].bar(xd + 0.18, [strat["by_dataset"][k]["graph_F1"] for k in ds_keys], width=0.35, label="Graph F1", color="#8172B3")
    axes[0].set_xticks(xd)
    axes[0].set_xticklabels(ds_keys, rotation=15, ha="right")
    axes[0].set_ylim(0, 0.65)
    axes[0].set_title("By Dataset (n=900 each)")
    axes[0].legend(fontsize=8)

    dom_keys = ["seen", "out-domain", "in-domain"]
    xdom = np.arange(len(dom_keys))
    axes[1].bar(xdom - 0.18, [strat["by_nocaps_domain"][k]["ACC"] for k in dom_keys], width=0.35, label="ACC", color="#55A868")
    axes[1].bar(xdom + 0.18, [strat["by_nocaps_domain"][k]["graph_F1"] for k in dom_keys], width=0.35, label="Graph F1", color="#DD8452")
    axes[1].set_xticks(xdom)
    axes[1].set_xticklabels(dom_keys, rotation=15, ha="right")
    axes[1].set_ylim(0, 0.65)
    axes[1].set_title("By NoCaps Domain Split")
    axes[1].legend(fontsize=8)

    cmp_keys = ["Low", "Medium", "High", "Compositional"]
    xc = np.arange(len(cmp_keys))
    axes[2].bar(xc - 0.18, [strat["by_complexity"][k]["ACC"] for k in cmp_keys], width=0.35, label="ACC", color="#4C72B0")
    axes[2].bar(xc + 0.18, [strat["by_complexity"][k]["graph_F1"] for k in cmp_keys], width=0.35, label="Graph F1", color="#C44E52")
    axes[2].set_xticks(xc)
    axes[2].set_xticklabels(cmp_keys, rotation=15, ha="right")
    axes[2].set_ylim(0, 0.72)
    axes[2].set_title("By Scene Complexity")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig15_stage5_cross_dataset_complexity")

    return sorted(fig_dir.glob("fig*.pdf"))


if __name__ == "__main__":
    outs = generate_15_thesis_plots()
    print(f"Generated {len(outs)} PDF figures:")
    for p in outs:
        print(" -", p)
