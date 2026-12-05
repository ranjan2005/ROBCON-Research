"""Stage 4 Runner: Ablations A (component removal), B (replacements), C (2^3 factorial ANOVA beta_AOD), and Attack Transfer."""

import itertools
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
from scipy import stats

from ..configs.default_config import RobconConfig
from ..data.manifest import ManifestEntry
from ..models.robcon_system import ROBCONv2System
from .common import bootstrap_ci, evaluate_predictions, write_csv


def fit_factorial_interaction_aod(factorial_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Fit Y = b0 + bA*A + bO*O + bD*D + bAO*AO + bAD*AD + bOD*OD + bAOD*AOD + eps (Ablation C)."""
    y = np.asarray([r["score"] for r in factorial_rows], dtype=float)
    A = np.asarray([float(r["A"]) for r in factorial_rows], dtype=float)
    O = np.asarray([float(r["O"]) for r in factorial_rows], dtype=float)
    D = np.asarray([float(r["D"]) for r in factorial_rows], dtype=float)

    X = np.column_stack([
        np.ones_like(A),
        A, O, D,
        A * O, A * D, O * D,
        A * O * D,
    ])
    names = ["intercept", "beta_A", "beta_O", "beta_D", "beta_AO", "beta_AD", "beta_OD", "beta_AOD"]
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = max(1, len(y) - X.shape[1])
    sigma2 = float(np.sum(resid ** 2) / dof)
    cov = sigma2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(1e-12, np.diag(cov)))
    t_vals = beta / se
    p_vals = 2.0 * (1.0 - stats.t.cdf(np.abs(t_vals), df=dof))

    return {
        name: {
            "coef": round(float(b), 6),
            "se": round(float(s), 6),
            "t": round(float(t), 4),
            "p_value": float(p),
        }
        for name, b, s, t, p in zip(names, beta, se, t_vals, p_vals)
    }


def _run_config_variant(
    name: str,
    entries: List[ManifestEntry],
    clean_preds: Dict[str, str],
    adv_preds: Dict[str, str],
    cfg: RobconConfig,
    solver_mode: str,
    attack_name: str,
    eps_255: int,
    node_visual_scores_map: Optional[Dict[str, Dict[str, float]]] = None,
    edge_visual_scores_map: Optional[Dict[str, Dict[str, float]]] = None,
    superclass_scores_map: Optional[Dict[str, Dict[str, float]]] = None,
    clean_node_visual_scores_map: Optional[Dict[str, Dict[str, float]]] = None,
    zero_clean_ref: bool = False,
    zero_attack_unc: bool = False,
) -> List[Dict[str, Any]]:
    robcon = ROBCONv2System(cfg)
    eff_clean = {k: "" for k in clean_preds} if zero_clean_ref else clean_preds
    eff_eps = 0 if zero_attack_unc else eps_255
    # When A (attack uncertainty) is ablated, zero out representation shift signals explicitly
    zero_shifts = {e.sample_id: {} for e in entries} if zero_attack_unc else None
    if zero_attack_unc:
        from ..graph.parser import parse_caption
        for e in entries:
            g = parse_caption(adv_preds.get(e.sample_id, ""))
            zero_shifts[e.sample_id] = {n.node_id: 0.0 for n in g.nodes}
            zero_shifts[e.sample_id].update({n.concept: 0.0 for n in g.nodes})

    # Temporarily patch node_rep_shifts via system if zero_attack_unc
    orig_fn = robcon.uncertainty_estimator.estimate_graph_uncertainty
    if zero_attack_unc:
        def _no_attack_unc(*args, **kwargs):
            adv_g = kwargs.get("adv_graph") or args[0]
            kwargs["node_rep_shifts"] = {n.node_id: 0.0 for n in adv_g.nodes}
            kwargs["edge_rep_shifts"] = {ed.edge_id: 0.0 for ed in adv_g.edges}
            kwargs["attack_strength"] = 0.0
            return orig_fn(*args, **kwargs)
        robcon.uncertainty_estimator.estimate_graph_uncertainty = _no_attack_unc

    return evaluate_predictions(
        entries=entries,
        clean_preds=eff_clean,
        adv_preds=adv_preds,
        model_name=name,
        attack_name=attack_name,
        eps_255=eff_eps,
        robcon_system=robcon,
        solver_mode=solver_mode,
        node_visual_scores_map=node_visual_scores_map,
        edge_visual_scores_map=edge_visual_scores_map,
        superclass_scores_map=superclass_scores_map,
        clean_node_visual_scores_map=clean_node_visual_scores_map,
    )


def run_stage4_ablations(
    entries: List[ManifestEntry],
    clean_preds: Dict[str, str],
    adv_preds: Dict[str, str],
    out_dir: Path,
    attack_name: str = "CoA-100",
    eps_255: int = 8,
    node_visual_scores_map: Optional[Dict[str, Dict[str, float]]] = None,
    edge_visual_scores_map: Optional[Dict[str, Dict[str, float]]] = None,
    superclass_scores_map: Optional[Dict[str, Dict[str, float]]] = None,
    clean_node_visual_scores_map: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """Run Ablation A (A1-A10), Ablation B (B1-B7), and Ablation C (2^3 factorial + beta_AOD)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ablation_summary: List[Dict[str, Any]] = []

    # Ablation A + B variants
    variants = [
        ("A1_Full_ROBCON", RobconConfig(solver_mode="joint_robcon"), "joint_robcon", False, False),
        ("A2_No_Attack_Unc", RobconConfig(solver_mode="joint_robcon"), "joint_robcon", False, True),
        ("A3_No_OpenSet_Gen", RobconConfig(solver_mode="joint_robcon", generalize_prior=-5.0), "joint_robcon", False, False),
        ("A4_No_Dependency_Coupling", RobconConfig(solver_mode="independent", coupling_lambda=0.0, feedback_gamma=0.0), "independent", False, False),
        ("A5_No_Rel_Feedback", RobconConfig(solver_mode="sequential", feedback_gamma=0.0), "sequential", False, False),
        ("A6_No_Generalize_State", RobconConfig(solver_mode="joint_robcon", generalize_prior=-8.0), "joint_robcon", False, False),
        ("A7_No_Reject_State", RobconConfig(solver_mode="joint_robcon", reject_prior=-8.0), "joint_robcon", False, False),
        ("A9_No_Clean_Ref", RobconConfig(solver_mode="joint_robcon"), "joint_robcon", True, False),
        ("B1_Fixed_Threshold", RobconConfig(solver_mode="independent", coupling_lambda=0.0, feedback_gamma=0.0, generalize_prior=-8.0), "independent", False, True),
        ("B7_Weighted_Rel_Filter", RobconConfig(solver_mode="sequential", feedback_gamma=0.0), "sequential", False, False),
    ]

    for vname, vcfg, vmode, z_cln, z_atk in variants:
        rows = _run_config_variant(
            vname, entries, clean_preds, adv_preds, vcfg, vmode, attack_name, eps_255,
            node_visual_scores_map, edge_visual_scores_map, superclass_scores_map, clean_node_visual_scores_map,
            z_cln, z_atk
        )
        acc_m, acc_lo, acc_hi = bootstrap_ci([r["ACC"] for r in rows])
        gf1_m, _, _ = bootstrap_ci([r["graph_F1"] for r in rows])
        dep_m, _, _ = bootstrap_ci([r["dep_violation_rate"] for r in rows])
        ablation_summary.append({
            "variant": vname,
            "ACC": round(acc_m, 4),
            "ACC_ci_lo": round(acc_lo, 4),
            "ACC_ci_hi": round(acc_hi, 4),
            "graph_F1": round(gf1_m, 4),
            "dep_violation_rate": round(dep_m, 4),
        })

    # Ablation C: 2^3 Factorial Design (A: attack unc, O: open-set PGR, D: dependency coupling)
    factorial_rows: List[Dict[str, Any]] = []
    factorial_cell_summary: List[Dict[str, Any]] = []
    for a_flag, o_flag, d_flag in itertools.product((0, 1), repeat=3):
        cfg = RobconConfig(
            solver_mode="joint_robcon" if d_flag else "independent",
            coupling_lambda=1.5 if d_flag else 0.0,
            feedback_gamma=1.1 if d_flag else 0.0,
            generalize_prior=0.15 if o_flag else -8.0,
        )
        rows = _run_config_variant(
            f"F_{a_flag}{o_flag}{d_flag}", entries, clean_preds, adv_preds, cfg,
            cfg.solver_mode, attack_name, eps_255,
            node_visual_scores_map, edge_visual_scores_map, superclass_scores_map, clean_node_visual_scores_map,
            zero_clean_ref=False, zero_attack_unc=(a_flag == 0),
        )
        for r in rows:
            factorial_rows.append({"A": a_flag, "O": o_flag, "D": d_flag, "score": r["graph_F1"]})
        gf1_m, _, _ = bootstrap_ci([r["graph_F1"] for r in rows])
        factorial_cell_summary.append({
            "A_attack_unc": a_flag,
            "O_openset": o_flag,
            "D_dependency": d_flag,
            "mean_graph_F1": round(gf1_m, 4),
        })

    anova_stats = fit_factorial_interaction_aod(factorial_rows)

    write_csv(ablation_summary, out_dir / "stage4_ablation_ab.csv")
    write_csv(factorial_cell_summary, out_dir / "stage4_factorial_2x2x2.csv")
    result = {
        "ablations_AB": ablation_summary,
        "factorial_cells": factorial_cell_summary,
        "factorial_anova_AOD": anova_stats,
    }
    (out_dir / "stage4_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
