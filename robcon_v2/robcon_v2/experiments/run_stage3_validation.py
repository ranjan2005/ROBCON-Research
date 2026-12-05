"""Stage 3 Runner: Core Method & Mechanism Coupling Validation (Experiments 17-23, A+B vs AB)."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..configs.default_config import RobconConfig
from ..data.manifest import ManifestEntry
from ..models.robcon_system import ROBCONv2System
from .common import bootstrap_ci, evaluate_predictions, write_csv


MECHANISM_MODES = [
    ("raw", "Original Baseline"),
    ("independent", "Independent (A+B)"),
    ("sequential", "Sequential (Entities -> Relations)"),
    ("reverse_sequential", "Reverse Sequential (Relations -> Entities)"),
    ("iterative", "Iterative Alternating Refinement"),
    ("joint_robcon", "Joint ROBCON (Coupled AB)"),
]


def run_stage3_validation(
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
    config: Optional[RobconConfig] = None,
) -> Dict[str, Any]:
    """Compare raw baseline vs Independent vs Sequential vs Reverse-Seq vs Iterative vs Joint ROBCON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = config or RobconConfig()
    robcon = ROBCONv2System(cfg)

    all_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for mode_key, label in MECHANISM_MODES:
        rows = evaluate_predictions(
            entries=entries,
            clean_preds=clean_preds,
            adv_preds=adv_preds,
            model_name=label,
            attack_name=attack_name,
            eps_255=eps_255,
            robcon_system=None if mode_key == "raw" else robcon,
            solver_mode=None if mode_key == "raw" else mode_key,
            node_visual_scores_map=node_visual_scores_map,
            edge_visual_scores_map=edge_visual_scores_map,
            superclass_scores_map=superclass_scores_map,
            clean_node_visual_scores_map=clean_node_visual_scores_map,
        )
        all_rows.extend(rows)

        acc_m, acc_lo, acc_hi = bootstrap_ci([r["ACC"] for r in rows])
        rc_m, _, _ = bootstrap_ci([r["RC"] for r in rows])
        gf1_m, _, _ = bootstrap_ci([r["graph_F1"] for r in rows])
        chair_m, _, _ = bootstrap_ci([r["CHAIR"] for r in rows])
        os_chair_m, _, _ = bootstrap_ci([r.get("os_CHAIR", r["CHAIR"]) for r in rows])
        broad_oc_m, _, _ = bootstrap_ci([r.get("broad_obj_recall", r["OC"]) for r in rows])
        obj_p_m, _, _ = bootstrap_ci([r["obj_P"] for r in rows])
        rel_p_m, _, _ = bootstrap_ci([r["rel_P"] for r in rows])
        dep_viol_m, _, _ = bootstrap_ci([r["dep_violation_rate"] for r in rows])
        r_util_m, _, _ = bootstrap_ci([r["R_utility"] for r in rows])
        j_m, _, _ = bootstrap_ci([r["J_tradeoff"] for r in rows])
        cg_m, _, _ = bootstrap_ci([r["coupling_gain"] for r in rows])

        nov_tot = sum(r["novel_count"] for r in rows)
        nov_ok = sum(r["novel_exact_recalled"] + r["novel_superclass_recalled"] for r in rows)
        nov_sub = sum(r["novel_familiar_sub"] for r in rows)

        summary_rows.append({
            "mode": mode_key,
            "label": label,
            "ACC_mean": round(acc_m, 4),
            "ACC_ci95_lo": round(acc_lo, 4),
            "ACC_ci95_hi": round(acc_hi, 4),
            "RC_mean": round(rc_m, 4),
            "graph_F1_mean": round(gf1_m, 4),
            "CHAIR_mean": round(chair_m, 4),
            "os_CHAIR_mean": round(os_chair_m, 4),
            "broad_OC_mean": round(broad_oc_m, 4),
            "obj_P_mean": round(obj_p_m, 4),
            "rel_P_mean": round(rel_p_m, 4),
            "dep_violation_rate": round(dep_viol_m, 4),
            "R_utility": round(r_util_m, 4),
            "J_tradeoff": round(j_m, 4),
            "coupling_gain": round(cg_m, 4),
            "open_set_grounded_recall": round(nov_ok / nov_tot, 4) if nov_tot > 0 else None,
            "familiar_sub_rate": round(nov_sub / nov_tot, 4) if nov_tot > 0 else None,
        })

    write_csv(all_rows, out_dir / "stage3_mechanism_rows.csv")
    write_csv(summary_rows, out_dir / "stage3_ab_vs_aplus_b_summary.csv")
    (out_dir / "stage3_summary.json").write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    return {"summary": summary_rows, "n_rows": len(all_rows)}
