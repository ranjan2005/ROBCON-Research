"""Stage 5 Runner: Cross-Dataset, Large-Model Scale/Portability, Model x Dataset x Attack ANOVA, and Human Eval Export."""

import json
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
from scipy import stats

from .common import bootstrap_ci, write_csv


def stratify_results(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Stratify rows by dataset, NoCaps domain, object visibility, and scene complexity (G1-G4)."""
    def _agg(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        acc_m, acc_lo, acc_hi = bootstrap_ci([r["ACC"] for r in sub])
        rc_m, _, _ = bootstrap_ci([r["RC"] for r in sub])
        gf1_m, _, _ = bootstrap_ci([r["graph_F1"] for r in sub])
        dep_m, _, _ = bootstrap_ci([r["dep_violation_rate"] for r in sub])
        return {
            "n": len(sub),
            "ACC": round(acc_m, 4),
            "ACC_ci": [round(acc_lo, 4), round(acc_hi, 4)],
            "RC": round(rc_m, 4),
            "graph_F1": round(gf1_m, 4),
            "dep_violation_rate": round(dep_m, 4),
        }

    return {
        "by_dataset": {d: _agg([r for r in rows if r["dataset"] == d]) for d in sorted({r["dataset"] for r in rows})},
        "by_nocaps_domain": {d: _agg([r for r in rows if r["nocaps_domain"] == d]) for d in sorted({r["nocaps_domain"] for r in rows})},
        "by_visibility": {v: _agg([r for r in rows if r["visibility"] == v]) for v in sorted({r["visibility"] for r in rows})},
        "by_complexity": {c: _agg([r for r in rows if r["scene_complexity"] == c]) for c in sorted({r["scene_complexity"] for r in rows})},
    }


def fit_model_dataset_attack_anova(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Fit Y = b0 + bM*M + bD*D + bA*A + bMD*MD + bMA*MA + bDA*DA + bMDA*MDA + eps."""
    if len(rows) < 8:
        return {"warning": "insufficient_rows_for_mda_anova"}

    models = sorted({r["model"] for r in rows})
    datasets = sorted({r["dataset"] for r in rows})
    attacks = sorted({r["attack"] for r in rows})
    if len(models) < 2 or len(datasets) < 2 or len(attacks) < 2:
        return {"warning": "need_at_least_2_levels_each_for_M_D_A"}

    m_idx = {m: float(i) for i, m in enumerate(models)}
    d_idx = {d: float(i) for i, d in enumerate(datasets)}
    a_idx = {a: float(i) for i, a in enumerate(attacks)}

    y = np.asarray([float(r["ACC"]) for r in rows], dtype=float)
    M = np.asarray([m_idx[r["model"]] for r in rows], dtype=float)
    D = np.asarray([d_idx[r["dataset"]] for r in rows], dtype=float)
    A = np.asarray([a_idx[r["attack"]] for r in rows], dtype=float)

    X = np.column_stack([np.ones_like(M), M, D, A, M * D, M * A, D * A, M * D * A])
    names = ["intercept", "beta_M", "beta_D", "beta_A", "beta_MD", "beta_MA", "beta_DA", "beta_MDA"]
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = max(1, len(y) - X.shape[1])
    sigma2 = float(np.sum(resid ** 2) / dof)
    se = np.sqrt(np.maximum(1e-12, np.diag(sigma2 * np.linalg.pinv(X.T @ X))))
    t_vals = beta / se
    p_vals = 2.0 * (1.0 - stats.t.cdf(np.abs(t_vals), df=dof))
    return {
        name: {"coef": round(float(b), 6), "t": round(float(t), 4), "p_value": float(p)}
        for name, b, t, p in zip(names, beta, t_vals, p_vals)
    }


def export_blind_human_eval_sheet(
    sample_records: List[Dict[str, str]],
    out_csv: Path,
) -> None:
    """Export blind A/B/C/D comparison sheet for G5 Human Semantic Evaluation."""
    blind_rows = []
    for rec in sample_records:
        blind_rows.append({
            "sample_id": rec["sample_id"],
            "clean_image_path": rec.get("clean_image_path", ""),
            "adv_image_path": rec.get("adv_image_path", ""),
            "system_blind_id": rec["blind_id"],
            "candidate_caption": rec["caption"],
            "entities_correct_1to5": "",
            "attributes_correct_1to5": "",
            "relations_correct_1to5": "",
            "hallucination_count": "",
            "appropriate_generalization_yn": "",
            "overly_generic_yn": "",
            "semantically_faithful_1to5": "",
        })
    write_csv(blind_rows, out_csv)


def run_stage5_generalization(rows: List[Dict[str, Any]], out_dir: Path) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    strat = stratify_results(rows)
    mda = fit_model_dataset_attack_anova(rows)
    res = {"stratified_generalization": strat, "model_dataset_attack_anova": mda}
    (out_dir / "stage5_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res
