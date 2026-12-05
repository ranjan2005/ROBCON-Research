"""Stage 1 Runner: Research-Gap Experiments RG1-RG12 (Experiments 1-12)."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

from ..attacks.attack_suite import AttackSuite
from ..backbones.adapters import MODEL_REGISTRY, try_load_backbone
from ..data.manifest import ManifestEntry, build_local_benchmark_manifest, load_manifest, save_manifest
from .common import (
    bootstrap_ci,
    compute_correlations,
    evaluate_predictions,
    run_attack_and_generate_captions,
    write_csv,
)


def summarize_stage1_gap(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute RG1-RG12 summary tables from per-sample evaluation rows."""
    if not rows:
        return {"error": "no_rows"}

    # Group A/B/C/D percentages (RG3 / M5)
    groups = [r["stability_group"] for r in rows]
    n = len(groups)
    group_pct = {g: round(100.0 * groups.count(g) / n, 2) for g in ("A", "B", "C", "D")}

    # RG3 Correlation: delta_CIDEr vs RD (1 - ACC)
    d_cider = [r["delta_CIDEr"] for r in rows]
    rd_vals = [r["RD"] for r in rows]
    corr = compute_correlations(d_cider, rd_vals)

    # RG4: Per-component degradation
    oc_mean, oc_lo, oc_hi = bootstrap_ci([r["OC"] for r in rows])
    ac_mean, ac_lo, ac_hi = bootstrap_ci([r["AC"] for r in rows])
    rc_mean, rc_lo, rc_hi = bootstrap_ci([r["RC"] for r in rows])

    # RG5: Relation-collapse taxonomy + P(rel fail | entities ok)
    rel_keys = [
        "rel_preservation", "rel_deletion", "rel_reversal",
        "rel_substitution", "rel_spatial_corruption", "rel_interaction_corruption", "rel_generalization",
    ]
    rel_totals = {k: sum(r[k] for r in rows) for k in rel_keys}
    tot_rels = max(1, sum(rel_totals.values()))
    rel_tax_pct = {k: round(100.0 * v / tot_rels, 2) for k, v in rel_totals.items()}

    rf_num = sum(r["rel_fail_given_entities_ok_num"] for r in rows)
    rf_den = sum(r["rel_fail_given_entities_ok_den"] for r in rows)
    p_rel_fail_given_ent = rf_num / rf_den if rf_den > 0 else 0.0

    # RG8: Conditional relation reliability across CC / CI / IC / II
    cond_rel = {}
    for q in ("CC", "CI", "IC", "II"):
        ok = sum(r[f"cond_{q}_ok"] for r in rows)
        tot = sum(r[f"cond_{q}_total"] for r in rows)
        cond_rel[q] = {"ok": ok, "total": tot, "rate": round(ok / tot, 4) if tot > 0 else None}

    # RG9-RG10: Open-set seen vs novel & familiar-category substitution
    seen_tot = sum(r["seen_count"] for r in rows)
    seen_ok = sum(r["seen_recalled"] for r in rows)
    nov_tot = sum(r["novel_count"] for r in rows)
    nov_ex = sum(r["novel_exact_recalled"] for r in rows)
    nov_sup = sum(r["novel_superclass_recalled"] for r in rows)
    nov_sub = sum(r["novel_familiar_sub"] for r in rows)

    # RG11: Relation robustness conditional on seen/unseen endpoints
    os_rel = {}
    for q in ("SS", "SU", "US", "UU"):
        ok = sum(r[f"os_rel_{q}_ok"] for r in rows)
        tot = sum(r[f"os_rel_{q}_tot"] for r in rows)
        os_rel[q] = {"ok": ok, "total": tot, "rate": round(ok / tot, 4) if tot > 0 else None}

    return {
        "n_rows": n,
        "rg3_caption_vs_graph_corr": corr,
        "rg3_stability_groups_pct": group_pct,
        "rg4_component_ci": {
            "OC": [oc_mean, oc_lo, oc_hi],
            "AC": [ac_mean, ac_lo, ac_hi],
            "RC": [rc_mean, rc_lo, rc_hi],
        },
        "rg5_relation_taxonomy_pct": rel_tax_pct,
        "rg5_p_rel_fail_given_entities_ok": round(p_rel_fail_given_ent, 4),
        "rg8_conditional_relation_reliability": cond_rel,
        "rg9_rg10_openset": {
            "seen_recall": round(seen_ok / seen_tot, 4) if seen_tot > 0 else None,
            "novel_exact_recall": round(nov_ex / nov_tot, 4) if nov_tot > 0 else None,
            "novel_superclass_recall": round((nov_ex + nov_sup) / nov_tot, 4) if nov_tot > 0 else None,
            "familiar_substitution_rate": round(nov_sub / nov_tot, 4) if nov_tot > 0 else None,
        },
        "rg11_openset_relation_quadrants": os_rel,
    }


def run_stage1(
    out_dir: Path,
    manifest_path: Optional[Path] = None,
    models: Optional[List[str]] = None,
    attacks: Optional[List[str]] = None,
    eps_sweep: Optional[List[int]] = None,
    bacon_paths: Optional[Dict[str, str]] = None,
    precomputed_captions: Optional[Dict[str, Dict[str, Dict[str, str]]]] = None,
) -> Dict[str, Any]:
    """Execute Stage 1 (RG1-RG12). Supports live VLMs or precomputed caption dicts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if manifest_path and manifest_path.exists():
        entries = load_manifest(manifest_path)
    else:
        entries = build_local_benchmark_manifest(out_dir / "local_data")
        save_manifest(entries, out_dir / "manifest.json")

    models = models or ["BACON", "LLaVA-1.5-7B", "BLIP-2", "InstructBLIP"]
    attacks = attacks or ["FGSM", "PGD-20", "CoA-100"]
    eps_sweep = eps_sweep or [1, 2, 4, 8, 16]

    all_rows: List[Dict[str, Any]] = []
    model_status: Dict[str, str] = {}
    attack_suite = AttackSuite()

    if precomputed_captions is not None:
        # Dict structure: precomputed_captions[model_name][attack_key] = {sample_id: caption}
        for m_name, atk_dict in precomputed_captions.items():
            model_status[m_name] = "Evaluated (precomputed)"
            cln_preds = atk_dict.get("clean", {})
            for atk_key, adv_preds in atk_dict.items():
                if atk_key == "clean":
                    continue
                if "_eps" in atk_key:
                    a_name, e_str = atk_key.split("_eps", 1)
                    eps_val = int(e_str)
                else:
                    a_name, eps_val = atk_key, 8
                rows = evaluate_predictions(
                    entries=entries,
                    clean_preds=cln_preds,
                    adv_preds=adv_preds,
                    model_name=m_name,
                    attack_name=a_name,
                    eps_255=eps_val,
                    robcon_system=None,
                )
                all_rows.extend(rows)
    else:
        for m_name in models:
            bb = try_load_backbone(m_name, bacon_paths=bacon_paths, load_4bit=True)
            if bb is None:
                model_status[m_name] = "Not Run"
                continue
            model_status[m_name] = "Evaluated"
            for atk in attacks:
                budgets = eps_sweep if atk == "PGD-20" else [8]
                for eps in budgets:
                    cln_p, adv_p, audits = run_attack_and_generate_captions(
                        entries, bb, attack_suite, atk, eps, out_dir / "adv_images"
                    )
                    write_csv(audits, out_dir / f"audit_{m_name}_{atk}_eps{eps}.csv")
                    all_rows.extend(
                        evaluate_predictions(entries, cln_p, adv_p, m_name, atk, eps, robcon_system=None)
                    )

    write_csv(all_rows, out_dir / "stage1_rg1_rg12_rows.csv")
    summary = {
        "model_status": model_status,
        "overall_gap": summarize_stage1_gap(all_rows),
        "by_model": {
            m: summarize_stage1_gap([r for r in all_rows if r["model"] == m])
            for m in sorted({r["model"] for r in all_rows})
        },
        "by_attack": {
            a: summarize_stage1_gap([r for r in all_rows if r["attack"] == a])
            for a in sorted({r["attack"] for r in all_rows})
        },
    }
    (out_dir / "stage1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
