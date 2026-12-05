"""Shared evaluation, statistical testing, and experiment orchestration utilities."""

from collections import Counter
import csv
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
import numpy as np
from PIL import Image
from scipy import stats

from ..attacks.attack_suite import AttackSuite
from ..data.manifest import ManifestEntry
from ..graph.parser import parse_caption
from ..graph.schema import SceneGraph
from ..graph.taxonomy import is_seen_category
from ..metrics.semantic_metrics import (
    compute_bleu4,
    compute_cider_like,
    compute_rouge_l,
    evaluate_graph_pair,
    utility_adjusted_robustness,
)
from ..models.caption_reconstructor import EvidenceGroundedReconstructor
from ..models.robcon_system import ROBCONv2System


def bootstrap_ci(values: Iterable[float], n_boot: int = 1000, alpha: float = 0.05, seed: int = 0) -> Tuple[float, float, float]:
    arr = np.asarray([v for v in values if v is not None and not np.isnan(v)], dtype=float)
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    return float(arr.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def compute_correlations(xs: List[float], ys: List[float]) -> Dict[str, float]:
    if len(xs) < 3 or np.std(xs) < 1e-12 or np.std(ys) < 1e-12:
        return {"pearson_r": 0.0, "pearson_p": 1.0, "spearman_rho": 0.0, "spearman_p": 1.0}
    pr, pp = stats.pearsonr(xs, ys)
    sr, sp = stats.spearmanr(xs, ys)
    return {"pearson_r": float(pr), "pearson_p": float(pp), "spearman_rho": float(sr), "spearman_p": float(sp)}


def write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def evaluate_predictions(
    entries: List[ManifestEntry],
    clean_preds: Dict[str, str],
    adv_preds: Dict[str, str],
    model_name: str,
    attack_name: str,
    eps_255: int,
    robcon_system: Optional[ROBCONv2System] = None,
    solver_mode: Optional[str] = None,
    node_visual_scores_map: Optional[Dict[str, Dict[str, float]]] = None,
    edge_visual_scores_map: Optional[Dict[str, Dict[str, float]]] = None,
    superclass_scores_map: Optional[Dict[str, Dict[str, float]]] = None,
    clean_node_visual_scores_map: Optional[Dict[str, Dict[str, float]]] = None,
) -> List[Dict[str, Any]]:
    """Evaluate paired clean and adversarial predictions for every manifest sample."""
    rows: List[Dict[str, Any]] = []
    node_visual_scores_map = node_visual_scores_map or {}
    edge_visual_scores_map = edge_visual_scores_map or {}
    superclass_scores_map = superclass_scores_map or {}
    clean_node_visual_scores_map = clean_node_visual_scores_map or {}

    for entry in entries:
        sid = entry.sample_id
        if sid not in clean_preds or sid not in adv_preds:
            continue
        cln_cap = clean_preds[sid]
        adv_cap = adv_preds[sid]

        g_ref = parse_caption(entry.target_structured_caption or cln_cap)
        g_cln = parse_caption(cln_cap)
        g_adv = parse_caption(adv_cap)

        eq_res = None
        eval_adv_text = g_adv.overall_description or adv_cap
        if robcon_system is not None:
            out = robcon_system.reconstruct(
                adv_caption=adv_cap,
                clean_caption=cln_cap,
                adv_graph=g_adv,
                clean_graph=g_cln,
                node_visual_scores=node_visual_scores_map.get(sid),
                clean_node_visual_scores=clean_node_visual_scores_map.get(sid),
                edge_visual_scores=edge_visual_scores_map.get(sid),
                superclass_scores=superclass_scores_map.get(sid),
                attack_strength=float(eps_255) / 16.0 if eps_255 > 0 else 0.0,
                solver_mode=solver_mode,
            )
            g_pred = out["reconstructed_graph"]
            eq_res = out["equilibrium"]
            eval_adv_text = out["reconstructed_natural_caption"]
        else:
            g_pred = g_adv

        cln_nat = g_cln.overall_description or EvidenceGroundedReconstructor.to_natural_caption(g_cln)
        refs = entry.clean_captions or [cln_nat]
        clean_cider = compute_cider_like(cln_nat, refs)
        adv_cider = compute_cider_like(eval_adv_text, refs)
        clean_bleu4 = compute_bleu4(cln_nat, refs)
        adv_bleu4 = compute_bleu4(eval_adv_text, refs)
        adv_rouge = compute_rouge_l(eval_adv_text, refs)

        m = evaluate_graph_pair(
            ref_graph=g_ref,
            pred_graph=g_pred,
            eq_result=eq_res,
            clean_text=cln_nat,
            adv_text=eval_adv_text,
        )

        # Open-set relation conditional breakdown (seen/unseen subj x seen/unseen obj)
        pred_rels = g_pred.relation_set()
        os_rel = {"SS": [0, 0], "SU": [0, 0], "US": [0, 0], "UU": [0, 0]}
        for e in g_ref.edges:
            s_tag = "S" if is_seen_category(e.subject_concept) else "U"
            o_tag = "S" if is_seen_category(e.object_concept) else "U"
            k = s_tag + o_tag
            os_rel[k][1] += 1
            if e.canonical_tuple() in pred_rels:
                os_rel[k][0] += 1

        row: Dict[str, Any] = {
            "sample_id": sid,
            "dataset": entry.dataset,
            "nocaps_domain": entry.nocaps_domain,
            "visibility": entry.visibility_tag,
            "model": model_name,
            "solver_mode": solver_mode or "raw",
            "attack": attack_name,
            "eps_255": eps_255,
            "clean_CIDEr": clean_cider,
            "adv_CIDEr": adv_cider,
            "delta_CIDEr": clean_cider - adv_cider,
            "clean_BLEU4": clean_bleu4,
            "adv_BLEU4": adv_bleu4,
            "adv_ROUGE_L": adv_rouge,
            "R_utility": utility_adjusted_robustness(m["ACC"], clean_cider),
            "J_tradeoff": max(0.0, min(1.0, clean_cider / 120.0)) * m["graph_F1"],
            "coupling_gain": eq_res.coupling_gain if eq_res else 0.0,
            **{k: v for k, v in m.items() if k != "rel_outcomes"},
            "rel_preservation": m["rel_outcomes"].get("preservation", 0),
            "rel_deletion": m["rel_outcomes"].get("deletion", 0),
            "rel_reversal": m["rel_outcomes"].get("reversal", 0),
            "rel_substitution": m["rel_outcomes"].get("substitution", 0),
            "rel_spatial_corruption": m["rel_outcomes"].get("spatial_corruption", 0),
            "rel_interaction_corruption": m["rel_outcomes"].get("interaction_corruption", 0),
            "rel_generalization": m["rel_outcomes"].get("generalization", 0),
        }
        for k, (ok, tot) in os_rel.items():
            row[f"os_rel_{k}_ok"] = ok
            row[f"os_rel_{k}_tot"] = tot
        rows.append(row)
    return rows


def run_attack_and_generate_captions(
    entries: List[ManifestEntry],
    backbone: Any,
    attack_suite: AttackSuite,
    attack_name: str,
    eps_255: int,
    adv_out_dir: Path,
) -> Tuple[Dict[str, str], Dict[str, str], List[Dict[str, Any]]]:
    """Generate adversarial images (if not clean), audit L_inf norms, and run backbone captioning."""
    adv_out_dir.mkdir(parents=True, exist_ok=True)
    clean_caps: Dict[str, str] = {}
    adv_caps: Dict[str, str] = {}
    audits: List[Dict[str, Any]] = []

    for e in entries:
        cln_img = Image.open(e.image_path).convert("RGB")
        clean_caps[e.sample_id] = backbone.generate_caption(cln_img)
        if attack_name.lower() == "clean" or eps_255 <= 0:
            adv_caps[e.sample_id] = clean_caps[e.sample_id]
            continue

        cln_txt = e.clean_captions[0] if e.clean_captions else ""
        tgt_txt = "a blurry empty room without objects"
        atk_res = attack_suite.generate(
            clean_image=cln_img,
            attack_name=attack_name,
            eps_255=eps_255,
            clean_text=cln_txt,
            target_text=tgt_txt,
        )
        adv_path = adv_out_dir / f"{e.sample_id}_{attack_name}_eps{eps_255}.png"
        atk_res.adv_image.save(adv_path)
        adv_caps[e.sample_id] = backbone.generate_caption(atk_res.adv_image)
        audits.append({
            "sample_id": e.sample_id,
            "attack": attack_name,
            "eps_255": eps_255,
            "linf_255": atk_res.linf_255,
            "l2_unit": atk_res.l2_unit,
            "is_nonzero": atk_res.is_nonzero_perturbation,
            "budget_respected": atk_res.budget_respected,
            "surrogate_cos_drop": atk_res.surrogate_cos_drop,
        })
    return clean_caps, adv_caps, audits
