"""Complete evaluation metrics suite (Section 8 & 12 of ROBCON v2 specification)."""

from collections import Counter
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from ..graph.schema import GraphEquilibriumResult, SceneGraph
from ..graph.taxonomy import (
    ATTRIBUTE_VOCAB,
    RELATION_OPPOSITES,
    canonicalize_concept,
    canonicalize_relation,
    get_relation_family,
    get_superclass,
    is_seen_category,
    is_superclass_of,
)


def _prf(tp: int, pred_total: int, ref_total: int) -> Tuple[float, float, float]:
    prec = tp / pred_total if pred_total > 0 else (1.0 if ref_total == 0 else 0.0)
    rec = tp / ref_total if ref_total > 0 else (1.0 if pred_total == 0 else 0.0)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def _tokenize_text(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def compute_bleu4(candidate: str, references: Sequence[str]) -> float:
    cand = _tokenize_text(candidate)
    if not cand or not references:
        return 0.0
    refs = [_tokenize_text(r) for r in references if r.strip()]
    if not refs:
        return 0.0
    scores = []
    for n in range(1, 5):
        cand_ngrams = Counter(tuple(cand[i : i + n]) for i in range(max(0, len(cand) - n + 1)))
        if not cand_ngrams:
            scores.append(1e-9)
            continue
        max_ref = Counter()
        for r in refs:
            r_ng = Counter(tuple(r[i : i + n]) for i in range(max(0, len(r) - n + 1)))
            for k, v in r_ng.items():
                if v > max_ref[k]:
                    max_ref[k] = v
        clipped = sum(min(v, max_ref[k]) for k, v in cand_ngrams.items())
        scores.append((clipped + 0.1) / (sum(cand_ngrams.values()) + 0.1))
    bp = min(1.0, math.exp(1.0 - min(len(r) for r in refs) / max(1, len(cand))))
    geo = math.exp(sum(math.log(s) for s in scores) / 4.0)
    return float(bp * geo)


def compute_rouge_l(candidate: str, references: Sequence[str]) -> float:
    """LCS-based text similarity proxy (for METEOR-like / global lexical similarity)."""
    c = _tokenize_text(candidate)
    if not c or not references:
        return 0.0
    best = 0.0
    for ref in references:
        r = _tokenize_text(ref)
        if not r:
            continue
        dp = [[0] * (len(r) + 1) for _ in range(len(c) + 1)]
        for i in range(1, len(c) + 1):
            for j in range(1, len(r) + 1):
                dp[i][j] = dp[i - 1][j - 1] + 1 if c[i - 1] == r[j - 1] else max(dp[i - 1][j], dp[i][j - 1])
        lcs = dp[-1][-1]
        p = lcs / len(c)
        rec = lcs / len(r)
        f1 = (2 * p * rec / (p + rec)) if (p + rec) > 0 else 0.0
        best = max(best, f1)
    return float(best)


def compute_cider_like(candidate: str, references: Sequence[str]) -> float:
    """TF-weighted n-gram cosine similarity scaled to [0, 100] like CIDEr-D."""
    c = _tokenize_text(candidate)
    refs = [_tokenize_text(r) for r in references if r.strip()]
    if not c or not refs:
        return 0.0
    scores = []
    for n in range(1, 5):
        c_ng = Counter(tuple(c[i : i + n]) for i in range(max(0, len(c) - n + 1)))
        c_norm = math.sqrt(sum(v * v for v in c_ng.values())) or 1.0
        ref_sims = []
        for r in refs:
            r_ng = Counter(tuple(r[i : i + n]) for i in range(max(0, len(r) - n + 1)))
            r_norm = math.sqrt(sum(v * v for v in r_ng.values())) or 1.0
            dot = sum(c_ng[k] * r_ng[k] for k in c_ng if k in r_ng)
            sigma_len = max(12.0, 1.5 * max(len(c), len(r)))
            len_pen = math.exp(-((len(c) - len(r)) ** 2) / (2.0 * sigma_len * sigma_len))
            ref_sims.append((dot / (c_norm * r_norm)) * len_pen)
        scores.append(sum(ref_sims) / len(ref_sims))
    return float(100.0 * sum(scores) / 4.0)


def compute_spice_proposition_f1(pred_graph: SceneGraph, ref_graph: SceneGraph) -> float:
    """Semantic proposition F1 over objects, object-attribute pairs, and relation triples."""
    def _props(g: SceneGraph) -> Set[Tuple]:
        ps: Set[Tuple] = set()
        for n in g.nodes:
            ps.add(("obj", canonicalize_concept(n.concept)))
            for atype, aval in n.all_attributes():
                ps.add(("attr", canonicalize_concept(n.concept), atype, aval))
        for e in g.edges:
            ps.add(("rel",) + e.canonical_tuple())
        return ps

    p_set = _props(pred_graph)
    r_set = _props(ref_graph)
    _, _, f1 = _prf(len(p_set & r_set), len(p_set), len(r_set))
    return f1


def classify_relation_outcome(
    ref_edge: Tuple[str, str, str],
    pred_edges: Set[Tuple[str, str, str]],
    pred_concepts: Set[str],
) -> str:
    """Classify clean/reference relation into RG5 Relation-Collapse Taxonomy."""
    s, p, o = ref_edge
    if (s, p, o) in pred_edges:
        return "preservation"
    # Check reversal (o, p, s) or (s, opp(p), o)
    opp = RELATION_OPPOSITES.get(p)
    if (o, p, s) in pred_edges or (opp and (s, opp, o) in pred_edges):
        return "reversal"
    # Check generalized relation over matching or superclass endpoints
    for ps, pp, po in pred_edges:
        s_ok = (ps == s) or is_superclass_of(ps, s)
        o_ok = (po == o) or is_superclass_of(po, o)
        if s_ok and o_ok:
            if pp in ("interacting with", "in contact with", "near", "oriented toward", "related to") and pp != p:
                return "generalization"
            if get_relation_family(p) == "spatial" and get_relation_family(pp) == "spatial":
                return "spatial_corruption"
            if get_relation_family(p) == "interaction" and pp != p:
                return "interaction_corruption"
            return "substitution"
    if s in pred_concepts and o in pred_concepts:
        return "deletion"
    return "deletion"


def evaluate_graph_pair(
    ref_graph: SceneGraph,
    pred_graph: SceneGraph,
    eq_result: Optional[GraphEquilibriumResult] = None,
    clean_text: Optional[str] = None,
    adv_text: Optional[str] = None,
    sim_threshold: float = 0.65,
    graph_threshold: float = 0.50,
) -> Dict[str, Any]:
    """Compute full object, attribute, relation, graph, dependency, and Group A-D metrics."""
    ref_objs = ref_graph.concept_set()
    pred_objs = pred_graph.concept_set()
    tp_obj = len(ref_objs & pred_objs)
    obj_p, obj_r, obj_f1 = _prf(tp_obj, len(pred_objs), len(ref_objs))
    oc = tp_obj / len(ref_objs) if ref_objs else 1.0
    chair = len(pred_objs - ref_objs) / len(pred_objs) if pred_objs else 0.0
    os_hall = sum(
        1 for po in pred_objs
        if po not in ref_objs and not any(is_superclass_of(po, ro) for ro in ref_objs)
    )
    os_chair = os_hall / len(pred_objs) if pred_objs else 0.0

    # Broad / superclass match accounting (open-set safe)
    broad_matched = 0
    for ro in ref_objs:
        if ro in pred_objs or any(is_superclass_of(po, ro) for po in pred_objs):
            broad_matched += 1
    broad_obj_recall = broad_matched / len(ref_objs) if ref_objs else 1.0

    # Attributes (all categories + per-category)
    ref_attr_map: Dict[str, Dict[str, Set[str]]] = {}
    for n in ref_graph.nodes:
        c = canonicalize_concept(n.concept)
        ref_attr_map.setdefault(c, {})
        for k, vals in n.attributes.items():
            ref_attr_map[c].setdefault(k, set()).update(vals)

    pred_attr_map: Dict[str, Dict[str, Set[str]]] = {}
    for n in pred_graph.nodes:
        c = canonicalize_concept(n.concept)
        pred_attr_map.setdefault(c, {})
        for k, vals in n.attributes.items():
            pred_attr_map[c].setdefault(k, set()).update(vals)

    ref_attr_set = {(c, k, v) for c, kd in ref_attr_map.items() for k, vs in kd.items() for v in vs}
    pred_attr_set = {(c, k, v) for c, kd in pred_attr_map.items() for k, vs in kd.items() for v in vs}
    tp_attr = len(ref_attr_set & pred_attr_set)
    attr_p, attr_r, attr_f1 = _prf(tp_attr, len(pred_attr_set), len(ref_attr_set))

    # Pilot-compatible AC over matched objects
    matched_objs = ref_objs & pred_objs
    if matched_objs:
        ac_vals = []
        for c in matched_objs:
            rc_vals = {v for vs in ref_attr_map.get(c, {}).values() for v in vs}
            pc_vals = {v for vs in pred_attr_map.get(c, {}).values() for v in vs}
            if not rc_vals and not pc_vals:
                ac_vals.append(1.0)
            else:
                ac_vals.append(len(rc_vals & pc_vals) / len(rc_vals | pc_vals))
        ac = sum(ac_vals) / len(ac_vals)
    else:
        ac = 0.0

    attr_contradiction = 0.0
    if matched_objs:
        contradictions = 0
        checks = 0
        for c in matched_objs:
            for k in ATTRIBUTE_VOCAB:
                rv = ref_attr_map.get(c, {}).get(k, set())
                pv = pred_attr_map.get(c, {}).get(k, set())
                if rv and pv:
                    checks += 1
                    if not (rv & pv):
                        contradictions += 1
        attr_contradiction = contradictions / checks if checks > 0 else 0.0

    # Relations
    ref_rels = ref_graph.relation_set()
    pred_rels = pred_graph.relation_set()
    tp_rel = len(ref_rels & pred_rels)
    rel_p, rel_r, rel_f1 = _prf(tp_rel, len(pred_rels), len(ref_rels))
    rc = tp_rel / len(ref_rels) if ref_rels else 0.0
    rel_hallucination = len(pred_rels - ref_rels) / len(pred_rels) if pred_rels else 0.0

    # RG5 relation taxonomy counts + conditional endpoint reliability
    rel_outcomes = Counter()
    cond_counts = {
        "CC": [0, 0],  # [correct, total]
        "CI": [0, 0],
        "IC": [0, 0],
        "II": [0, 0],
    }
    rel_fail_when_entities_ok = [0, 0]

    for s, p, o in ref_rels:
        outcome = classify_relation_outcome((s, p, o), pred_rels, pred_objs)
        rel_outcomes[outcome] += 1
        s_ok = s in pred_objs
        o_ok = o in pred_objs
        key = ("C" if s_ok else "I") + ("C" if o_ok else "I")
        cond_counts[key][1] += 1
        if outcome in ("preservation", "generalization"):
            cond_counts[key][0] += 1
        if s_ok and o_ok:
            rel_fail_when_entities_ok[1] += 1
            if outcome not in ("preservation", "generalization"):
                rel_fail_when_entities_ok[0] += 1

    # Dependency violation rate: edges in pred_graph whose endpoints are missing from pred_objs
    dep_violations = sum(
        1 for e in pred_graph.edges
        if canonicalize_concept(e.subject_concept) not in pred_objs
        or canonicalize_concept(e.object_concept) not in pred_objs
    )
    if eq_result is not None:
        # Also check if any non-rejected edge had a rejected endpoint
        for e in pred_graph.edges:
            sd = eq_result.node_decisions.get(e.subject_id)
            od = eq_result.node_decisions.get(e.object_id)
            if (sd and sd.state == "Reject") or (od and od.state == "Reject"):
                dep_violations += 1
    dep_violation_rate = dep_violations / len(pred_graph.edges) if pred_graph.edges else 0.0

    # Graph Edit Distance (normalized symmetric difference over nodes + attrs + edges)
    ged_raw = len(ref_objs ^ pred_objs) + len(ref_attr_set ^ pred_attr_set) + len(ref_rels ^ pred_rels)
    ged_norm = ged_raw / max(1, len(ref_objs) + len(ref_attr_set) + len(ref_rels) + len(pred_objs) + len(pred_attr_set) + len(pred_rels))

    acc = (oc + ac + rc) / 3.0
    graph_f1 = (obj_f1 + attr_f1 + rel_f1) / 3.0

    # Group A/B/C/D (M5: Global stability vs Structural stability)
    txt_sim = compute_rouge_l(adv_text or pred_graph.overall_description, [clean_text or ref_graph.overall_description])
    high_text = txt_sim >= sim_threshold
    high_graph = acc >= graph_threshold
    if high_text and high_graph:
        stability_group = "A"  # Genuine stability
    elif high_text and not high_graph:
        stability_group = "B"  # Hidden semantic failure!
    elif not high_text and high_graph:
        stability_group = "C"  # Linguistic variation, semantic preservation
    else:
        stability_group = "D"  # Complete failure

    # Open-set seen vs novel breakdown
    seen_ref = {c for c in ref_objs if is_seen_category(c)}
    novel_ref = {c for c in ref_objs if not is_seen_category(c)}
    novel_exact = len(novel_ref & pred_objs)
    novel_super = sum(
        1 for nc in novel_ref if nc not in pred_objs and any(is_superclass_of(po, nc) for po in pred_objs)
    )
    novel_sub_familiar = sum(
        1 for nc in novel_ref
        if nc not in pred_objs and not any(is_superclass_of(po, nc) for po in pred_objs)
        and any(is_seen_category(po) and po not in ref_objs for po in pred_objs)
    )

    return {
        "OC": oc,
        "AC": ac,
        "RC": rc,
        "ACC": acc,
        "RD": 1.0 - acc,
        "obj_P": obj_p, "obj_R": obj_r, "obj_F1": obj_f1,
        "broad_obj_recall": broad_obj_recall,
        "CHAIR": chair,
        "os_CHAIR": os_chair,
        "attr_P": attr_p, "attr_R": attr_r, "attr_F1": attr_f1,
        "attr_contradiction": attr_contradiction,
        "rel_P": rel_p, "rel_R": rel_r, "rel_F1": rel_f1,
        "rel_hallucination": rel_hallucination,
        "graph_F1": graph_f1,
        "GED_raw": ged_raw,
        "GED_norm": ged_norm,
        "SPICE_prop_F1": compute_spice_proposition_f1(pred_graph, ref_graph),
        "dep_violation_rate": dep_violation_rate,
        "text_similarity": txt_sim,
        "stability_group": stability_group,
        "rel_outcomes": dict(rel_outcomes),
        "cond_CC_total": cond_counts["CC"][1],
        "cond_CC_ok": cond_counts["CC"][0],
        "cond_CI_total": cond_counts["CI"][1],
        "cond_CI_ok": cond_counts["CI"][0],
        "cond_IC_total": cond_counts["IC"][1],
        "cond_IC_ok": cond_counts["IC"][0],
        "cond_II_total": cond_counts["II"][1],
        "cond_II_ok": cond_counts["II"][0],
        "rel_fail_given_entities_ok_num": rel_fail_when_entities_ok[0],
        "rel_fail_given_entities_ok_den": rel_fail_when_entities_ok[1],
        "seen_count": len(seen_ref),
        "seen_recalled": len(seen_ref & pred_objs),
        "novel_count": len(novel_ref),
        "novel_exact_recalled": novel_exact,
        "novel_superclass_recalled": novel_super,
        "novel_familiar_sub": novel_sub_familiar,
        "format_valid": float(pred_graph.format_valid),
        "scene_complexity": ref_graph.complexity_level(),
    }


def utility_adjusted_robustness(r_graph: float, u_clean_cider: float, max_cider: float = 120.0) -> float:
    """R_utility = R_graph * U_clean (Section 8.G.1)."""
    u_norm = max(0.0, min(1.0, u_clean_cider / max_cider))
    return float(r_graph * u_norm)
