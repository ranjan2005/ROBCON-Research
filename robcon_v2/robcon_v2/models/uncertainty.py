"""Module 1: Attack-Induced Uncertainty Estimator (supports single-view & dual-view signals)."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import torch
import torch.nn as nn

from ..graph.schema import ObjectNode, RelationTriple, SceneGraph
from ..graph.taxonomy import is_seen_category


@dataclass
class ComponentUncertainty:
    component_id: str
    component_type: str  # object | attribute | relation
    clean_evidence: float
    adv_evidence: float
    rep_shift: float        # d_i in [0, 1]
    unknown_prob: float     # p_unknown in [0, 1]
    calibrated_conf: float  # c_cal in [0, 1]
    uncertainty: float      # u_i in [0, 1]
    diagnostic_case: str    # A | B | C | D


def classify_diagnostic_case(clean_conf: float, adv_conf: float, threshold: float = 0.55) -> str:
    """Classify into Cases A-D from the specification:
    A: High clean, High adv (Stable evidence)
    B: High clean, Low adv (Attack-sensitive evidence)
    C: Low clean, Low adv (Intrinsically ambiguous)
    D: Low clean, High adv (Spurious recovery / hallucination risk)
    """
    c_hi = clean_conf >= threshold
    a_hi = adv_conf >= threshold
    if c_hi and a_hi:
        return "A"
    if c_hi and not a_hi:
        return "B"
    if not c_hi and not a_hi:
        return "C"
    return "D"


class UncertaintyEstimatorNet(nn.Module):
    """Lightweight learnable calibrator u = Psi(d, p_unknown, e_vis, c_cal) for ROBCON training."""

    def __init__(self, in_dim: int = 5, hidden_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


class AttackUncertaintyEstimator:
    """Computes attack-induced vs intrinsic uncertainty for nodes, attributes, and relations."""

    def __init__(
        self,
        conf_threshold: float = 0.55,
        calibrator: Optional[UncertaintyEstimatorNet] = None,
    ):
        self.conf_threshold = conf_threshold
        self.calibrator = calibrator

    def _combine_signals(
        self,
        rep_shift: float,
        unknown_prob: float,
        adv_evidence: float,
        clean_evidence: float,
        calibrated_conf: float,
    ) -> float:
        if self.calibrator is not None:
            with torch.no_grad():
                x = torch.tensor(
                    [[rep_shift, unknown_prob, adv_evidence, clean_evidence, calibrated_conf]],
                    dtype=torch.float32,
                )
                return float(self.calibrator(x).item())

        # Principled non-linear combination emphasizing interaction between shift & ambiguity
        base_unc = 1.0 - calibrated_conf
        attack_amp = rep_shift * (0.6 + 0.4 * max(0.0, clean_evidence - adv_evidence))
        open_amp = unknown_prob * (0.5 + 0.5 * rep_shift)
        raw = 0.40 * attack_amp + 0.35 * base_unc + 0.25 * open_amp
        return float(max(0.0, min(1.0, raw)))

    def estimate_graph_uncertainty(
        self,
        adv_graph: SceneGraph,
        clean_graph: Optional[SceneGraph] = None,
        node_visual_scores: Optional[Dict[str, float]] = None,
        clean_node_visual_scores: Optional[Dict[str, float]] = None,
        node_rep_shifts: Optional[Dict[str, float]] = None,
        edge_visual_scores: Optional[Dict[str, float]] = None,
        edge_rep_shifts: Optional[Dict[str, float]] = None,
        attack_strength: float = 0.0,
    ) -> Tuple[Dict[str, ComponentUncertainty], Dict[str, ComponentUncertainty], Dict[str, ComponentUncertainty]]:
        """Return (node_uncertainties, attr_uncertainties, edge_uncertainties)."""
        node_visual_scores = node_visual_scores or {}
        clean_node_visual_scores = clean_node_visual_scores or {}
        node_rep_shifts = node_rep_shifts or {}
        edge_visual_scores = edge_visual_scores or {}
        edge_rep_shifts = edge_rep_shifts or {}

        clean_concepts = clean_graph.concept_set() if clean_graph is not None else set()
        clean_rels = clean_graph.relation_set() if clean_graph is not None else set()
        clean_node_by_concept = (
            {n.concept: n for n in clean_graph.nodes} if clean_graph is not None else {}
        )

        node_unc: Dict[str, ComponentUncertainty] = {}
        attr_unc: Dict[str, ComponentUncertainty] = {}
        edge_unc: Dict[str, ComponentUncertainty] = {}

        # 1. Entities
        for node in adv_graph.nodes:
            adv_ev = float(node_visual_scores.get(node.node_id, node_visual_scores.get(node.concept, node.confidence)))
            if node.node_id in clean_node_visual_scores:
                cln_ev = float(clean_node_visual_scores[node.node_id])
            elif node.concept in clean_node_visual_scores:
                cln_ev = float(clean_node_visual_scores[node.concept])
            elif node.concept in clean_node_by_concept:
                cln_ev = float(clean_node_by_concept[node.concept].confidence)
            elif clean_graph is not None:
                # Hallucinated/substituted relative to clean graph -> low clean evidence!
                cln_ev = 0.25
            else:
                cln_ev = adv_ev

            if node.node_id in node_rep_shifts:
                d_i = float(node_rep_shifts[node.node_id])
            elif node.concept in node_rep_shifts:
                d_i = float(node_rep_shifts[node.concept])
            elif clean_graph is not None:
                in_clean = 1.0 if node.concept in clean_concepts else 0.0
                d_i = max(0.0, min(1.0, abs(cln_ev - adv_ev) + 0.35 * (1.0 - in_clean)))
            else:
                d_i = max(0.0, min(1.0, attack_strength * (1.0 - 0.5 * adv_ev)))

            seen = is_seen_category(node.concept)
            p_unk = 0.15 * (1.0 - adv_ev) if seen else min(1.0, 0.55 + 0.35 * (1.0 - adv_ev))
            case = classify_diagnostic_case(cln_ev, adv_ev, self.conf_threshold)

            # Spurious recovery (Case D) lowers calibrated confidence to guard against hallucination
            c_cal = adv_ev * (0.65 if case == "D" else 1.0)
            u_i = self._combine_signals(d_i, p_unk, adv_ev, cln_ev, c_cal)
            node_unc[node.node_id] = ComponentUncertainty(
                component_id=node.node_id,
                component_type="object",
                clean_evidence=cln_ev,
                adv_evidence=adv_ev,
                rep_shift=d_i,
                unknown_prob=p_unk,
                calibrated_conf=c_cal,
                uncertainty=u_i,
                diagnostic_case=case,
            )

            # 2. Attributes attached to this entity
            cln_node = clean_node_by_concept.get(node.concept)
            for attr_type, attr_val in node.all_attributes():
                aid = f"{node.node_id}::{attr_type}::{attr_val}"
                has_cln_attr = (
                    cln_node is not None and attr_val in cln_node.attributes.get(attr_type, [])
                )
                a_cln = 0.85 if has_cln_attr else (0.30 if clean_graph is not None else adv_ev)
                # Color/material are more perturbation-sensitive than pose/size
                sens = 1.15 if attr_type in ("color", "material") else 0.90
                a_adv = max(0.0, min(1.0, adv_ev * (0.95 if has_cln_attr or clean_graph is None else 0.65)))
                a_shift = max(0.0, min(1.0, d_i * sens * 0.85))
                a_case = classify_diagnostic_case(a_cln, a_adv, self.conf_threshold)
                a_cal = a_adv * (0.70 if a_case == "D" else 1.0)
                a_u = self._combine_signals(a_shift, 0.15 * p_unk, a_adv, a_cln, a_cal)
                attr_unc[aid] = ComponentUncertainty(
                    component_id=aid,
                    component_type="attribute",
                    clean_evidence=a_cln,
                    adv_evidence=a_adv,
                    rep_shift=a_shift,
                    unknown_prob=0.15 * p_unk,
                    calibrated_conf=a_cal,
                    uncertainty=a_u,
                    diagnostic_case=a_case,
                )

        # 3. Relations
        for edge in adv_graph.edges:
            tup = edge.canonical_tuple()
            e_adv = float(edge_visual_scores.get(edge.edge_id, edge.confidence))
            if clean_graph is not None:
                e_cln = 0.90 if tup in clean_rels else 0.30
            else:
                e_cln = e_adv

            if edge.edge_id in edge_rep_shifts:
                e_shift = float(edge_rep_shifts[edge.edge_id])
            elif clean_graph is not None:
                e_shift = max(0.0, min(1.0, abs(e_cln - e_adv) + (0.0 if tup in clean_rels else 0.40)))
            else:
                e_shift = max(0.0, min(1.0, attack_strength * (1.1 - 0.4 * e_adv)))

            u_sub = node_unc[edge.subject_id].unknown_prob if edge.subject_id in node_unc else 0.5
            u_obj = node_unc[edge.object_id].unknown_prob if edge.object_id in node_unc else 0.5
            e_unk = max(u_sub, u_obj)
            e_case = classify_diagnostic_case(e_cln, e_adv, self.conf_threshold)
            e_cal = e_adv * (0.60 if e_case == "D" else 1.0)
            e_u = self._combine_signals(e_shift, e_unk, e_adv, e_cln, e_cal)
            edge_unc[edge.edge_id] = ComponentUncertainty(
                component_id=edge.edge_id,
                component_type="relation",
                clean_evidence=e_cln,
                adv_evidence=e_adv,
                rep_shift=e_shift,
                unknown_prob=e_unk,
                calibrated_conf=e_cal,
                uncertainty=e_u,
                diagnostic_case=e_case,
            )

        return node_unc, attr_unc, edge_unc
