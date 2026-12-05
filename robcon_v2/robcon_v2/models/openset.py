"""Module 2: Open-Set Semantic State Inference (Preserve / Generalize / Reject)."""

from dataclasses import dataclass
from typing import Dict, Optional

from ..graph.schema import ObjectNode
from ..graph.taxonomy import canonicalize_concept, get_superclass, is_seen_category
from .uncertainty import ComponentUncertainty


ENTITY_STATES = ("Preserve", "Generalize", "Reject")
ATTR_STATES = ("Preserve", "Generalize", "Reject")
RELATION_STATES = ("Preserve", "Reconstruct", "Generalize", "Reject")


@dataclass
class OpenSetEvidence:
    node_id: str
    specific_label: str
    superclass_label: str
    is_seen: bool
    specific_score: float
    superclass_score: float
    reject_score: float


class OpenSetStateEstimator:
    """Computes unary semantic state potentials phi(z_i) for Preserve / Generalize / Reject."""

    def __init__(
        self,
        preserve_threshold: float = 0.48,
        superclass_threshold: float = 0.42,
        generalize_prior: float = 0.15,
        reject_prior: float = -0.10,
    ):
        self.preserve_threshold = preserve_threshold
        self.superclass_threshold = superclass_threshold
        self.generalize_prior = generalize_prior
        self.reject_prior = reject_prior

    def compute_entity_evidence(
        self,
        node: ObjectNode,
        unc: ComponentUncertainty,
        superclass_visual_score: Optional[float] = None,
    ) -> OpenSetEvidence:
        canon = canonicalize_concept(node.concept)
        sup = get_superclass(canon, level=0)
        seen = is_seen_category(canon)

        # Specific identity score drops with attack uncertainty and Case D spurious recovery
        penalty = 0.55 * unc.uncertainty + (0.25 if unc.diagnostic_case == "D" else 0.0)
        spec_score = max(0.0, min(1.0, unc.calibrated_conf - 0.35 * unc.rep_shift))

        # Superclass support obeys taxonomy entailment: if visual evidence supports a specific
        # concept, its parent superclass cannot be markedly less plausible than the concept itself.
        sup_margin = 0.18 * (1.0 - unc.rep_shift * 0.4) if unc.adv_evidence >= 0.28 else 0.0
        fallback_sup = max(spec_score, min(1.0, unc.adv_evidence + sup_margin))
        if superclass_visual_score is not None:
            sup_score = max(float(superclass_visual_score), fallback_sup if unc.adv_evidence >= 0.32 else 0.0)
        else:
            sup_score = fallback_sup

        # Familiar-category collapse guard: unseen concepts under high attack uncertainty should
        # prefer grounded superclass over overconfident specific label
        if not seen and unc.uncertainty > 0.40:
            spec_score *= 0.80

        # Unary log-potential style scores for Preserve, Generalize, Reject
        # Reserve Generalize for open-set (not seen) or intrinsically ambiguous (Case C) components;
        # protect attack-sensitive seen components (Case B) against needless coarsening or rejection.
        seen_guard = 0.0 if (not seen or unc.diagnostic_case == "C") else -1.10
        case_b_protect = 0.35 if (seen and unc.diagnostic_case == "B") else 0.0
        spec_excess = max(0.0, spec_score - self.preserve_threshold)
        p_preserve = (spec_score - self.preserve_threshold) * 3.0 - 0.5 * penalty + case_b_protect
        p_generalize = (
            (sup_score - self.superclass_threshold) * 2.0
            + self.generalize_prior
            + seen_guard
            - 3.5 * spec_excess
            - 0.30 * unc.uncertainty
        )
        p_reject = (
            (0.40 - max(spec_score, sup_score)) * 3.0
            + self.reject_prior
            + 0.45 * max(0.0, unc.uncertainty - 0.50)
            + (0.45 if unc.diagnostic_case == "D" else 0.0)
        )

        return OpenSetEvidence(
            node_id=node.node_id,
            specific_label=canon,
            superclass_label=sup,
            is_seen=seen,
            specific_score=p_preserve,
            superclass_score=p_generalize,
            reject_score=p_reject,
        )

    def unary_potentials(self, ev: OpenSetEvidence) -> Dict[str, float]:
        return {
            "Preserve": ev.specific_score,
            "Generalize": ev.superclass_score,
            "Reject": ev.reject_score,
        }

    def attribute_unary_potentials(
        self,
        attr_type: str,
        unc: ComponentUncertainty,
        parent_entity_potentials: Dict[str, float],
    ) -> Dict[str, float]:
        """Attribute potentials: attributes can survive entity uncertainty if visually grounded."""
        vis = unc.calibrated_conf
        u = unc.uncertainty
        # Independent visual grounding permits retaining e.g. "red" even if "bicycle" -> "vehicle"
        p_pres = (vis - 0.48) * 2.0 - 0.45 * u
        p_gen = (vis - 0.32) * 1.2 + (0.10 if attr_type in ("color", "size") else 0.05) - 0.20 * u
        p_rej = (0.42 - vis) * 2.1 + (0.30 if unc.diagnostic_case == "D" else -0.05)
        return {"Preserve": p_pres, "Generalize": p_gen, "Reject": p_rej}
