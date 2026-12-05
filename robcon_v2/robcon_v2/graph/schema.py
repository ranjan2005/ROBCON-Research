"""Core data structures for structured scene graphs and coupled PGR decisions."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .taxonomy import canonicalize_concept, canonicalize_relation, get_relation_family


@dataclass
class ObjectNode:
    node_id: str
    raw_name: str
    concept: str
    category_living: str = "unknown"  # living | inanimate | unknown
    location_layer: str = "unknown"   # foreground | background | unknown
    description: str = ""
    attributes: Dict[str, List[str]] = field(default_factory=dict)
    bbox: Optional[Tuple[float, float, float, float]] = None  # normalized [x1, y1, x2, y2] in [0, 1]
    confidence: float = 1.0

    def all_attributes(self) -> List[Tuple[str, str]]:
        pairs = []
        for attr_type, vals in self.attributes.items():
            for v in vals:
                pairs.append((attr_type, v))
        return pairs


@dataclass
class RelationTriple:
    edge_id: str
    subject_id: str
    subject_concept: str
    predicate: str
    object_id: str
    object_concept: str
    family: str = "other"
    confidence: float = 1.0

    def canonical_tuple(self) -> Tuple[str, str, str]:
        return (
            canonicalize_concept(self.subject_concept),
            canonicalize_relation(self.predicate),
            canonicalize_concept(self.object_concept),
        )


@dataclass
class SceneGraph:
    nodes: List[ObjectNode] = field(default_factory=list)
    edges: List[RelationTriple] = field(default_factory=list)
    overall_description: str = ""
    raw_caption: str = ""
    format_valid: bool = True
    parser_warnings: List[str] = field(default_factory=list)

    def node_map(self) -> Dict[str, ObjectNode]:
        return {n.node_id: n for n in self.nodes}

    def concepts(self) -> List[str]:
        return [n.concept for n in self.nodes]

    def concept_set(self) -> set:
        return {canonicalize_concept(n.concept) for n in self.nodes}

    def relation_tuples(self) -> List[Tuple[str, str, str]]:
        return [e.canonical_tuple() for e in self.edges]

    def relation_set(self) -> set:
        return set(self.relation_tuples())

    def complexity_level(self) -> str:
        n_nodes, n_edges = len(self.nodes), len(self.edges)
        if n_nodes <= 2 and n_edges <= 1:
            return "Low"
        if n_nodes <= 4 and n_edges <= 3:
            return "Medium"
        if n_edges >= 4 and len({e.family for e in self.edges}) >= 2:
            return "Compositional"
        return "High"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "overall_description": self.overall_description,
            "format_valid": self.format_valid,
            "parser_warnings": list(self.parser_warnings),
            "nodes": [
                {
                    "node_id": n.node_id,
                    "raw_name": n.raw_name,
                    "concept": n.concept,
                    "category_living": n.category_living,
                    "location_layer": n.location_layer,
                    "description": n.description,
                    "attributes": {k: list(v) for k, v in n.attributes.items()},
                    "bbox": list(n.bbox) if n.bbox is not None else None,
                    "confidence": n.confidence,
                }
                for n in self.nodes
            ],
            "edges": [
                {
                    "edge_id": e.edge_id,
                    "subject_id": e.subject_id,
                    "subject_concept": e.subject_concept,
                    "predicate": e.predicate,
                    "object_id": e.object_id,
                    "object_concept": e.object_concept,
                    "family": e.family,
                    "confidence": e.confidence,
                }
                for e in self.edges
            ],
        }


@dataclass
class ComponentDecision:
    component_id: str
    component_type: str  # object | attribute | relation
    state: str           # Preserve | Generalize | Reconstruct | Reject
    original_label: str
    resolved_label: str
    score: float
    uncertainty: float
    diagnostic_case: str = "A"  # A (stable) | B (attack-sensitive) | C (ambiguous) | D (spurious)


@dataclass
class GraphEquilibriumResult:
    reconstructed_graph: SceneGraph
    node_decisions: Dict[str, ComponentDecision]
    attribute_decisions: Dict[str, ComponentDecision]
    edge_decisions: Dict[str, ComponentDecision]
    total_energy: float
    coupling_gain: float
    solver_mode: str
    converged: bool
    iterations: int
