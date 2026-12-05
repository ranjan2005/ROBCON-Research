"""Module 3: Joint Dependency-Aware Semantic Graph Equilibrium (THE CORE AB MECHANISM).

Implements:
- Exact / Damped Max-Product Belief Propagation over the coupled Entity-Relation factor graph
- Differentiable Mean-Field Equilibrium layer (for end-to-end LoRA training on <=8GB GPUs)
- All 5 comparative solver modes required by the specification:
    1. independent
    2. sequential (entities -> relations)
    3. reverse_sequential (relations -> entities)
    4. iterative (alternating entity/relation refinement)
    5. joint_robcon (simultaneous coupled AB equilibrium)
"""

from typing import Dict, List, Optional, Tuple
import copy
import itertools
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..graph.schema import (
    ComponentDecision,
    GraphEquilibriumResult,
    ObjectNode,
    RelationTriple,
    SceneGraph,
)
from ..graph.taxonomy import (
    generalize_relation,
    get_superclass,
    relation_compatible_with_superclass,
)
from .openset import ATTR_STATES, ENTITY_STATES, RELATION_STATES, OpenSetStateEstimator
from .uncertainty import ComponentUncertainty


class DifferentiableGraphEquilibrium(nn.Module):
    """Differentiable mean-field equilibrium layer for coupled LoRA training.

    Takes unary node logits (N, 3) and unary edge logits (E, 4) plus edge adjacency and
    learns/applies the coupled pairwise interaction tensor Psi[z_i, z_j, r_ij] so gradients
    flow bidirectionally between entity states and relation states.
    """

    def __init__(self, num_steps: int = 5, temperature: float = 0.7, damping: float = 0.5):
        super().__init__()
        self.num_steps = num_steps
        self.temperature = temperature
        self.damping = damping
        # Learnable residual over structural dependency tensor (3, 3, 4)
        init_psi = self._build_structural_prior()
        self.register_buffer("psi_prior", init_psi)
        self.psi_residual = nn.Parameter(torch.zeros_like(init_psi))
        self.coupling_weight = nn.Parameter(torch.tensor(1.0))

    @staticmethod
    def _build_structural_prior() -> torch.Tensor:
        # Indices: Entity: 0=Preserve, 1=Generalize, 2=Reject
        # Relation: 0=Preserve, 1=Reconstruct, 2=Generalize, 3=Reject
        psi = torch.zeros(3, 3, 4, dtype=torch.float32)
        for zi in range(3):
            for zj in range(3):
                for rij in range(4):
                    if (zi == 2 or zj == 2) and rij != 3:
                        # Dependency violation: rejecting an endpoint forbids keeping/reconstructing relation
                        psi[zi, zj, rij] = -6.0
                    elif (zi == 2 or zj == 2) and rij == 3:
                        psi[zi, zj, rij] = 1.2
                    elif zi == 0 and zj == 0:
                        psi[zi, zj, 0] = 1.4
                        psi[zi, zj, 1] = 0.5
                        psi[zi, zj, 2] = 0.2
                        psi[zi, zj, 3] = -0.8
                    elif (zi == 1 or zj == 1):
                        # Generalized endpoint favors Reconstruct / Generalize over naive exact Preserve
                        psi[zi, zj, 0] = -0.3
                        psi[zi, zj, 1] = 1.1
                        psi[zi, zj, 2] = 0.9
                        psi[zi, zj, 3] = -0.2
        return psi

    def forward(
        self,
        node_logits: torch.Tensor,  # (N, 3)
        edge_logits: torch.Tensor,  # (E, 4)
        edge_index: torch.Tensor,   # (2, E) with [subj_idx, obj_idx]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if edge_logits.numel() == 0 or node_logits.shape[0] == 0:
            return F.softmax(node_logits / self.temperature, dim=-1), F.softmax(edge_logits / self.temperature, dim=-1)

        psi = self.psi_prior + 0.25 * torch.tanh(self.psi_residual)
        w = F.softplus(self.coupling_weight)

        q_v = F.softmax(node_logits / self.temperature, dim=-1)
        q_e = F.softmax(edge_logits / self.temperature, dim=-1)

        src = edge_index[0]
        dst = edge_index[1]

        for _ in range(self.num_steps):
            # Update edge marginals given current node marginals (Entity -> Relation)
            # msg_e[e, r] = sum_{zi, zj} q_v[src, zi] * q_v[dst, zj] * psi[zi, zj, r]
            qv_s = q_v[src]  # (E, 3)
            qv_o = q_v[dst]  # (E, 3)
            msg_e = torch.einsum("ei,ej,ijr->er", qv_s, qv_o, psi)
            q_e_new = F.softmax((edge_logits + w * msg_e) / self.temperature, dim=-1)

            # Update node marginals given current edge marginals (Relation -> Entity FEEDBACK)
            msg_v = torch.zeros_like(node_logits)
            msg_s = torch.einsum("ej,er,ijr->ei", qv_o, q_e_new, psi)
            msg_o = torch.einsum("ei,er,ijr->ej", qv_s, q_e_new, psi)
            msg_v.index_add_(0, src, msg_s)
            msg_v.index_add_(0, dst, msg_o)
            q_v_new = F.softmax((node_logits + w * msg_v) / self.temperature, dim=-1)

            q_v = self.damping * q_v + (1.0 - self.damping) * q_v_new
            q_e = self.damping * q_e + (1.0 - self.damping) * q_e_new

        return q_v, q_e


class CoupledGraphEquilibriumSolver:
    """Discrete & coupled AB semantic graph equilibrium solver."""

    def __init__(
        self,
        openset_estimator: Optional[OpenSetStateEstimator] = None,
        coupling_lambda: float = 1.5,
        feedback_gamma: float = 1.1,
        contradiction_penalty: float = 6.0,
        bp_iterations: int = 6,
        bp_damping: float = 0.5,
    ):
        self.openset = openset_estimator or OpenSetStateEstimator()
        self.coupling_lambda = coupling_lambda
        self.feedback_gamma = feedback_gamma
        self.contradiction_penalty = contradiction_penalty
        self.bp_iterations = bp_iterations
        self.bp_damping = bp_damping

    def _relation_unary_potentials(
        self,
        edge: RelationTriple,
        e_unc: ComponentUncertainty,
        u_sub: ComponentUncertainty,
        u_obj: ComponentUncertainty,
    ) -> Dict[str, float]:
        """Compute omega_ij(r_ij, U_i, U_j, U_ij)."""
        ev = e_unc.calibrated_conf
        u_e = e_unc.uncertainty
        joint_u = 0.5 * u_e + 0.25 * (u_sub.uncertainty + u_obj.uncertainty)

        p_preserve = (ev - 0.48) * 2.2 - 0.85 * joint_u - (0.35 if e_unc.diagnostic_case == "D" else 0.0)
        p_reconstruct = (ev - 0.36) * 1.7 + 0.18 - 0.45 * joint_u
        p_generalize = (ev - 0.28) * 1.3 + 0.22 - 0.30 * u_e
        p_reject = (0.32 - ev) * 2.2 + 0.35 * joint_u + (0.45 if e_unc.diagnostic_case == "D" else -0.15)

        return {
            "Preserve": p_preserve,
            "Reconstruct": p_reconstruct,
            "Generalize": p_generalize,
            "Reject": p_reject,
        }

    def _coupling_potential(
        self,
        edge: RelationTriple,
        z_i: str,
        z_j: str,
        r_ij: str,
        e_unc: ComponentUncertainty,
        u_sub: ComponentUncertainty,
        u_obj: ComponentUncertainty,
    ) -> float:
        """Non-decomposable interaction psi_ij(z_i, z_j, r_ij) + Gamma(Z, R).

        Crucially models BOTH directions:
        1) Entity -> Relation: Rejecting an endpoint forbids non-Reject relations.
        2) Relation -> Entity feedback: Strong relation interaction evidence boosts
           keeping/generalizing uncertain endpoints rather than rejecting them.
        """
        # Hard structural contradiction guard Gamma(Z, R)
        if z_i == "Reject" or z_j == "Reject":
            if r_ij != "Reject":
                return -self.contradiction_penalty
            # Rejecting a relation when an endpoint is rejected is consistent
            return 0.65

        # Both endpoints retained (Preserve or Generalize)
        compat = relation_compatible_with_superclass(edge.predicate, z_i, z_j)
        rel_support = e_unc.calibrated_conf  # visual/interaction support for this relation
        # Gate relation feedback by baseline endpoint visual plausibility so hallucinated objects
        # are NOT rescued by noisy/spurious relation predictions
        min_ep_ev = min(u_sub.adv_evidence, u_obj.adv_evidence)
        rel_feedback = max(0.0, rel_support - 0.45) * (1.0 if min_ep_ev >= 0.25 else 0.0)

        if z_i == "Preserve" and z_j == "Preserve":
            if r_ij == "Preserve":
                # Strong relation reinforces preserving uncertain endpoints (AB feedback!)
                return self.coupling_lambda * (0.45 + self.feedback_gamma * rel_feedback)
            if r_ij == "Reconstruct":
                return self.coupling_lambda * 0.20
            if r_ij == "Generalize":
                return self.coupling_lambda * (0.15 + 0.25 * (1.0 - rel_support))
            return -self.coupling_lambda * (0.50 * rel_support)

        # At least one endpoint is Generalized -> exact Preserve is discouraged unless compatible;
        # Reconstruct / Generalize is favored when relation & endpoints have real visual support
        if r_ij == "Preserve":
            return -self.coupling_lambda * (0.75 * (1.0 - compat) + 0.40)
        if r_ij == "Reconstruct":
            return self.coupling_lambda * compat * (0.20 + self.feedback_gamma * rel_feedback)
        if r_ij == "Generalize":
            return self.coupling_lambda * (0.15 + 0.60 * rel_feedback)
        # r_ij == Reject when endpoints exist
        return -self.coupling_lambda * 0.30 * rel_support

    def _total_energy(
        self,
        graph: SceneGraph,
        z_assign: Dict[str, str],
        r_assign: Dict[str, str],
        node_unary: Dict[str, Dict[str, float]],
        edge_unary: Dict[str, Dict[str, float]],
        edge_unc: Dict[str, ComponentUncertainty],
        node_unc: Dict[str, ComponentUncertainty],
    ) -> float:
        total = 0.0
        for nid, state in z_assign.items():
            total += node_unary[nid][state]
        for edge in graph.edges:
            r_state = r_assign[edge.edge_id]
            total += edge_unary[edge.edge_id][r_state]
            total += self._coupling_potential(
                edge,
                z_assign[edge.subject_id],
                z_assign[edge.object_id],
                r_state,
                edge_unc[edge.edge_id],
                node_unc[edge.subject_id],
                node_unc[edge.object_id],
            )
        return total

    def solve(
        self,
        adv_graph: SceneGraph,
        node_unc: Dict[str, ComponentUncertainty],
        attr_unc: Dict[str, ComponentUncertainty],
        edge_unc: Dict[str, ComponentUncertainty],
        solver_mode: str = "joint_robcon",
        superclass_scores: Optional[Dict[str, float]] = None,
    ) -> GraphEquilibriumResult:
        """Run semantic reconstruction under the requested solver mode."""
        superclass_scores = superclass_scores or {}
        node_unary: Dict[str, Dict[str, float]] = {}
        node_ev = {}
        for n in adv_graph.nodes:
            ev = self.openset.compute_entity_evidence(
                n, node_unc[n.node_id], superclass_visual_score=superclass_scores.get(n.node_id)
            )
            node_ev[n.node_id] = ev
            node_unary[n.node_id] = self.openset.unary_potentials(ev)

        edge_unary: Dict[str, Dict[str, float]] = {}
        for e in adv_graph.edges:
            edge_unary[e.edge_id] = self._relation_unary_potentials(
                e, edge_unc[e.edge_id], node_unc[e.subject_id], node_unc[e.object_id]
            )

        # Solve discrete (Z*, R*) according to mode
        z_assign: Dict[str, str] = {}
        r_assign: Dict[str, str] = {}
        iters = 1
        converged = True

        if solver_mode == "independent":
            for nid, pots in node_unary.items():
                z_assign[nid] = max(pots, key=pots.get)
            for eid, pots in edge_unary.items():
                r_assign[eid] = max(pots, key=pots.get)

        elif solver_mode == "sequential":
            # A -> B: entities fixed independently first, then relations conditioned on fixed entities
            for nid, pots in node_unary.items():
                z_assign[nid] = max(pots, key=pots.get)
            for e in adv_graph.edges:
                best_r, best_s = "Reject", -1e9
                for r_state in RELATION_STATES:
                    s = edge_unary[e.edge_id][r_state] + self._coupling_potential(
                        e, z_assign[e.subject_id], z_assign[e.object_id], r_state,
                        edge_unc[e.edge_id], node_unc[e.subject_id], node_unc[e.object_id],
                    )
                    if s > best_s:
                        best_s, best_r = s, r_state
                r_assign[e.edge_id] = best_r

        elif solver_mode == "reverse_sequential":
            # Relations fixed independently first, then entities conditioned on fixed relations
            for eid, pots in edge_unary.items():
                r_assign[eid] = max(pots, key=pots.get)
            for n in adv_graph.nodes:
                nid = n.node_id
                inc_edges = [e for e in adv_graph.edges if e.subject_id == nid or e.object_id == nid]
                best_z, best_s = "Reject", -1e9
                for z_state in ENTITY_STATES:
                    s = node_unary[nid][z_state]
                    for e in inc_edges:
                        z_s = z_state if e.subject_id == nid else "Preserve"
                        z_o = z_state if e.object_id == nid else "Preserve"
                        s += self._coupling_potential(
                            e, z_s, z_o, r_assign[e.edge_id],
                            edge_unc[e.edge_id], node_unc[e.subject_id], node_unc[e.object_id],
                        )
                    if s > best_s:
                        best_s, best_r = s, z_state
                        best_z = z_state
                z_assign[nid] = best_z

        elif solver_mode == "iterative":
            # Alternating coordinate ascent
            for nid, pots in node_unary.items():
                z_assign[nid] = max(pots, key=pots.get)
            for eid, pots in edge_unary.items():
                r_assign[eid] = max(pots, key=pots.get)
            for step in range(self.bp_iterations):
                iters = step + 1
                changed = False
                for e in adv_graph.edges:
                    best_r = max(
                        RELATION_STATES,
                        key=lambda rs: edge_unary[e.edge_id][rs]
                        + self._coupling_potential(
                            e, z_assign[e.subject_id], z_assign[e.object_id], rs,
                            edge_unc[e.edge_id], node_unc[e.subject_id], node_unc[e.object_id],
                        ),
                    )
                    if best_r != r_assign[e.edge_id]:
                        r_assign[e.edge_id] = best_r
                        changed = True
                for n in adv_graph.nodes:
                    nid = n.node_id
                    inc_edges = [e for e in adv_graph.edges if e.subject_id == nid or e.object_id == nid]
                    best_z = max(
                        ENTITY_STATES,
                        key=lambda zs: node_unary[nid][zs]
                        + sum(
                            self._coupling_potential(
                                e,
                                zs if e.subject_id == nid else z_assign[e.subject_id],
                                zs if e.object_id == nid else z_assign[e.object_id],
                                r_assign[e.edge_id],
                                edge_unc[e.edge_id],
                                node_unc[e.subject_id],
                                node_unc[e.object_id],
                            )
                            for e in inc_edges
                        ),
                    )
                    if best_z != z_assign[nid]:
                        z_assign[nid] = best_z
                        changed = True
                if not changed:
                    break

        elif solver_mode == "joint_robcon":
            z_assign, r_assign, iters, converged = self._solve_joint_ab(
                adv_graph, node_unary, edge_unary, edge_unc, node_unc
            )
        else:
            raise ValueError(f"Unknown solver_mode: {solver_mode}")

        # Compute independent baseline energy to quantify coupling gain
        z_ind = {nid: max(p, key=p.get) for nid, p in node_unary.items()}
        r_ind = {eid: max(p, key=p.get) for eid, p in edge_unary.items()}
        e_ind = self._total_energy(adv_graph, z_ind, r_ind, node_unary, edge_unary, edge_unc, node_unc)
        e_opt = self._total_energy(adv_graph, z_assign, r_assign, node_unary, edge_unary, edge_unc, node_unc)

        # Solve attribute decisions conditioned on resolved entity state & visual grounding
        attr_decisions: Dict[str, ComponentDecision] = {}
        node_decisions: Dict[str, ComponentDecision] = {}
        edge_decisions: Dict[str, ComponentDecision] = {}

        new_nodes: List[ObjectNode] = []
        id_to_new_node: Dict[str, ObjectNode] = {}
        for n in adv_graph.nodes:
            nid = n.node_id
            state = z_assign[nid]
            ev = node_ev[nid]
            resolved = ev.specific_label if state == "Preserve" else (ev.superclass_label if state == "Generalize" else "")
            node_decisions[nid] = ComponentDecision(
                component_id=nid,
                component_type="object",
                state=state,
                original_label=n.concept,
                resolved_label=resolved,
                score=node_unary[nid][state],
                uncertainty=node_unc[nid].uncertainty,
                diagnostic_case=node_unc[nid].diagnostic_case,
            )
            if state == "Reject":
                # Attribute decisions on rejected entity are also rejected unless independently strongly grounded
                for attr_type, attr_val in n.all_attributes():
                    aid = f"{nid}::{attr_type}::{attr_val}"
                    attr_decisions[aid] = ComponentDecision(
                        component_id=aid, component_type="attribute", state="Reject",
                        original_label=attr_val, resolved_label="",
                        score=-1.0, uncertainty=attr_unc[aid].uncertainty,
                        diagnostic_case=attr_unc[aid].diagnostic_case,
                    )
                continue

            kept_attrs: Dict[str, List[str]] = {}
            for attr_type, attr_val in n.all_attributes():
                aid = f"{nid}::{attr_type}::{attr_val}"
                a_pots = self.openset.attribute_unary_potentials(attr_type, attr_unc[aid], node_unary[nid])
                # Couple weakly with entity uncertainty (generalized node keeps high-confidence attributes)
                if state == "Generalize":
                    a_pots["Preserve"] -= 0.10
                    a_pots["Generalize"] += 0.10
                a_state = max(a_pots, key=a_pots.get)
                a_res = attr_val if a_state != "Reject" else ""
                attr_decisions[aid] = ComponentDecision(
                    component_id=aid, component_type="attribute", state=a_state,
                    original_label=attr_val, resolved_label=a_res,
                    score=a_pots[a_state], uncertainty=attr_unc[aid].uncertainty,
                    diagnostic_case=attr_unc[aid].diagnostic_case,
                )
                if a_state != "Reject":
                    kept_attrs.setdefault(attr_type, []).append(a_res)

            new_n = ObjectNode(
                node_id=nid,
                raw_name=resolved,
                concept=resolved,
                category_living=n.category_living,
                location_layer=n.location_layer,
                description=n.description,
                attributes=kept_attrs,
                bbox=n.bbox,
                confidence=node_unc[nid].calibrated_conf,
            )
            new_nodes.append(new_n)
            id_to_new_node[nid] = new_n

        new_edges: List[RelationTriple] = []
        for e in adv_graph.edges:
            r_state = r_assign[e.edge_id]
            s_node = id_to_new_node.get(e.subject_id)
            o_node = id_to_new_node.get(e.object_id)

            if r_state == "Reject" or (solver_mode != "independent" and (s_node is None or o_node is None)):
                edge_decisions[e.edge_id] = ComponentDecision(
                    component_id=e.edge_id, component_type="relation", state="Reject",
                    original_label=f"{e.subject_concept} [{e.predicate}] {e.object_concept}",
                    resolved_label="",
                    score=edge_unary[e.edge_id]["Reject"],
                    uncertainty=edge_unc[e.edge_id].uncertainty,
                    diagnostic_case=edge_unc[e.edge_id].diagnostic_case,
                )
                continue

            s_concept = s_node.concept if s_node is not None else e.subject_concept
            o_concept = o_node.concept if o_node is not None else e.object_concept
            pred_res = generalize_relation(e.predicate) if r_state == "Generalize" else e.predicate
            resolved_str = f"{s_concept} [{pred_res}] {o_concept}"
            edge_decisions[e.edge_id] = ComponentDecision(
                component_id=e.edge_id, component_type="relation", state=r_state,
                original_label=f"{e.subject_concept} [{e.predicate}] {e.object_concept}",
                resolved_label=resolved_str,
                score=edge_unary[e.edge_id][r_state],
                uncertainty=edge_unc[e.edge_id].uncertainty,
                diagnostic_case=edge_unc[e.edge_id].diagnostic_case,
            )
            new_edges.append(
                RelationTriple(
                    edge_id=e.edge_id,
                    subject_id=e.subject_id,
                    subject_concept=s_concept,
                    predicate=pred_res,
                    object_id=e.object_id,
                    object_concept=o_concept,
                    family=e.family,
                    confidence=edge_unc[e.edge_id].calibrated_conf,
                )
            )

        rec_graph = SceneGraph(
            nodes=new_nodes,
            edges=new_edges,
            overall_description=adv_graph.overall_description,
            raw_caption=adv_graph.raw_caption,
            format_valid=adv_graph.format_valid,
            parser_warnings=list(adv_graph.parser_warnings),
        )
        return GraphEquilibriumResult(
            reconstructed_graph=rec_graph,
            node_decisions=node_decisions,
            attribute_decisions=attr_decisions,
            edge_decisions=edge_decisions,
            total_energy=e_opt,
            coupling_gain=e_opt - e_ind,
            solver_mode=solver_mode,
            converged=converged,
            iterations=iters,
        )

    def _solve_joint_ab(
        self,
        graph: SceneGraph,
        node_unary: Dict[str, Dict[str, float]],
        edge_unary: Dict[str, Dict[str, float]],
        edge_unc: Dict[str, ComponentUncertainty],
        node_unc: Dict[str, ComponentUncertainty],
    ) -> Tuple[Dict[str, str], Dict[str, str], int, bool]:
        """Exact joint optimization for small graphs (|V|<=6), damped max-product BP otherwise."""
        n_nodes = len(graph.nodes)
        if n_nodes == 0:
            return {}, {}, 1, True

        # Exact joint argmax over Z and marginal-best R*(z_i, z_j) when tractable (3^N <= 729)
        if n_nodes <= 6:
            node_ids = [n.node_id for n in graph.nodes]
            best_score = -1e18
            best_z: Dict[str, str] = {}
            best_r: Dict[str, str] = {}
            for combo in itertools.product(ENTITY_STATES, repeat=n_nodes):
                z_map = dict(zip(node_ids, combo))
                score = sum(node_unary[nid][z_map[nid]] for nid in node_ids)
                r_map: Dict[str, str] = {}
                for e in graph.edges:
                    best_rs, best_re = "Reject", -1e18
                    for rs in RELATION_STATES:
                        val = edge_unary[e.edge_id][rs] + self._coupling_potential(
                            e, z_map[e.subject_id], z_map[e.object_id], rs,
                            edge_unc[e.edge_id], node_unc[e.subject_id], node_unc[e.object_id],
                        )
                        if val > best_re:
                            best_re, best_rs = val, rs
                    score += best_re
                    r_map[e.edge_id] = best_rs
                if score > best_score:
                    best_score = score
                    best_z = z_map
                    best_r = r_map
            return best_z, best_r, 1, True

        # Damped Max-Product Belief Propagation over factor graph (nodes <-> edges)
        beliefs_v: Dict[str, Dict[str, float]] = {
            nid: dict(pots) for nid, pots in node_unary.items()
        }
        msg_e_to_v: Dict[Tuple[str, str], Dict[str, float]] = {}
        for e in graph.edges:
            msg_e_to_v[(e.edge_id, e.subject_id)] = {s: 0.0 for s in ENTITY_STATES}
            msg_e_to_v[(e.edge_id, e.object_id)] = {s: 0.0 for s in ENTITY_STATES}

        converged = False
        iters = self.bp_iterations
        for step in range(self.bp_iterations):
            max_delta = 0.0
            new_msgs: Dict[Tuple[str, str], Dict[str, float]] = {}
            for e in graph.edges:
                s_id, o_id = e.subject_id, e.object_id
                # Incoming cavity beliefs (exclude current edge's message)
                cav_s = {
                    zs: beliefs_v[s_id][zs] - msg_e_to_v[(e.edge_id, s_id)][zs]
                    for zs in ENTITY_STATES
                }
                cav_o = {
                    zo: beliefs_v[o_id][zo] - msg_e_to_v[(e.edge_id, o_id)][zo]
                    for zo in ENTITY_STATES
                }
                # Compute new factor -> subject and factor -> object max-marginals
                m_to_s = {}
                for zs in ENTITY_STATES:
                    m_to_s[zs] = max(
                        cav_o[zo] + edge_unary[e.edge_id][rs] + self._coupling_potential(
                            e, zs, zo, rs, edge_unc[e.edge_id], node_unc[s_id], node_unc[o_id]
                        )
                        for zo in ENTITY_STATES
                        for rs in RELATION_STATES
                    )
                m_to_o = {}
                for zo in ENTITY_STATES:
                    m_to_o[zo] = max(
                        cav_s[zs] + edge_unary[e.edge_id][rs] + self._coupling_potential(
                            e, zs, zo, rs, edge_unc[e.edge_id], node_unc[s_id], node_unc[o_id]
                        )
                        for zs in ENTITY_STATES
                        for rs in RELATION_STATES
                    )
                # Zero-center messages for numerical stability
                for target_id, m in ((s_id, m_to_s), (o_id, m_to_o)):
                    mean_v = sum(m.values()) / len(m)
                    norm_m = {k: v - mean_v for k, v in m.items()}
                    old_m = msg_e_to_v[(e.edge_id, target_id)]
                    damped = {
                        k: self.bp_damping * old_m[k] + (1.0 - self.bp_damping) * norm_m[k]
                        for k in ENTITY_STATES
                    }
                    max_delta = max(max_delta, max(abs(damped[k] - old_m[k]) for k in ENTITY_STATES))
                    new_msgs[(e.edge_id, target_id)] = damped

            msg_e_to_v.update(new_msgs)
            # Recompute node beliefs
            for n in graph.nodes:
                nid = n.node_id
                b = dict(node_unary[nid])
                for e in graph.edges:
                    if e.subject_id == nid:
                        for zs in ENTITY_STATES:
                            b[zs] += msg_e_to_v[(e.edge_id, nid)][zs]
                    if e.object_id == nid:
                        for zo in ENTITY_STATES:
                            b[zo] += msg_e_to_v[(e.edge_id, nid)][zo]
                beliefs_v[nid] = b

            if max_delta < 1e-4:
                converged = True
                iters = step + 1
                break

        z_assign = {nid: max(b, key=b.get) for nid, b in beliefs_v.items()}
        r_assign = {}
        for e in graph.edges:
            r_assign[e.edge_id] = max(
                RELATION_STATES,
                key=lambda rs: edge_unary[e.edge_id][rs]
                + self._coupling_potential(
                    e, z_assign[e.subject_id], z_assign[e.object_id], rs,
                    edge_unc[e.edge_id], node_unc[e.subject_id], node_unc[e.object_id],
                ),
            )
        return z_assign, r_assign, iters, converged
