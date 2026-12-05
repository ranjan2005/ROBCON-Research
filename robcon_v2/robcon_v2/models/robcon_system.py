"""Unified ROBCON v2 system: Modules 1-4 + differentiable coupled training objective."""

from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from ..configs.default_config import RobconConfig
from ..graph.parser import parse_caption
from ..graph.schema import GraphEquilibriumResult, SceneGraph
from ..graph.taxonomy import get_superclass
from .caption_reconstructor import EvidenceGroundedReconstructor
from .coupled_equilibrium import (
    CoupledGraphEquilibriumSolver,
    DifferentiableGraphEquilibrium,
)
from .openset import OpenSetStateEstimator
from .uncertainty import AttackUncertaintyEstimator, UncertaintyEstimatorNet


class CoupledROBCONLoss(nn.Module):
    """Coupled joint equilibrium training objective (AB, not additive A+B+C).

    Instead of separate unweighted losses for objects, attributes, and relations,
    supervision flows through the DifferentiableGraphEquilibrium marginals q_v, q_e:
    - Entity & relation marginals are jointly optimized to match ground-truth PGR states
    - Dependency violation regularization penalizes q_e[Preserve/Reconstruct] when q_v[Reject] is high
    - Sequence distillation weights token loss by reconstructed graph confidence
    """

    def __init__(self, hidden_dim: int = 512):
        super().__init__()
        self.unc_net = UncertaintyEstimatorNet(in_dim=5, hidden_dim=32)
        self.node_head = nn.Linear(hidden_dim + 1, 3)  # Preserve, Generalize, Reject
        self.edge_head = nn.Linear(hidden_dim * 2 + 3, 4)  # Preserve, Reconstruct, Generalize, Reject
        self.equilibrium = DifferentiableGraphEquilibrium(num_steps=5, temperature=0.7)

    def forward(
        self,
        node_feats: torch.Tensor,      # (N, D)
        node_unc_feats: torch.Tensor,  # (N, 5)
        edge_index: torch.Tensor,      # (2, E)
        edge_unc_feats: torch.Tensor,  # (E, 5)
        target_z: torch.Tensor,        # (N,) long in {0, 1, 2}
        target_r: torch.Tensor,        # (E,) long in {0, 1, 2, 3}
        seq_ce_loss: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        u_v = self.unc_net(node_unc_feats)  # (N,)
        node_in = torch.cat([node_feats, u_v.unsqueeze(-1)], dim=-1)
        node_logits = self.node_head(node_in)  # (N, 3)

        if edge_index.numel() > 0:
            u_e = self.unc_net(edge_unc_feats)
            src, dst = edge_index[0], edge_index[1]
            edge_in = torch.cat(
                [node_feats[src], node_feats[dst], u_v[src].unsqueeze(-1), u_v[dst].unsqueeze(-1), u_e.unsqueeze(-1)],
                dim=-1,
            )
            edge_logits = self.edge_head(edge_in)
        else:
            edge_logits = torch.zeros((0, 4), device=node_feats.device, dtype=node_feats.dtype)

        q_v, q_e = self.equilibrium(node_logits, edge_logits, edge_index)

        loss_v = F.nll_loss(torch.log(q_v.clamp_min(1e-6)), target_z)
        if q_e.numel() > 0 and target_r.numel() > 0:
            loss_e = F.nll_loss(torch.log(q_e.clamp_min(1e-6)), target_r)
            src, dst = edge_index[0], edge_index[1]
            # Structural dependency penalty: endpoint reject mass * non-reject relation mass
            rej_mass = torch.maximum(q_v[src, 2], q_v[dst, 2])
            non_rej_rel = 1.0 - q_e[:, 3]
            loss_dep = (rej_mass * non_rej_rel).mean()
        else:
            loss_e = node_feats.new_tensor(0.0)
            loss_dep = node_feats.new_tensor(0.0)

        total = loss_v + loss_e + 0.75 * loss_dep
        if seq_ce_loss is not None:
            # Evidence-weighted sequence loss (suppress memorizing unsupported targets)
            avg_keep = (1.0 - q_v[:, 2]).mean().detach()
            total = total + avg_keep * seq_ce_loss

        return {
            "total_loss": total,
            "node_eq_loss": loss_v,
            "edge_eq_loss": loss_e,
            "dep_violation_loss": loss_dep,
            "q_v": q_v,
            "q_e": q_e,
        }


class VisualEvidenceScorer:
    """Scores visual grounding of nodes, superclasses, and relation crops using CLIP (optional)."""

    def __init__(self, clip_model: Any = None, clip_preprocess: Any = None, device: str = "cpu"):
        self.clip_model = clip_model
        self.clip_preprocess = clip_preprocess
        self.device = device

    def _clip_similarity(self, image: Image.Image, prompts: List[str]) -> List[float]:
        if self.clip_model is None or self.clip_preprocess is None or not prompts:
            return [0.75 for _ in prompts]
        import clip as clip_lib  # local clip package
        with torch.no_grad():
            img_in = self.clip_preprocess(image).unsqueeze(0).to(self.device)
            txt_in = clip_lib.tokenize(prompts, truncate=True).to(self.device)
            img_feat = self.clip_model.encode_image(img_in)
            txt_feat = self.clip_model.encode_text(txt_in)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
            txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
            sims = (img_feat @ txt_feat.T).reshape(-1).cpu().tolist()
        # Calibrate ViT-B/32 CLIP cosine similarity (empirically p10~0.195, p50~0.227, p75~0.247
        # on multi-object COCO/NoCaps/Flickr scenes) onto [0, 1] evidence
        return [max(0.0, min(1.0, (float(s) - 0.15) / 0.11)) for s in sims]

    def score_graph(
        self,
        image: Optional[Image.Image],
        graph: SceneGraph,
    ) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
        if image is None or self.clip_model is None:
            n_scores = {n.node_id: float(n.confidence) for n in graph.nodes}
            s_scores = {n.node_id: min(1.0, float(n.confidence) + 0.12) for n in graph.nodes}
            e_scores = {e.edge_id: float(e.confidence) for e in graph.edges}
            return n_scores, s_scores, e_scores

        node_prompts = [f"a photo of a {n.concept}" for n in graph.nodes]
        sup_prompts = [f"a photo of a {get_superclass(n.concept)}" for n in graph.nodes]
        edge_prompts = [f"{e.subject_concept} {e.predicate} {e.object_concept}" for e in graph.edges]

        n_vals = self._clip_similarity(image, node_prompts)
        s_vals = self._clip_similarity(image, sup_prompts)
        e_vals = self._clip_similarity(image, edge_prompts)

        n_scores = {n.node_id: v for n, v in zip(graph.nodes, n_vals)}
        s_scores = {n.node_id: v for n, v in zip(graph.nodes, s_vals)}
        e_scores = {e.edge_id: v for e, v in zip(graph.edges, e_vals)}
        return n_scores, s_scores, e_scores


class ROBCONv2System:
    """Portable coupled AB semantic reconstruction pipeline (works across any caption backbone)."""

    def __init__(self, config: Optional[RobconConfig] = None, clip_model: Any = None, clip_preprocess: Any = None):
        self.config = config or RobconConfig()
        self.uncertainty_estimator = AttackUncertaintyEstimator()
        self.openset_estimator = OpenSetStateEstimator(
            generalize_prior=self.config.generalize_prior,
            reject_prior=self.config.reject_prior,
        )
        self.equilibrium_solver = CoupledGraphEquilibriumSolver(
            openset_estimator=self.openset_estimator,
            coupling_lambda=self.config.coupling_lambda,
            feedback_gamma=self.config.feedback_gamma,
            contradiction_penalty=self.config.contradiction_penalty,
            bp_iterations=self.config.bp_iterations,
            bp_damping=self.config.bp_damping,
        )
        self.reconstructor = EvidenceGroundedReconstructor()
        self.visual_scorer = VisualEvidenceScorer(clip_model=clip_model, clip_preprocess=clip_preprocess)

    def reconstruct(
        self,
        adv_caption: str,
        adv_image: Optional[Image.Image] = None,
        clean_caption: Optional[str] = None,
        clean_image: Optional[Image.Image] = None,
        adv_graph: Optional[SceneGraph] = None,
        clean_graph: Optional[SceneGraph] = None,
        node_visual_scores: Optional[Dict[str, float]] = None,
        clean_node_visual_scores: Optional[Dict[str, float]] = None,
        node_rep_shifts: Optional[Dict[str, float]] = None,
        edge_visual_scores: Optional[Dict[str, float]] = None,
        edge_rep_shifts: Optional[Dict[str, float]] = None,
        superclass_scores: Optional[Dict[str, float]] = None,
        attack_strength: float = 0.0,
        solver_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run Modules 1 -> 2 -> 3 -> 4 and return reconstructed graph + captions + diagnostics."""
        g_adv = adv_graph or parse_caption(adv_caption)
        g_cln = clean_graph or (parse_caption(clean_caption) if clean_caption else None)

        if adv_image is not None and (node_visual_scores is None or edge_visual_scores is None):
            vn, vs, ve = self.visual_scorer.score_graph(adv_image, g_adv)
            node_visual_scores = node_visual_scores or vn
            superclass_scores = superclass_scores or vs
            edge_visual_scores = edge_visual_scores or ve

        if clean_image is not None and g_cln is not None and clean_node_visual_scores is None:
            cn, _, _ = self.visual_scorer.score_graph(clean_image, g_cln)
            clean_node_visual_scores = cn

        n_unc, a_unc, e_unc = self.uncertainty_estimator.estimate_graph_uncertainty(
            adv_graph=g_adv,
            clean_graph=g_cln,
            node_visual_scores=node_visual_scores,
            clean_node_visual_scores=clean_node_visual_scores,
            node_rep_shifts=node_rep_shifts,
            edge_visual_scores=edge_visual_scores,
            edge_rep_shifts=edge_rep_shifts,
            attack_strength=attack_strength,
        )

        eq_result: GraphEquilibriumResult = self.equilibrium_solver.solve(
            adv_graph=g_adv,
            node_unc=n_unc,
            attr_unc=a_unc,
            edge_unc=e_unc,
            solver_mode=solver_mode or self.config.solver_mode,
            superclass_scores=superclass_scores,
        )

        bacon_text = self.reconstructor.to_bacon_caption(eq_result.reconstructed_graph)
        natural_text = self.reconstructor.to_natural_caption(eq_result.reconstructed_graph)

        return {
            "raw_adv_graph": g_adv,
            "clean_ref_graph": g_cln,
            "equilibrium": eq_result,
            "reconstructed_graph": eq_result.reconstructed_graph,
            "reconstructed_bacon_caption": bacon_text,
            "reconstructed_natural_caption": natural_text,
            "node_uncertainties": n_unc,
            "edge_uncertainties": e_unc,
        }
