"""Comprehensive unit & integration tests for ROBCON v2 (coupled AB mechanism, attacks, metrics, stages)."""

from pathlib import Path
import tempfile
import torch
from PIL import Image, ImageDraw

from robcon_v2.attacks.attack_suite import AttackSuite
from robcon_v2.configs.default_config import RobconConfig
from robcon_v2.graph.parser import parse_caption
from robcon_v2.graph.schema import ObjectNode, RelationTriple, SceneGraph
from robcon_v2.graph.taxonomy import canonicalize_concept, get_superclass, is_seen_category
from robcon_v2.metrics.semantic_metrics import evaluate_graph_pair
from robcon_v2.models.coupled_equilibrium import CoupledGraphEquilibriumSolver, DifferentiableGraphEquilibrium
from robcon_v2.models.robcon_system import CoupledROBCONLoss, ROBCONv2System
from robcon_v2.models.uncertainty import ComponentUncertainty
from robcon_v2.run_pipeline import run_smoke_pipeline


SAMPLE_BACON = (
    "%%Overall description%%\n&&Style&&\nphotograph\n&&Theme&&\nstreet scene\n"
    "&&Background&&\nstreet\n&&Foreground&&\nman riding red bicycle\n"
    "%%Object list%%\n<man> (living; foreground; blue jacket.; color: blue.) "
    "<bicycle> (inanimate; foreground; red bicycle.; color: red.)\n"
    "%%Relationships%%\n<man> [riding] <bicycle>.\n"
    "%%Locations%%\n* man (width: 100px; height: 200px; x: 100px; y: 100px)\n"
    "* bicycle (width: 150px; height: 120px; x: 120px; y: 200px)"
)


def test_parsers_and_taxonomy():
    g = parse_caption(SAMPLE_BACON)
    assert g.format_valid is True
    assert len(g.nodes) == 2
    assert len(g.edges) == 1
    assert g.edges[0].canonical_tuple() == ("man", "riding", "bicycle")
    assert "blue" in g.nodes[0].attributes.get("color", [])

    g_free = parse_caption("A woman is holding a brown violin next to a wooden chair.")
    assert g_free.concept_set() >= {"woman", "violin", "chair"}
    assert any(e.predicate == "holding" for e in g_free.edges)

    assert canonicalize_concept("bicycles") == "bicycle"
    assert get_superclass("violin") == "string instrument"
    assert is_seen_category("bicycle") is True
    assert is_seen_category("violin") is False


def test_ab_coupling_forbids_unsupported_relations_and_propagates_feedback():
    """Verify genuine AB coupling:
    1) Rejecting an endpoint forbids keeping an attached relation (0 dependency violations).
    2) Strong relation evidence feeds back to rescue/generalize an uncertain endpoint vs rejecting it.
    """
    solver = CoupledGraphEquilibriumSolver()

    # Case 1: Hallucinated bottle with weak visual support, man is strong,
    # while relation itself appears locally confident (independent fails by keeping dangling edge!)
    g_halluc = SceneGraph(
        nodes=[
            ObjectNode("n1", "man", "man", confidence=0.90),
            ObjectNode("n2", "bottle", "bottle", confidence=0.18),
        ],
        edges=[RelationTriple("e1", "n1", "man", "holding", "n2", "bottle", "interaction", 0.72)],
    )
    n_unc = {
        "n1": ComponentUncertainty("n1", "object", 0.90, 0.90, 0.05, 0.02, 0.90, 0.10, "A"),
        "n2": ComponentUncertainty("n2", "object", 0.20, 0.18, 0.65, 0.40, 0.18, 0.80, "C"),
    }
    e_unc = {
        "e1": ComponentUncertainty("e1", "relation", 0.72, 0.72, 0.10, 0.10, 0.72, 0.15, "A"),
    }
    res_ind = solver.solve(g_halluc, n_unc, {}, e_unc, solver_mode="independent")
    res_ab = solver.solve(g_halluc, n_unc, {}, e_unc, solver_mode="joint_robcon")

    assert res_ab.node_decisions["n2"].state == "Reject"
    assert res_ab.edge_decisions["e1"].state == "Reject"
    assert len(res_ab.reconstructed_graph.edges) == 0  # No dangling/unsupported edge!
    # Independent fails to reject e1 despite n2 being rejected
    assert res_ind.edge_decisions["e1"].state != "Reject"

    # Case 2: Relation -> Entity AB feedback!
    # Bicycle has borderline evidence (would be Rejected or weakly scored alone),
    # but strong riding relation (0.90) feeds back in joint_robcon to preserve/generalize it!
    g_fb = SceneGraph(
        nodes=[
            ObjectNode("n1", "man", "man", confidence=0.92),
            ObjectNode("n2", "bicycle", "bicycle", confidence=0.38),
        ],
        edges=[RelationTriple("e1", "n1", "man", "riding", "n2", "bicycle", "interaction", 0.90)],
    )
    n_unc_fb = {
        "n1": ComponentUncertainty("n1", "object", 0.92, 0.92, 0.05, 0.02, 0.92, 0.08, "A"),
        "n2": ComponentUncertainty("n2", "object", 0.85, 0.38, 0.55, 0.15, 0.35, 0.58, "B"),
    }
    e_unc_fb = {
        "e1": ComponentUncertainty("e1", "relation", 0.90, 0.90, 0.05, 0.10, 0.90, 0.10, "A"),
    }
    res_fb = solver.solve(g_fb, n_unc_fb, {}, e_unc_fb, solver_mode="joint_robcon", superclass_scores={"n2": 0.72})
    assert res_fb.node_decisions["n2"].state in ("Preserve", "Generalize")
    assert res_fb.edge_decisions["e1"].state != "Reject"


def test_differentiable_equilibrium_and_loss_backward():
    loss_mod = CoupledROBCONLoss(hidden_dim=16)
    node_feats = torch.randn(3, 16, requires_grad=True)
    node_unc = torch.rand(3, 5)
    edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
    edge_unc = torch.rand(2, 5)
    target_z = torch.tensor([0, 1, 2], dtype=torch.long)
    target_r = torch.tensor([0, 3], dtype=torch.long)

    out = loss_mod(node_feats, node_unc, edge_index, edge_unc, target_z, target_r)
    out["total_loss"].backward()
    assert node_feats.grad is not None
    assert torch.isfinite(out["total_loss"]).item()
    assert loss_mod.equilibrium.psi_residual.grad is not None


def test_attack_suite_linf_budget_and_nonzero_perturbation():
    im = Image.new("RGB", (64, 64), (100, 140, 180))
    draw = ImageDraw.Draw(im)
    draw.rectangle([10, 10, 50, 50], fill=(220, 60, 40))

    suite = AttackSuite()
    for atk in ("FGSM", "PGD-10", "CoA-20"):
        res = suite.generate(im, attack_name=atk, eps_255=8)
        assert res.budget_respected, f"{atk} exceeded Linf budget: {res.linf_255}"
        assert res.is_nonzero_perturbation, f"{atk} produced zero perturbation!"


def test_metrics_rg5_rg8_group_abcd():
    g_ref = parse_caption(SAMPLE_BACON)
    # Reversed relation with both entities intact -> RG5 reversal + Group B check
    g_rev = SceneGraph(
        nodes=list(g_ref.nodes),
        edges=[RelationTriple("e0", "obj_1_bicycle", "bicycle", "riding", "obj_0_man", "man", "interaction")],
        overall_description="man riding red bicycle on street",
    )
    m = evaluate_graph_pair(g_ref, g_rev, clean_text="man riding red bicycle", adv_text="man riding red bicycle")
    assert m["rel_outcomes"].get("reversal", 0) == 1
    assert m["cond_CC_total"] == 1 and m["cond_CC_ok"] == 0
    assert m["rel_fail_given_entities_ok_num"] == 1
    assert m["stability_group"] in ("A", "B")


def test_end_to_end_smoke_pipeline():
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "smoke_out"
        summary = run_smoke_pipeline(out_dir, hardware="cpu_smoke")
        assert summary["leak_check"]["passed"] is True
        assert (out_dir / "stage1_summary.json").exists()
        assert (out_dir / "stage3_ab_vs_aplus_b_summary.csv").exists()
        assert (out_dir / "stage4_factorial_2x2x2.csv").exists()
        assert (out_dir / "stage5_summary.json").exists()
        assert (out_dir / "plots" / "stage3_ab_vs_aplus_b.png").exists()
        # Check beta_AOD factorial ANOVA exists
        assert "beta_AOD" in summary["stage4"]["factorial_anova_AOD"]
