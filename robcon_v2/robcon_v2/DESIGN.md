# ROBCON v2: Attack-Conditioned Dependency-Aware Semantic Reconstruction (AB)

## 1. Core Architectural Shift: From `A + B + C` to Coupled `AB`

Instead of independent losses ($\mathcal{L}_{\text{clean}} + \mathcal{L}_{\text{adv}} + \mathcal{L}_{\text{obj}} + \mathcal{L}_{\text{attr}} + \mathcal{L}_{\text{rel}} + \mathcal{L}_{\text{open}}$), ROBCON v2 formulates structured captioning under adversarial perturbation as **Joint Dependency-Aware Semantic Graph Equilibrium (ACOSR)**:

$$(\mathbf{Z}^*, \mathbf{A}^*, \mathbf{R}^*) = \arg\max_{\mathbf{Z}, \mathbf{A}, \mathbf{R}} F\bigl(\mathbf{Z}, \mathbf{A}, \mathbf{R} \mid X_{\text{adv}}, \mathbf{U}_{\text{attack}}, \mathbf{U}_{\text{open}}\bigr)$$

where the joint decision objective is non-decomposable across entities, attributes, and relations:

$$F(\mathbf{Z}, \mathbf{A}, \mathbf{R}) = \sum_{i \in V} \phi_i(z_i, a_i \mid X_{\text{adv}}, U_i) + \sum_{(i,j) \in E} \psi_{ij}(z_i, z_j, r_{ij} \mid X_{\text{adv}}, U) + \sum_{(i,j) \in E} \omega_{ij}(r_{ij}, U_i, U_j, U_{ij}) + \Gamma(\mathbf{Z}, \mathbf{R}, \mathbf{A})$$

### Decision State Spaces
- **Entity state** $z_i \in \{\textsc{Preserve}, \textsc{Generalize}, \textsc{Reject}\}$:
  - $\textsc{Preserve}$: keep specific concept $c_i$ (e.g., `bicycle`)
  - $\textsc{Generalize}$: back off to grounded taxonomy superclass $\text{sup}(c_i)$ (e.g., `vehicle` or `bird`)
  - $\textsc{Reject}$: omit unsupported identity from reconstructed graph (prevents hallucination / familiar-label collapse)
- **Attribute state** $a_{ik} \in \{\textsc{Preserve}, \textsc{Generalize}, \textsc{Reject}\}$ across color, material, size, state, pose, and action.
- **Relation state** $r_{ij} \in \{\textsc{Preserve}, \textsc{Reconstruct}, \textsc{Generalize}, \textsc{Reject}\}$:
  - $\textsc{Preserve}$: retain exact directed triple $(c_i, p_{ij}, c_j)$
  - $\textsc{Reconstruct}$: re-link predicate over updated/generalized endpoint concepts $(c'_i, p'_{ij}, c'_j)$
  - $\textsc{Generalize}$: map specific predicate to coarser supported interaction (e.g., `riding` $\to$ `near / interacting with`)
  - $\textsc{Reject}$: suppress unsupported or inverted relation

### Bidirectional Coupling ($\psi_{ij}$ and $\Gamma$)
1. **Entity $\to$ Relation Constraint**: If either endpoint $z_i = \textsc{Reject}$ or $z_j = \textsc{Reject}$, exact relation $\textsc{Preserve}$ receives a hard dependency penalty $-\infty$ (or large $\Gamma_{\text{viol}}$); if an endpoint is $\textsc{Generalize}$, exact relation $\textsc{Preserve}$ is penalized unless interaction compatibility $\text{compat}(\text{sup}(c_i), p_{ij}, \text{sup}(c_j))$ holds, steering toward $\textsc{Reconstruct}$ or $\textsc{Generalize}$.
2. **Relation $\to$ Entity Feedback (What makes it `AB`, not `A -> B`)**: Strong visual interaction evidence $e_{ij}^{\text{vis}}$ and predicate stability $s_{ij}^{\text{rel}}$ feed back into $\psi_{ij}(z_i, z_j, r_{ij})$ so a coherent relation (e.g., `person [riding] bicycle`) reinforces preserving/generalizing an ambiguous endpoint (`bicycle`/`vehicle`) over rejecting it, whereas an incoherent/contradictory relation suppresses spurious endpoint labels.
3. **Solver**:
   - **Discrete Inference**: Max-product belief propagation (exact on trees, damped message passing on cyclic scene graphs) + exact exhaustive search for small graphs ($|V| \le 6$), directly comparable against `independent`, `sequential (E->R)`, `reverse_sequential (R->E)`, and `iterative` variants.
   - **Differentiable Training Layer**: Temperature-controlled Mean-Field / Sinkhorn equilibrium relaxation so gradients flow jointly through entity, attribute, and relation potentials during 8 GB VRAM LoRA fine-tuning.

## 2. Package Layout (`robcon_v2/`)
- `robcon_v2/configs/`: Hardware profiles (`gpu_8gb.yaml`, `gpu_6gb_local.yaml`) and experiment configs.
- `robcon_v2/graph/`: `schema.py`, `parser.py` (BACON + free-form caption parser), `taxonomy.py` (WordNet/COCO/NoCaps superclass hierarchy).
- `robcon_v2/models/`:
  - `uncertainty.py` (Module 1: Attack-Induced Uncertainty Estimator, 4-quadrant A/B/C/D diagnostics)
  - `openset.py` (Module 2: Open-Set PGR Semantic State Inference & Calibration)
  - `coupled_equilibrium.py` (Module 3: Joint Dependency-Aware Graph Equilibrium Solver + 5 comparison modes)
  - `caption_reconstructor.py` (Module 4: Evidence-Grounded Structured Caption Generator)
  - `robcon_system.py` (Unified end-to-end ROBCON v2 inference & differentiable training module)
  - `lora_trainer.py` (8 GB VRAM NF4 + LoRA + auxiliary coupled heads trainer)
- `robcon_v2/backbones/`: Unified adapter interface for `BACON`, `LLaVA-1.5 (7B/13B)`, `BLIP-2`, `InstructBLIP`, `BLIP`, `CoCa`, `Qwen2.5-VL`.
- `robcon_v2/attacks/`: `FGSM`, `PGD`, `CoA` (multimodal semantic chain attack) + norm/epsilon audit.
- `robcon_v2/metrics/`: Complete Object, Attribute, Relation, Graph, Caption, Open-Set, Group A–D, $R_{\text{utility}}$, $J$, and Conditional Relation Reliability metrics.
- `robcon_v2/data/`: Strict category-disjoint manifest builders & dataset loaders (`MS-COCO`, `NoCaps`, `Flickr30k`, `Winoground`, `Flickr8k`, `CC3M`).
- `robcon_v2/experiments/`: Stage 1–5 experiment runners (Experiments 1–42) + $2^3$ factorial ANOVA ($\beta_{AOD}$) & $\beta_{MDA}$.
- `robcon_v2/viz/`: Real-data publication plot generator (`make_plots.py`).
- `tests/`: Comprehensive `pytest` suite verifying every mathematical property and end-to-end execution.
