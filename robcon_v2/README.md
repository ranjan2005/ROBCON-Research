# ROBCON v2: Attack-Conditioned Dependency-Aware Semantic Reconstruction (`AB`)

Official implementation, empirical Stage 1–5 evaluation outputs, 15 publication figures, and MTP thesis documentation for **ROBCON v2**, a coupled factor-graph and differentiable equilibrium framework that protects structured and open-set Vision–Language Model (VLM) captioning against adversarial attacks within an **8 GB consumer GPU budget**.

---

## Key Architectural Shift: From Uncoupled `A + B + C` to Coupled `AB`

Existing robustness pipelines optimize or filter entities (`A`) and relationships (`B`) independently, leaving structural contradictions (`P(r_ij = Preserve | z_i = Reject) > 0`) and allowing open-set objects to collapse into frequent familiar labels. **ROBCON v2** unifies them into a single **Joint Dependency-Aware Semantic Graph Equilibrium**:

```
Adversarial Image (X_adv) + Raw VLM Caption
   └─► Scene Graph Parser (Objects, Attributes, Directed Relations) + ViT-B/32 CLIP Grounding
         └─► Module 1: Attack-Induced Uncertainty Estimator (Diagnostic Cases A / B / C / D)
               └─► Module 2: Open-Set Preserve–Generalize–Reject (PGR) Taxonomy Potentials
                     └─► Module 3: Coupled AB Equilibrium Solver (Exact / Max-Product BP / Diff Mean-Field)
                           ├─ Entity → Relation Guard (Reject endpoint ⇒ Reject relation, 0 violations)
                           └─ Relation → Entity Feedback (Visual interaction rescues blurred endpoints)
                                 └─► Module 4: Evidence-Grounded Reconstructed Graph & Natural Caption
```

---

## Directory Structure (`robcon_v2/`)

| Folder / File | Purpose |
| --- | --- |
| `robcon_v2/` | Full Python package: configs, scene-graph parser/taxonomy, Modules 1–4, 4-bit NF4 LoRA trainer, 5 VLM adapters, attack suite (`FGSM`, `PGD-20`, `CoA-100`), metrics, Stage 1–5 experiment runners, and unit tests. |
| `robcon_v2/viz/make_thesis_15_plots.py` | Generates all 15 verified publication figures directly from CSV/JSON outputs. |
| `results/` | Complete Stage 1 (`2,760` rows across 5 VLMs), Stage 2 (`train_history.json` + 13B `BACON` subset comparison), Stage 3 (`6` solver modes), Stage 4 (`10` ablations + $2^3$ ANOVA), Stage 5 (`3,600` cross-model/dataset rows + `human_eval_blind_sheet.csv`), and all 15 figures (`figures_15/`). |
| `thesis/` | Complete 18-section LaTeX thesis report (`main.tex`, `references.bib`, 15 PDF vector figures, and compiled `main.pdf`). |

---

## Verified Experimental Highlights (`NVIDIA RTX A1000 8 GB`)

- **Stage 1 Research-Gap Audit (`2,760` rows across `BLIP`, `BLIP-2`, `LLaVA-1.5-7B`, `InstructBLIP`, `Qwen2.5-VL-3B`)**:
  - Surface caption similarity vs. graph consistency (`RG3`): Pearson $r = -0.0023$ ($p = 0.9030$), Spearman $\rho = -0.0411$.
  - Component degradation asymmetry (`RG4`): `OC = 0.5565`, `AC = 0.7299`, `RC = 0.2238` (`rel_deletion = 76.04%`).
  - Endpoint–relation coupling (`RG8`): `CC = 0.7758` (`1412/1820`) vs. `CI = IC = II = 0.0000` (`0/4437`).
  - Open-set collapse (`RG9–11`): `seen_recall = 0.6960` vs. `novel_exact_recall = 0.3706`, `familiar_substitution_rate = 0.1892`.
- **Stage 2 13B `BACON` 8 GB Paired LoRA + Equilibrium Training (`24` samples × `2` epochs)**:
  - Finite loss convergence in `float32`-stabilized rank-4 LoRA + `CoupledROBCONLoss`: Epoch 1 `5.6098` → Epoch 2 `4.7897`.
  - 4-Dataset Subset (`CoA-100`, $\epsilon = 8/255$): `ROBCON-BACON (Stage 2) + ROBCON-AB` achieves `AC = 1.0000`, highest `adv_CIDEr = 6.6467` (vs. `6.1266` raw), `0.0000` dependency violations, and cuts `os_CHAIR` by **-27.00 pp** (`0.5257 → 0.2557`; **-27.83 pp** on base `BACON`).
- **Stage 3 Mechanism Validation (`LLaVA-1.5-7B`, `CoA-100`, $n = 120$)**:
  - `joint_robcon (AB)` beats `independent (A+B)`, `sequential`, `reverse_sequential`, and `iterative` on `ACC` (`0.3740`), `RC` (`0.1112`), and `graph_F1` (`0.2571`), reduces `os_CHAIR` by **-14.09 pp** vs. `raw` (`0.5042 → 0.3633`), and achieves `0.0000` dependency violations (vs. `0.0531` for `A+B`).
- **Stage 5 Cross-Model Portability (`3,600` rows across 5 VLMs × 4 Datasets × 3 Attacks)**:
  - `os_CHAIR` drops by **-20.74 pp** on `InstructBLIP` (`0.5761 → 0.3687`), **-20.04 pp** on `Qwen2.5-VL-3B` (`0.6037 → 0.4033`), and **-15.69 pp** on `LLaVA-1.5-7B` (`0.5052 → 0.3483`), with `0.0000` dependency violations across all 3,600 rows.

---

## Quickstart & Reproduction

```bash
# 1. Install remote dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r robcon_v2/requirements_remote.txt
pip install git+https://github.com/openai/CLIP.git

# 2. Run unit test suite (6/6 passing)
python -m pytest robcon_v2/tests -v

# 3. Run offline smoke pipeline
python -m robcon_v2.run_pipeline --mode smoke --hardware gpu_6gb_local --out_dir robcon_v2_outputs/smoke

# 4. Reproduce 8GB GPU Stages 1-5 & 15 plots
python -m robcon_v2.run_pipeline --mode stage1 --hardware gpu_8gb --max_eval_per_dataset 30
python -m robcon_v2.run_pipeline --mode train --hardware gpu_8gb --train_samples 24 --epochs 2
python -m robcon_v2.run_pipeline --mode stage5 --hardware gpu_8gb --max_eval_per_dataset 30
python -m robcon_v2.viz.make_thesis_15_plots
```

> **Note:** Large raw image datasets (`datasets/`, `adv_images/`) and multi-GB model weights (`BACON/ckpt/`, `adapter_model.safetensors`) are excluded from version control; all evaluation metrics CSVs/JSONs, `train_history.json`, 15 plots, source code, and compiled thesis PDF are included directly in this folder.
