# Running ROBCON v2 on Your Remote 8GB GPU (and Local 6GB Smoke Testing)

## 1. Local Verification (Works Immediately on Your Windows Laptop)
Run the full unit test suite and offline smoke pipeline:
```powershell
cd c:\Users\DELL\Desktop\new_mtp
pytest robcon_v2/tests -v
python -m robcon_v2.run_pipeline --mode smoke --hardware gpu_6gb_local --out_dir robcon_v2_outputs/smoke
```

## 2. Remote 8GB GPU Execution Order (Strict 5-Stage Protocol)
Ensure `bitsandbytes>=0.43.0`, `peft>=0.10.0`, `transformers`, `datasets`, and `lpips` are installed on the 8GB GPU machine.

### Step A — Prepare Category-Disjoint Dataset Manifests
```bash
python -m robcon_v2.run_pipeline --mode prepare_data --datasets COCO NoCaps Flickr30k Winoground --max_samples 500 --out_dir robcon_v2_outputs
```

### Step B — Stage 1: Research-Gap Experiments (RG1–RG12)
Runs `BACON` (4-bit NF4), `LLaVA-1.5-7B`, `BLIP-2`, `InstructBLIP` across `FGSM`, `PGD-20` ($\epsilon \in \{1,2,4,8,16\}$), and `CoA-100`. Unavailable models are marked `Not Run` rather than interpolated.
```bash
python -m robcon_v2.run_pipeline --mode stage1 --hardware gpu_8gb --manifest robcon_v2_outputs/manifest.json --out_dir robcon_v2_outputs/stage1
```

### Step C — Stage 2/3: Train Coupled `AB` Equilibrium LoRA Adapter (<=8GB VRAM)
```bash
python -m robcon_v2.run_pipeline --mode train --hardware gpu_8gb --manifest robcon_v2_outputs/manifest.json --out_dir robcon_v2_outputs/train
```

### Step D — Generate Real Publication Plots (No Synthetic Data)
```bash
python -m robcon_v2.run_pipeline --mode plots --out_dir robcon_v2_outputs/stage1
```
