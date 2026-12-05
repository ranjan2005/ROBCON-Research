@echo off
setlocal
set "PYTHONUNBUFFERED=1"
set "HF_HUB_DISABLE_XET=1"
set "ROBPY=C:\Users\Kumar Ranjan Singh\miniconda3\envs\robcon\python.exe"

echo === 0. Quick BLIP-2 4-bit caption sanity check ===
"%ROBPY%" -u -c "from PIL import Image; from robcon_v2.backbones.adapters import HFBlipFamilyBackbone; b=HFBlipFamilyBackbone('Salesforce/blip2-opt-2.7b', family='blip2', load_4bit=True); print('BLIP-2 4bit:', repr(b.generate_caption(Image.open('robcon_v2_outputs/unique_run/datasets/coco/images/coco_00001.png'))))"
if errorlevel 1 exit /b 1

echo === 1. Running Stage 1 across BLIP, BLIP-2, Qwen2.5-VL-3B, LLaVA-1.5-7B ===
"%ROBPY%" -u -m robcon_v2.run_pipeline --mode stage1 --hardware gpu_8gb --manifest robcon_v2_outputs\unique_run\manifest.json --out_dir robcon_v2_outputs\unique_run --models BLIP BLIP-2 Qwen2.5-VL-3B LLaVA-1.5-7B --attacks FGSM PGD-20 CoA-100 --eps_sweep 1 2 4 8 16 --max_eval_per_dataset 30
if errorlevel 1 exit /b 1

echo === 2. Running Stage 3 (A+B vs AB) ===
"%ROBPY%" -u -m robcon_v2.run_pipeline --mode stage3 --hardware gpu_8gb --manifest robcon_v2_outputs\unique_run\manifest.json --out_dir robcon_v2_outputs\unique_run --models BLIP-2 Qwen2.5-VL-3B LLaVA-1.5-7B BLIP --max_eval_per_dataset 30
if errorlevel 1 exit /b 1

echo === 3. Running Stage 4 (Ablations A/B/C + beta_AOD) ===
"%ROBPY%" -u -m robcon_v2.run_pipeline --mode stage4 --hardware gpu_8gb --manifest robcon_v2_outputs\unique_run\manifest.json --out_dir robcon_v2_outputs\unique_run --models BLIP-2 Qwen2.5-VL-3B LLaVA-1.5-7B BLIP --max_eval_per_dataset 30
if errorlevel 1 exit /b 1

echo === 4. Running Stage 5 (Cross-Dataset, Model x Dataset x Attack ANOVA, Plots) ===
"%ROBPY%" -u -m robcon_v2.run_pipeline --mode stage5 --hardware gpu_8gb --manifest robcon_v2_outputs\unique_run\manifest.json --out_dir robcon_v2_outputs\unique_run --models BLIP BLIP-2 Qwen2.5-VL-3B LLaVA-1.5-7B --attacks FGSM PGD-20 CoA-100 --max_eval_per_dataset 30
if errorlevel 1 exit /b 1

echo === ALL UNIQUE_RUN STAGES COMPLETED ===
