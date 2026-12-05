@echo off
setlocal
set "PYTHONUNBUFFERED=1"
set "HF_HUB_DISABLE_XET=1"
set "ROBPY=C:\Users\Kumar Ranjan Singh\miniconda3\envs\robcon\python.exe"

echo === 1. Stage 1 across BLIP, BLIP-2, LLaVA-1.5-7B, Qwen2.5-VL-3B ===
"%ROBPY%" -u -m robcon_v2.run_pipeline --mode stage1 --hardware gpu_8gb --manifest robcon_v2_outputs\unique_run\manifest.json --out_dir robcon_v2_outputs\unique_run --models BLIP BLIP-2 LLaVA-1.5-7B Qwen2.5-VL-3B --attacks FGSM PGD-20 CoA-100 --eps_sweep 8 --max_eval_per_dataset 30
if errorlevel 1 exit /b 1

echo === 2. Stage 3 (A+B vs Coupled AB with real CLIP grounding) ===
"%ROBPY%" -u -m robcon_v2.run_pipeline --mode stage3 --hardware gpu_8gb --manifest robcon_v2_outputs\unique_run\manifest.json --out_dir robcon_v2_outputs\unique_run --models LLaVA-1.5-7B BLIP-2 Qwen2.5-VL-3B BLIP --max_eval_per_dataset 30
if errorlevel 1 exit /b 1

echo === 3. Stage 4 (Ablations A/B/C + beta_AOD with real CLIP grounding) ===
"%ROBPY%" -u -m robcon_v2.run_pipeline --mode stage4 --hardware gpu_8gb --manifest robcon_v2_outputs\unique_run\manifest.json --out_dir robcon_v2_outputs\unique_run --models LLaVA-1.5-7B BLIP-2 Qwen2.5-VL-3B BLIP --max_eval_per_dataset 30
if errorlevel 1 exit /b 1

echo === 4. Stage 5 (Cross-Model x Cross-Dataset x Cross-Attack + Plots) ===
"%ROBPY%" -u -m robcon_v2.run_pipeline --mode stage5 --hardware gpu_8gb --manifest robcon_v2_outputs\unique_run\manifest.json --out_dir robcon_v2_outputs\unique_run --models BLIP BLIP-2 LLaVA-1.5-7B Qwen2.5-VL-3B --attacks FGSM PGD-20 CoA-100 --max_eval_per_dataset 30
if errorlevel 1 exit /b 1

echo === ALL 4-VLM STAGES COMPLETED ===
