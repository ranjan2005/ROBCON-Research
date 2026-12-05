@echo off
setlocal
set "PYTHONUNBUFFERED=1"
set "HF_HUB_DISABLE_XET=1"
set "ROBPY=C:\Users\Kumar Ranjan Singh\miniconda3\envs\robcon\python.exe"

echo === Stage 3 (Calibrated CLIP + AB vs A+B across 120 samples) ===
"%ROBPY%" -u -m robcon_v2.run_pipeline --mode stage3 --hardware gpu_8gb --manifest robcon_v2_outputs\unique_run\manifest.json --out_dir robcon_v2_outputs\unique_run --models LLaVA-1.5-7B BLIP-2 Qwen2.5-VL-3B BLIP --max_eval_per_dataset 30
if errorlevel 1 exit /b 1

echo === Stage 4 (Calibrated CLIP + Ablations A/B/C + beta_AOD across 120 samples) ===
"%ROBPY%" -u -m robcon_v2.run_pipeline --mode stage4 --hardware gpu_8gb --manifest robcon_v2_outputs\unique_run\manifest.json --out_dir robcon_v2_outputs\unique_run --models LLaVA-1.5-7B BLIP-2 Qwen2.5-VL-3B BLIP --max_eval_per_dataset 30
if errorlevel 1 exit /b 1

echo === Stage 5 (Cross-Model x Cross-Dataset x Cross-Attack + Plots) ===
"%ROBPY%" -u -m robcon_v2.run_pipeline --mode stage5 --hardware gpu_8gb --manifest robcon_v2_outputs\unique_run\manifest.json --out_dir robcon_v2_outputs\unique_run --models BLIP BLIP-2 LLaVA-1.5-7B Qwen2.5-VL-3B --attacks FGSM PGD-20 CoA-100 --max_eval_per_dataset 30
if errorlevel 1 exit /b 1

echo === FINAL STAGES 3-5 + PLOTS COMPLETED ===
