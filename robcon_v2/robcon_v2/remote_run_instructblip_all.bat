@echo off
setlocal
set "PYTHONUNBUFFERED=1"
set "HF_HUB_DISABLE_XET=1"
set "ROBPY=C:\Users\Kumar Ranjan Singh\miniconda3\envs\robcon\python.exe"

echo === Stage 1 (Add InstructBLIP 7B 4-bit + Re-aggregate All 5 VLMs) ===
"%ROBPY%" -u -m robcon_v2.run_pipeline --mode stage1 --hardware gpu_8gb --manifest robcon_v2_outputs\unique_run\manifest.json --out_dir robcon_v2_outputs\unique_run --max_eval_per_dataset 30 --models BLIP BLIP-2 LLaVA-1.5-7B Qwen2.5-VL-3B InstructBLIP --attacks FGSM PGD-20 CoA-100 --eps_sweep 8
if errorlevel 1 exit /b 1

echo === Stage 5 (Cross-Model x Cross-Dataset x Cross-Attack + Plots Across All 5 VLMs) ===
"%ROBPY%" -u -m robcon_v2.run_pipeline --mode stage5 --hardware gpu_8gb --manifest robcon_v2_outputs\unique_run\manifest.json --out_dir robcon_v2_outputs\unique_run --max_eval_per_dataset 30 --models LLaVA-1.5-7B Qwen2.5-VL-3B BLIP-2 BLIP InstructBLIP --attacks FGSM PGD-20 CoA-100 --eps_sweep 8
if errorlevel 1 exit /b 1

echo === InstructBLIP Stage 1 + Stage 5 + Plots complete! ===
