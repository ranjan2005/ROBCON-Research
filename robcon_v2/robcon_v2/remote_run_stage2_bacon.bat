@echo off
setlocal
set "PYTHONUNBUFFERED=1"
set "HF_HUB_DISABLE_XET=1"
set "ROBPY=C:\Users\Kumar Ranjan Singh\miniconda3\envs\robcon\python.exe"

echo === Stage 2 (Float32-safe Coupled AB LoRA + Equilibrium on BACON 13B) ===
"%ROBPY%" -u -m robcon_v2.run_pipeline --mode train --hardware gpu_8gb --manifest robcon_v2_outputs\unique_run\manifest.json --out_dir robcon_v2_outputs\unique_run --train_samples 24 --epochs 2
if errorlevel 1 exit /b 1

echo === Stage 2 finite training completed! ===
