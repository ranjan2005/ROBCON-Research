@echo off
setlocal
set "PYTHONUNBUFFERED=1"
set "HF_HUB_DISABLE_XET=1"
set "ROBPY=C:\Users\Kumar Ranjan Singh\miniconda3\envs\robcon\python.exe"

echo === Stage 2 Verification: Base BACON 13B vs Trained ROBCON-BACON (4-Dataset Subset) ===
"%ROBPY%" -u -m robcon_v2.eval_bacon_stage2_subset --manifest robcon_v2_outputs\unique_run\manifest.json --out_dir robcon_v2_outputs\unique_run --per_dataset 1
if errorlevel 1 exit /b 1

echo === BACON vs ROBCON-BACON subset evaluation complete! ===
