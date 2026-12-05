@echo off
setlocal
set "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
set "HF_HUB_DISABLE_XET=1"
set "ROBPY=C:\Users\Kumar Ranjan Singh\miniconda3\envs\robcon\python.exe"
"%ROBPY%" -m robcon_v2.run_pipeline --mode stage1 --hardware gpu_8gb --manifest robcon_v2_outputs\full_run\manifest.json --out_dir robcon_v2_outputs\full_run --models BLIP BLIP-2 --attacks FGSM PGD-20 CoA-100 --eps_sweep 1 2 4 8 16 --max_eval_per_dataset 50
