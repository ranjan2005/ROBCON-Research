@echo off
setlocal
set "ROBPY=C:\Users\Kumar Ranjan Singh\miniconda3\envs\robcon\python.exe"
set "HF_HUB_DISABLE_XET=1"
"%ROBPY%" -m robcon_v2.run_pipeline --mode prepare_data --datasets COCO NoCaps Flickr30k Winoground --max_samples 250 --train_samples 200 --out_dir robcon_v2_outputs\full_run
