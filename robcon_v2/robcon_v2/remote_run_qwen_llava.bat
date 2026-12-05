@echo off
cd /d "C:\Users\Kumar Ranjan Singh\new_mtp"
"C:\Users\Kumar Ranjan Singh\miniconda3\envs\robcon\python.exe" -u -m robcon_v2.run_pipeline --mode stage1 --hardware gpu_8gb --out_dir robcon_v2_outputs\unique_run --manifest robcon_v2_outputs\unique_run\manifest.json --clip_ckpt BACON\ckpt\ViT-B-32.pt --models BLIP BLIP-2 Qwen2.5-VL-3B LLaVA-1.5-7B --max_eval_per_dataset 30
