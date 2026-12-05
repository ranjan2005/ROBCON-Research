@echo off
setlocal
set "HF_HUB_DISABLE_XET=1"
set "ROBPY=C:\Users\Kumar Ranjan Singh\miniconda3\envs\robcon\python.exe"
"%ROBPY%" -m pytest robcon_v2\tests -v
if errorlevel 1 exit /b 1
"%ROBPY%" -c "from PIL import Image; from robcon_v2.backbones.adapters import HFBlipFamilyBackbone; b=HFBlipFamilyBackbone('Salesforce/blip2-opt-2.7b', family='blip2'); print('BLIP-2 test:', repr(b.generate_caption(Image.open('robcon_v2_outputs/full_run/datasets/coco/images/coco_00005.png'))))"
if errorlevel 1 exit /b 1
"%ROBPY%" -m robcon_v2.run_pipeline --mode prepare_data --datasets COCO NoCaps Flickr30k Winoground --max_samples 150 --train_samples 200 --out_dir robcon_v2_outputs\unique_run
