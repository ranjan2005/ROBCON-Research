@echo off
setlocal
set "ROBPY=C:\Users\Kumar Ranjan Singh\miniconda3\envs\robcon\python.exe"
"%ROBPY%" -c "import torch, torchvision, transformers, peft, bitsandbytes, datasets, scipy.stats, matplotlib.pyplot, PIL, lpips, clip; print('ALL CORE PACKAGES OK; CUDA:', torch.cuda.is_available())"
if errorlevel 1 exit /b 1
"%ROBPY%" -m pytest robcon_v2\tests -v
