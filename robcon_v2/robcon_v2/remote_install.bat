@echo off
setlocal
set "ROBPY=C:\Users\Kumar Ranjan Singh\miniconda3\envs\robcon\python.exe"
if not exist "%ROBPY%" (
    echo ERROR: %ROBPY% not found
    exit /b 1
)
"%ROBPY%" --version
echo === Installing PyTorch CUDA 12.4 ===
"%ROBPY%" -m pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu124
if errorlevel 1 exit /b 1
echo === Installing ROBCON v2 requirements ===
"%ROBPY%" -m pip install -q -r robcon_v2\requirements_remote.txt
if errorlevel 1 exit /b 1
echo === Installing OpenAI CLIP (no git needed) ===
"%ROBPY%" -m pip install -q https://github.com/openai/CLIP/archive/refs/heads/main.zip ftfy regex
if errorlevel 1 exit /b 1
echo === Verifying CUDA + bitsandbytes + peft ===
"%ROBPY%" -c "import torch, bitsandbytes, peft, transformers, clip; print('CUDA:', torch.cuda.is_available(), 'GPU:', torch.cuda.get_device_name(0), 'bnb:', bitsandbytes.__version__)"
if errorlevel 1 exit /b 1
echo === Running pytest ===
"%ROBPY%" -m pytest robcon_v2\tests -v
