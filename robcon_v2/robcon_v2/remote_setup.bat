@echo off
setlocal
set "CONDABAT=C:\Users\Kumar Ranjan Singh\miniconda3\condabin\conda.bat"
echo === Checking git and system RAM ===
where git 2>nul
powershell -NoProfile -Command "[math]::Round(([System.GC]::GetGCMemoryInfo().TotalAvailableMemoryBytes)/1GB,1)"
echo === Accepting Conda ToS ===
call "%CONDABAT%" tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
call "%CONDABAT%" tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
call "%CONDABAT%" tos accept --override-channels --channel https://repo.anaconda.com/pkgs/msys2
echo === Creating robcon Python 3.11 env ===
if not exist "C:\Users\Kumar Ranjan Singh\miniconda3\envs\robcon\python.exe" (
    call "%CONDABAT%" create -n robcon python=3.11 -y
) else (
    echo robcon env already exists.
)
