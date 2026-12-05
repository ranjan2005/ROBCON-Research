@echo off
if not exist robcon_v2_outputs\unique_run mkdir robcon_v2_outputs\unique_run
powershell -NoProfile -Command "Start-Process -FilePath 'cmd.exe' -WorkingDirectory 'C:\Users\Kumar Ranjan Singh\new_mtp' -ArgumentList '/c','robcon_v2\remote_run_unique_all.bat' -RedirectStandardOutput 'C:\Users\Kumar Ranjan Singh\new_mtp\robcon_v2_outputs\unique_run\run.log' -RedirectStandardError 'C:\Users\Kumar Ranjan Singh\new_mtp\robcon_v2_outputs\unique_run\run.err' -WindowStyle Hidden"
echo LAUNCHED_WITH_LOGS
