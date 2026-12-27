@echo off
setlocal
cd /d "%~dp0"
title Relay model training
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
if not exist ".venv\Scripts\python.exe" (echo Run START.bat once first. & goto fail)
set "PY=.venv\Scripts\python.exe"
uv pip install --python "%PY%" -e ".[train]" || goto fail
where nvidia-smi >nul 2>nul
if errorlevel 1 (
  echo No NVIDIA GPU found. Training the base model on a CPU is not practical.
  echo Use ml\notebooks\train_isl.ipynb on Colab or Kaggle instead.
  goto fail
)
uv pip install --python "%PY%" --torch-backend=auto --reinstall-package torch torch || goto fail
echo.
echo This downloads the INCLUDE "Greetings" and "Pronouns" archives from Zenodo.
echo It is more than 5 GB; keep about 20 GB of disk free. Licence: CC BY 4.0.
choice /m "Continue"
if errorlevel 2 exit /b 0
"%PY%" -m islml prepare-include --categories Greetings Pronouns --yes || goto fail
"%PY%" -m islml extract --manifest data\include\manifest.jsonl || goto fail
"%PY%" -m islml train --manifest data\include\manifest.jsonl --batch-size 2 --accumulate 8 || goto fail
"%PY%" -m islml package --checkpoint models\runs\run1\best.pt --manifest data\include\manifest.jsonl || goto fail
echo.
echo Model installed in models\current. Run START.bat again.
pause
exit /b 0
:fail
pause
exit /b 1
