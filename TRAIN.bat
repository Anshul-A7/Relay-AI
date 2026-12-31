@echo off
setlocal
cd /d "%~dp0"
title Relay model training
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
if not exist ".venv\Scripts\python.exe" (echo Run START.bat once first, then close it. & goto fail)
if not exist "models\perception\holistic_landmarker.task" (echo Run START.bat once first. & goto fail)
set "PY=.venv\Scripts\python.exe"
where nvidia-smi >nul 2>nul || (echo No NVIDIA driver found. Update your NVIDIA driver, restart, try again. & goto fail)
"%PY%" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" && goto gpuok
echo Installing the GPU version of PyTorch (about 3 GB, one time)...
uv pip install --python "%PY%" --torch-backend=auto --reinstall-package torch torch || goto fail
"%PY%" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || (echo PyTorch still cannot see the GPU. Update the NVIDIA driver. & goto fail)
:gpuok
echo.
echo This downloads about 57 GB from Zenodo (INCLUDE, licence CC BY 4.0), one part at a time.
echo Keep the laptop plugged in. It is safe to stop and run TRAIN.bat again: it continues.
choice /m "Start"
if errorlevel 2 exit /b 0
powercfg /change standby-timeout-ac 0 >nul
powercfg /change hibernate-timeout-ac 0 >nul
echo Sleep on mains power is now off. Re-enable it later in Windows Power settings.
set "attempt=0"
:run
set /a attempt+=1
"%PY%" -m islml auto %* && goto done
if %attempt% GEQ 5 goto fail
echo.
echo Something stopped it. Retrying in 60 seconds (attempt %attempt% of 5)...
timeout /t 60 /nobreak >nul
goto run
:done
echo.
echo DONE. Your model is in models\current. Start the site with START.bat.
pause
exit /b 0
:fail
echo.
echo Training stopped. Copy the last 30 lines above and send them for help. Running again continues.
pause
exit /b 1
