@echo off
setlocal
cd /d "%~dp0"
title ISL Interpreter
echo === ISL Interpreter: setup and start ===
echo First run downloads Python and libraries (a few hundred MB). Later runs are quick.
echo.
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
where uv >nul 2>nul || powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
where uv >nul 2>nul || (echo Could not install uv. See https://docs.astral.sh/uv/ & goto fail)
if not exist ".venv\Scripts\python.exe" uv venv --python 3.12 .venv || goto fail
rem Install on first run or when the lock file changes, so a GPU build of torch is not replaced.
fc /b requirements.lock ".venv\installed.lock" >nul 2>nul && goto ready
uv pip install --python ".venv\Scripts\python.exe" -c requirements.lock -e . || goto fail
copy /y requirements.lock ".venv\installed.lock" >nul
:ready
".venv\Scripts\python.exe" scripts\setup.py || goto fail
echo.
echo Starting. Your browser opens at http://localhost:8000 when ready.
echo Keep this window open. Press Ctrl+C to stop.
".venv\Scripts\python.exe" -m islserver --open || goto fail
exit /b 0
:fail
echo.
echo Something failed. The message above says why.
pause
exit /b 1
