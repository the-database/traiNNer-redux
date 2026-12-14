@echo off
setlocal
rem Work in this script's folder, wherever it is started from.
cd /d "%~dp0"

where python >nul 2>&1
if errorlevel 1 (
    echo Python was not found. Install Python 3.12, 3.13, or 3.14 ^(3.14 recommended^) and make sure it is on PATH, then try again.
    goto :failed
)

python -c "import sys; sys.exit(0 if (3, 12) <= sys.version_info[:2] <= (3, 14) else 1)"
if errorlevel 1 (
    echo Python 3.12, 3.13, or 3.14 is required ^(3.14 recommended^). Found:
    python --version
    goto :failed
)
for /f "delims=" %%v in ('python --version') do echo Using %%v

python -m venv venv
if errorlevel 1 goto :failed
call venv\Scripts\activate
if errorlevel 1 goto :failed

echo Installing PyTorch for NVIDIA GPUs ^(CUDA 13.2^).
echo For CPU only, see the note printed at the end.
pip install -U torch torchvision --index-url https://download.pytorch.org/whl/cu132
if errorlevel 1 goto :failed
rem Editable install: the venv uses the code in this folder, so git pull updates
rem it without reinstalling. Earlier versions of this script ran pip install .,
rem which left these folders here; Python can read the stale copy's metadata
rem instead of the editable one.
if exist build rmdir /s /q build
if exist traiNNer_redux.egg-info rmdir /s /q traiNNer_redux.egg-info
pip install -e .
if errorlevel 1 goto :failed

echo.
echo traiNNer-redux dependencies installed successfully!
echo.
echo This installed PyTorch built for NVIDIA GPUs ^(CUDA 13.2^). For a CPU-only
echo install, replace it with the build for your hardware:
echo   venv\Scripts\activate
echo   pip uninstall -y torch torchvision
echo   then run the pip install command from https://pytorch.org/get-started/locally/
pause
exit /b 0

:failed
echo.
echo Installation failed. See the error above.
pause
exit /b 1
