@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Stellar Studio
if exist "runtime\python.exe" goto bundled
where python >nul 2>nul || goto nopython
python -c "import numpy, PIL" 2>nul || goto nodeps
python studio.py
goto end
:bundled
set "PYTHONHOME="
set "PYTHONPATH="
"runtime\python.exe" -s studio.py
goto end
:nopython
echo [Stellar Studio] runtime\python.exe is missing and no Python was found.
echo Please download the full package again (it includes runtime\).
goto end
:nodeps
echo [Stellar Studio] Your Python lacks numpy / Pillow. Run:  python -m pip install numpy pillow
:end
pause
