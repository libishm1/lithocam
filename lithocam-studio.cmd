@echo off
rem lithocam studio launcher for Windows. All logic is in python\src\lithocam\launcher.py (docs\PLATFORMS.md).
rem Python: %LITHOCAM_PYTHON%, else python on PATH, else the py launcher (py -3).
rem Usage: lithocam-studio.cmd [--check] [--core DIR] [--offscreen] [studio options...]
rem Set LITHOCAM_NO_PAUSE=1 to skip the pause after an error.
setlocal
title lithocam studio
set "HERE=%~dp0"
if defined PYTHONPATH (set "PYTHONPATH=%HERE%python\src;%PYTHONPATH%") else (set "PYTHONPATH=%HERE%python\src")
if defined LITHOCAM_PYTHON goto :envpy
where python >nul 2>nul && goto :pathpy
where py >nul 2>nul && goto :pylauncher
echo lithocam: no Python found. Install Python 3.9 or newer, or set LITHOCAM_PYTHON to python.exe.
set RC=9
goto :done
:envpy
"%LITHOCAM_PYTHON%" -m lithocam.launcher %*
set RC=%ERRORLEVEL%
goto :done
:pathpy
python -m lithocam.launcher %*
set RC=%ERRORLEVEL%
goto :done
:pylauncher
py -3 -m lithocam.launcher %*
set RC=%ERRORLEVEL%
:done
if not "%RC%"=="0" if not defined LITHOCAM_NO_PAUSE pause
endlocal & exit /b %RC%
