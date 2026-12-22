@echo off
rem Installs this Frame Tint on the headset over the network, set to use this PC's colors.
setlocal
cd /d "%~dp0"
title Frame Tint: install on the Steam Frame
set "UV_PYTHON_INSTALL_DIR=%CD%\tools\python"
set "UV_CACHE_DIR=%CD%\tools\cache"

if exist tools\uv.exe goto start
echo Please start 1-start-pc-colors.bat first and leave it running.
goto end

:start
tools\uv.exe run --no-project --python 3.12 install_on_frame.py
if errorlevel 1 (
  echo.
  echo It did not work. Please copy the text above and show it to Claude.
)

:end
echo.
pause
