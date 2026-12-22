@echo off
rem Sets up (first time) and starts the color model on this PC. Everything stays inside this folder.
setlocal
cd /d "%~dp0"
title Frame Tint: colors from this PC
set "UV_VERSION=0.14.0"
set "UV_HASH=4599e5fcab7f4eb1c1524c2ead0a95f825971b5d32015cdc22477193b4b7e27f"
set "FT_UV=%CD%\tools\uv.exe"
set "UV_PYTHON_INSTALL_DIR=%CD%\tools\python"
set "UV_CACHE_DIR=%CD%\tools\cache"

if exist "%FT_UV%" goto start
echo Getting a small helper program (uv), which brings its own Python...
if not exist tools mkdir tools
curl.exe -fL --retry 3 -o tools\uv.zip https://github.com/astral-sh/uv/releases/download/%UV_VERSION%/uv-x86_64-pc-windows-msvc.zip
if errorlevel 1 goto failed
certutil -hashfile tools\uv.zip SHA256 | findstr /i "%UV_HASH%" >nul
if errorlevel 1 (
  echo PROBLEM: the download is damaged.
  goto failed
)
tar.exe -xf tools\uv.zip -C tools
if errorlevel 1 goto failed

:start
"%FT_UV%" run --no-project --python 3.12 setup_and_start.py
if errorlevel 1 goto failed
goto end

:failed
echo.
echo It did not work. Please copy the text above and show it to Claude.

:end
echo.
pause
