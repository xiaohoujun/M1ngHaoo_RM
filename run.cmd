@echo off
rem ===== Run: add OpenCV DLL dir to PATH, then run the exe =====
rem usage:  run.cmd          -> run main.exe
rem         run.cmd scan     -> run scan.exe
setlocal
set "OCV=D:\opencv\opencv\build"
set "EXE=%~1"
if not defined EXE set "EXE=main"
if /i "%~x1"==".exe" set "EXE=%~n1"
set "PATH=%OCV%\x64\vc16\bin;%PATH%"
cd /d "%~dp0"
if not exist "%EXE%.exe" (
  echo [ERROR] %EXE%.exe not found - compile first.
  exit /b 1
)
"%EXE%.exe" %*
