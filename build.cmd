@echo off
rem ===== OpenCV + MSVC build script (VS Code task backend) =====
rem usage:  build.cmd             -> build main.cpp  -> main.exe
rem         build.cmd scan.cpp    -> build scan.cpp  -> scan.exe
setlocal

set "VCVARS=D:\VisualStudio\code\VC\Auxiliary\Build\vcvars64.bat"
set "OCV=D:\opencv\opencv\build"

set "SRC=%~1"
if not defined SRC set "SRC=main.cpp"
set "NAME=%~n1"
if not defined NAME set "NAME=main"

if not exist "%VCVARS%" (
  echo [ERROR] vcvars64.bat not found: %VCVARS%
  exit /b 1
)
if not exist "%OCV%\include\opencv2\opencv.hpp" (
  echo [ERROR] OpenCV headers not found: %OCV%\include\opencv2\opencv.hpp
  exit /b 1
)

cd /d "%~dp0"
if not exist "%SRC%" (
  echo [ERROR] source not found: %SRC%
  echo         cwd is %CD%
  exit /b 1
)

call "%VCVARS%" >nul
if errorlevel 1 (
  echo [ERROR] vcvars64.bat failed
  exit /b 1
)

if not exist build mkdir build

echo [1/2] compiling %SRC% ...
cl /nologo /std:c++17 /EHsc /MD /O2 /W3 /utf-8 /I"%OCV%\include" "%SRC%" /Fe:"%~dp0%NAME%.exe" /Fo:build\ /link /LIBPATH:"%OCV%\x64\vc16\lib" opencv_world4140.lib
if errorlevel 1 (
  echo [FAILED] compile or link error, see messages above.
  echo          No main function in source causes LNK1561/LNK2019, that is expected.
  exit /b 1
)

echo [2/2] OK: %NAME%.exe
