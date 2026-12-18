@echo off
setlocal
pushd "%~dp0..\.." || exit /b 1
if not defined SPARIS_ENV set "SPARIS_ENV=D:\learn\conda\miniforge3\envs\sparis"
if not defined VCTOOLS_INIT set "VCTOOLS_INIT=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not defined VSCMD_VER call "%VCTOOLS_INIT%"
if errorlevel 1 exit /b 1
set "PATH=%SPARIS_ENV%;%SPARIS_ENV%\Library\bin;%SPARIS_ENV%\Scripts;%PATH%"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "MPLCONFIGDIR=%CD%\.tmp\mpl"
if exist ".tmp\phase0_deps" set "PYTHONPATH=%CD%\.tmp\phase0_deps;%PYTHONPATH%"
if exist ".tmp\phase0_torch" set "TORCH_HOME=%CD%\.tmp\phase0_torch"
"%SPARIS_ENV%\python.exe" -u %*
set "result=%errorlevel%"
popd
exit /b %result%
