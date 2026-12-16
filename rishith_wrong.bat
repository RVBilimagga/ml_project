@echo off
rem Show test images where the model got something wrong (a false alarm or a missed defect).
rem Usage: rishith_wrong.bat [number of images | all]     e.g. rishith_wrong.bat 10
cd /d "%~dp0"
set N=%~1
if "%N%"=="" set N=5
set IMGS=
for /f "delims=" %%i in ('python torch_fpn\wrong_cases.py %N%') do set IMGS=%%i
if "%IMGS%"=="" (echo Could not list wrong cases. Run: python torch_fpn\analyze.py & exit /b 1)
python torch_fpn\predict.py %IMGS%
