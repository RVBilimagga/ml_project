@echo off
rem Run the defect detector on 5 random test images (images the model never trained on).
rem Usage: rishith.bat [number of images]     e.g. rishith.bat 10
cd /d "%~dp0"
set N=%~1
if "%N%"=="" set N=5
for /f "delims=" %%i in ('python -c "import random; ids=open('data/raw/VOC_PCB/ImageSets/Main/test.txt').read().split(); print(' '.join('data/raw/VOC_PCB/JPEGImages/%%s.jpg' %% i for i in random.sample(ids, %N%)))"') do set IMGS=%%i
if "%IMGS%"=="" (echo Could not read data\raw\VOC_PCB\ImageSets\Main\test.txt & exit /b 1)
python torch_fpn\predict.py %IMGS%
