@echo off
setlocal
cd /d "%~dp0"
title NewsSense AI

echo.
echo  ===== NewsSense AI =====
echo.

REM ---------- 1. Python environment, created once in the .venv folder ----------
if exist ".venv\Scripts\python.exe" goto have_venv
echo Creating a Python environment. This happens only on the first run.
set "PYCMD="
for %%V in (3.12 3.11 3.10) do (
  if not defined PYCMD (
    py -%%V -c "import sys" >nul 2>&1 && set "PYCMD=py -%%V"
  )
)
if not defined PYCMD (
  python -c "import sys; sys.exit(0 if (3,9) <= sys.version_info[:2] <= (3,12) else 1)" >nul 2>&1 && set "PYCMD=python"
)
if not defined PYCMD (
  echo.
  echo Python 3.10, 3.11 or 3.12 was not found.
  echo Install Python 3.12 from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
  echo Then double-click RUN_ME.bat again.
  pause
  exit /b 1
)
%PYCMD% -m venv .venv
if errorlevel 1 (
  echo Could not create the Python environment.
  pause
  exit /b 1
)

:have_venv
set "PY=.venv\Scripts\python.exe"

REM ---------- 2. Libraries, installed once ----------
if exist ".venv\installed.txt" goto have_packages
echo.
echo Installing libraries. This needs internet and takes a few minutes, only on the first run.
"%PY%" -m pip install --upgrade pip >nul
"%PY%" -m pip install fastapi uvicorn pydantic numpy pandas scipy scikit-learn joblib kagglehub
if errorlevel 1 (
  echo.
  echo Installing the libraries failed. Check your internet connection and run RUN_ME.bat again.
  pause
  exit /b 1
)
"%PY%" -m pip install fasttext-wheel
if errorlevel 1 echo fastText could not be installed. The app will run without the fastText model.
"%PY%" -m pip install spacy
if errorlevel 1 (
  echo spaCy could not be installed. Story insights will use a simpler rule for names.
) else (
  "%PY%" -m spacy download en_core_web_sm
)
echo done> ".venv\installed.txt"

:have_packages

REM ---------- 3. Train the models once ----------
if exist "artifacts\results\metrics.json" goto have_models
if exist "artifacts\data\train.csv" goto train
echo.
echo The AG News data is missing. Trying to download it from Kaggle...
:train
echo.
echo Training the models. This happens only on the first run and takes about 5 minutes.
"%PY%" scripts\train.py
if errorlevel 1 (
  echo.
  echo Training stopped. If the data could not be downloaded, put train.csv and test.csv
  echo from Kaggle into the folder  artifacts\data  and double-click RUN_ME.bat again.
  pause
  exit /b 1
)

:have_models

REM ---------- 4. BERT support, only if BERT files from Colab are present ----------
if not exist "artifacts\models\bert\config.json" goto start_app
"%PY%" -c "import torch, transformers" >nul 2>&1
if errorlevel 1 (
  echo.
  echo BERT files found. Installing PyTorch so the website can use BERT. This happens once.
  "%PY%" -m pip install torch transformers
)
"%PY%" -c "import json,sys; m=json.load(open('artifacts/results/metrics.json')); sys.exit(0 if 'BERT' in m.get('families',{}) else 1)" >nul 2>&1
if errorlevel 1 (
  echo Adding BERT to the comparison...
  "%PY%" scripts\train.py --finalize-only
)

:start_app

REM ---------- 5. Start the website ----------
echo.
echo Starting NewsSense AI. The website opens in your browser in a few seconds.
echo Keep this window open while you use it. Close it, or press Ctrl + C, to stop.
echo.
start "" cmd /c "timeout /t 8 >nul & start http://localhost:8000"
"%PY%" -m uvicorn app.main:app --port 8000
pause
