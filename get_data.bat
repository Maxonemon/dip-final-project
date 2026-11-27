@echo off
REM Downloads ~800 images of the Kaggle Helminth dataset into data\raw
cd /d "%~dp0"
pip install -U kaggle
python scripts\get_subset.py 800
pause
