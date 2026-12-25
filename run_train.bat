@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python train.py --epochs 8 --batch-size 8
pause
