@echo off
echo Installing required Python packages...
python -m pip install -r requirements.txt
echo.
echo Starting Stock Analysis P1...
python main.py
echo.
pause
