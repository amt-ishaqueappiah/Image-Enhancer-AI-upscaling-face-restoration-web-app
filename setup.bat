@echo off
REM One-time setup for Windows.
REM Usage:  double-click this file, or run  setup.bat  in a terminal.

python -c "import sys; raise SystemExit(0 if ((3, 9) <= sys.version_info[:2] <= (3, 13)) else 'ERROR: This project supports Python 3.9 through 3.13. Python 3.14 is not supported yet because numpy<2.0 has no Windows wheel for it.')"
if errorlevel 1 (
    pause
    exit /b 1
)

echo ==^> Creating virtual environment...
python -m venv venv
call venv\Scripts\activate.bat

echo ==^> Upgrading pip...
python -m pip install --upgrade pip

echo ==^> Installing CPU build of PyTorch (no GPU needed)...
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

echo ==^> Installing remaining requirements...
pip install "numpy<2.0" opencv-python "gradio>=4.0" realesrgan gfpgan basicsr facexlib

echo ==^> Applying basicsr compatibility fix...
python fix_basicsr.py

echo.
echo ==^> Setup complete!
echo     Run the app with:
echo         venv\Scripts\activate.bat
echo         python app.py
pause
