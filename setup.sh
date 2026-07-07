#!/usr/bin/env bash
# One-time setup for Mac / Linux.
# Usage:  bash setup.sh
set -e

python3 -c 'import sys; raise SystemExit(0 if ((3, 9) <= sys.version_info[:2] <= (3, 13)) else "ERROR: This project supports Python 3.9 through 3.13. Python 3.14 is not supported yet because numpy<2.0 is required.")'

echo "==> Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

echo "==> Upgrading pip..."
pip install --upgrade pip

echo "==> Installing CPU build of PyTorch (no GPU needed)..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

echo "==> Installing remaining requirements..."
pip install "numpy<2.0" opencv-python "gradio>=4.0" realesrgan gfpgan basicsr facexlib

echo "==> Applying basicsr compatibility fix (torchvision moved an import)..."
python fix_basicsr.py || true

echo ""
echo "==> Setup complete!"
echo "    Run the app with:"
echo "        source venv/bin/activate"
echo "        python app.py"
