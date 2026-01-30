#!/bin/bash
set -euo pipefail

# Always run from the project root (folder containing requirements.txt)
cd "$(dirname "$0")"

module purge
module load Python/3.10.4-GCCcore-11.3.0
module load CUDA/11.8.0

# Start clean (optional)
#rm -rf venv_rf_detr

# Create + activate venv
python -m venv venv_rf_detr_1
source venv_rf_detr_1/bin/activate

# Make absolutely sure we're using the venv python/pip
python -V
which python
python -m pip install --upgrade pip setuptools wheel

# Install PyTorch CUDA 11.8 wheels
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install remaining requirements
python -m pip install -r requirements.txt

echo
echo "Venv setup complete."
echo "To use it in a NEW shell, run:"
echo "  module purge"
echo "  module load Python/3.10.4-GCCcore-11.3.0"
echo "  module load CUDA/11.8.0"
echo "  source venv_rf_detr/bin/activate"
