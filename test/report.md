python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip

# Force CPU-only PyTorch + torchvision
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision

# Now install your repo (and let it reuse the CPU torch you just pinned)
PIP_NO_CACHE_DIR=1 pip install -e .

# If you also need “supervision pillow requests”
pip install supervision pillow requests