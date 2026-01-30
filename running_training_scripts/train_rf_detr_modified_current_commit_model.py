from pathlib import Path
import sys
import os
import random

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]   # .../root
PKG_PARENT = REPO_ROOT / "rf-detr"               # .../root/rf-detr
sys.path.insert(0, str(PKG_PARENT))

import rfdetr 
from rfdetr import RFDETRMedium

print("rfdetr __file__:", getattr(rfdetr, "__file__", None))  # should be .../root/rf-detr/rfdetr/__init__.py

DATASET_DIR = Path.home() / "datasets"   # <-- change this
print(DATASET_DIR)
OUTPUT_DIR = REPO_ROOT / "output" / "rf_detr_medium_modified_current_repo_model"

# Option B: allow overriding from Slurm env var
#DATASET_DIR = Path(os.environ.get("RFDETR_DATASET_DIR", str(DATASET_DIR)))

def seed_everything(seed: int = 42, deterministic: bool = False) -> None:
    # Basic seeds
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Repro options (note: can slow down and still not guarantee perfect determinism on all ops)
    if deterministic:
        # cuDNN / torch determinism
        torch.backends.cudnn.deterministic = True
        #torch.backends.cudnn.benchmark = False
        #torch.use_deterministic_algorithms(True)

        # Helps determinism on some CUDA matmul kernels
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    else:
        # Faster, but slightly less reproducible
        torch.backends.cudnn.benchmark = True

def main() -> None:
    seed = int(os.environ.get("SEED", "42"))
    seed_everything(seed, deterministic=False)  # set True if you want stricter reproducibility

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = RFDETRMedium()
    
    model.train(
        dataset_dir=str(DATASET_DIR),
        output_dir=str(OUTPUT_DIR),

        epochs=1,
        batch_size=4,
        lr=1e-4,
        resolution=640,

        device="cuda",
        amp=True,
        sync_bn=False,
        num_workers=8,
        multi_scale=False,   
        fp16_eval=False,
        run_test=True
    )

    print("done")

if __name__ == "__main__":
    main()