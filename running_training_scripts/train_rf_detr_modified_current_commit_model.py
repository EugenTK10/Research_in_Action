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
from rfdetr import RFDETRNano

print("rfdetr __file__:", getattr(rfdetr, "__file__", None))  

DATASET_DIR = Path.home() / "datasets"
print(DATASET_DIR)
OUTPUT_DIR = REPO_ROOT / "output" / "rf_detr_nano_modified_current_repo_model"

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
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True) # Raises error when enable

        # Helps determinism on some CUDA matmul kernels
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    else:
        # Faster, but slightly less reproducible
        torch.backends.cudnn.benchmark = True

def main() -> None:
    seed = int(os.environ.get("SEED", "42"))
    seed_everything(seed, deterministic=False)  # set True if you want stricter reproducibility

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = RFDETRNano()

    # ---- Force "non-distributed" mode on Slurm CPU nodes ----
    #for k in [
    #    "RANK", "WORLD_SIZE", "LOCAL_RANK", "SLURM_PROCID", "SLURM_LOCALID", "SLURM_NTASKS", "MASTER_ADDR", "MASTER_PORT"]:
    # os.environ.pop(k, None)

    # optional: make it extra obvious there are no GPUs intended
    # os.environ["CUDA_VISIBLE_DEVICES"] = ""
    
    model.train(
        dataset_dir=str(DATASET_DIR),
        output_dir=str(OUTPUT_DIR),

        epochs=3,
        batch_size=4,
        lr=1e-4,
        resolution=320,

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