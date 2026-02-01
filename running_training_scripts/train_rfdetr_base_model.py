from pathlib import Path
import sys
import os
import random

import numpy as np
import torch

import rfdetr
print("rfdetr loaded from:", rfdetr.__file__)

from rfdetr import RFDETRMedium

DATASET_DIR = Path.home() / "datasets"          
print(DATASET_DIR)
OUTPUT_DIR  = Path("output") / "rfdetr_train_medium_base"   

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

def main():
    seed = int(os.environ.get("SEED", "42"))
    seed_everything(seed, deterministic=False)  # set True if you want stricter reproducibility

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = RFDETRMedium()

    model.train(
        dataset_dir=str(DATASET_DIR),
        output_dir=str(OUTPUT_DIR),

        epochs=30,
        batch_size=5,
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
