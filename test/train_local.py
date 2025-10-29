from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]         # .../root
PKG_PARENT = REPO_ROOT / "rf-detr"                        # .../root/rfdetr  (parent of the real package)
sys.path.insert(0, str(PKG_PARENT))

import rfdetr
print("rfdetr __file__:", getattr(rfdetr, "__file__", None))  # should now point to .../root/rfdetr/rfdetr/__init__.py

# if your package __init__.py re-exports the classes, this works:
from rfdetr import RFDETRNano
from rfdetr.util.coco_classes import COCO_CLASSES

abs_path = Path(__file__).parent.parent.resolve()

folder_path = abs_path / "data/mini"

model = RFDETRNano()

model.train(
    dataset_dir=str(folder_path),   # or folder_path.as_posix()
    epochs=1,
    batch_size=1,
    grad_accum_steps=1,
    lr=1e-4,
    resolution=448,                 # ok; divisible by 56
    output_dir="output/overfit_one",
    early_stopping=False,
    device="cpu",     # explicit
    amp=False,        # avoids GradScaler warning on CPU
    sync_bn=False,    # no BN syncing on single-process CPU
 #   checkpoint_interval=1,
    run_test=False
)

