from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]   # .../root
PKG_PARENT = REPO_ROOT / "rf-detr-not-so-old"               # .../root/rf-detr
sys.path.insert(0, str(PKG_PARENT))

import rfdetr  # noqa: E402
from rfdetr import RFDETRNano  # noqa: E402

print("rfdetr __file__:", getattr(rfdetr, "__file__", None))  # should be .../root/rf-detr/rfdetr/__init__.py


def main() -> None:
    dataset_dir = REPO_ROOT / "data" / "mini"
    output_dir = REPO_ROOT / "output" / "smoke_train"
    output_dir.mkdir(parents=True, exist_ok=True)

    model = RFDETRNano()
    
    model.train(
        dataset_dir=str(dataset_dir),

        epochs=1,            # just 1 epoch
        batch_size=1,
        grad_accum_steps=1,  # effective batch size 1 instead of 4
        lr=1e-4,
        resolution=320,      # smaller images → less memory

        output_dir=str(output_dir),
        device="cpu",

        # make it cheaper / less weird on CPU
        amp=False,           # no mixed precision on CPU
        sync_bn=False,
        num_workers=0,       # no extra dataloader workers
        multi_scale=False,   # avoid extra resizes & overhead
        run_test=False,      # skip eval to keep it tiny
    )

    print("training finished OK")

if __name__ == "__main__":
    main()
