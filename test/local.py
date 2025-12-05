from pathlib import Path
import sys
import numpy as np
from PIL import Image
import supervision as sv

# paths
REPO_ROOT = Path(__file__).resolve().parents[1]   # .../root
PKG_PARENT = REPO_ROOT / "rf-detr"               # .../root/rf-detr
sys.path.insert(0, str(PKG_PARENT))

import rfdetr
from rfdetr import RFDETRNano
from rfdetr.util.coco_classes import COCO_CLASSES

print("rfdetr __file__:", getattr(rfdetr, "__file__", None))

IMG_IN = REPO_ROOT / "data" / "testing"

# your existing stuff
data_images = [ "image_1.png", "image_2.png", "image_3.png", "image_4.png", "image_5.png" ]

# Base repo root assumed already defined
# REPO_ROOT = Path(...)

# Directory to store all outputs
IMG_OUT_DIR = REPO_ROOT / "test" / "rf_detr_out"
IMG_OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    model = RFDETRNano()

    for img_name in data_images:
        # Build full input path (adjust if your images live somewhere else)
        img_in_path = IMG_IN / img_name

        # Load + predict
        image = Image.open(img_in_path).convert("RGB")
        detections = model.predict(image, threshold=0.5)

        labels = [
            f"{COCO_CLASSES[c]} {conf:.2f}"
            for c, conf in zip(detections.class_id, detections.confidence)
        ]

        # Annotate
        annotated = image.copy()
        annotated = sv.BoxAnnotator().annotate(annotated, detections)
        annotated = sv.LabelAnnotator().annotate(annotated, detections, labels)

        # Build output filename: same stem + "_rf_detr_out.jpg"
        out_path = IMG_OUT_DIR / f"{Path(img_name).stem}_rf_detr_out.jpg"

        # Save
        if isinstance(annotated, np.ndarray):
            Image.fromarray(annotated).save(out_path)
        else:
            annotated.save(out_path)

        print(f"saved → {out_path.resolve()}")


if __name__ == "__main__":
    main()