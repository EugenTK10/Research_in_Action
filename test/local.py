from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]         # .../root
PKG_PARENT = REPO_ROOT / "rfdetr"                        # .../root/rfdetr  (parent of the real package)
sys.path.insert(0, str(PKG_PARENT))

import rfdetr
print("rfdetr __file__:", getattr(rfdetr, "__file__", None))  # should now point to .../root/rfdetr/rfdetr/__init__.py

# if your package __init__.py re-exports the classes, this works:
from rfdetr import RFDETRNano
from rfdetr.util.coco_classes import COCO_CLASSES

import numpy as np
from PIL import Image
import supervision as sv


abs_path = Path(__file__).parent.parent.resolve()

IMG_IN = abs_path / "data/dog.png"
IMG_OUT = abs_path / "test/rf_detr_out.jpg"
IMG_OUT.parent.mkdir(parents=True, exist_ok=True)  # ensure /test exists

def main():
    model = RFDETRNano()  # uses your local rfdetr code
    image = Image.open(IMG_IN).convert("RGB")
    detections = model.predict(image, threshold=0.5)

    labels = [f"{COCO_CLASSES[c]} {conf:.2f}"
              for c, conf in zip(detections.class_id, detections.confidence)]

    annotated = image.copy()
    annotated = sv.BoxAnnotator().annotate(annotated, detections)
    annotated = sv.LabelAnnotator().annotate(annotated, detections, labels)

    if isinstance(annotated, np.ndarray):
        Image.fromarray(annotated).save(IMG_OUT)
    else:
        annotated.save(IMG_OUT)

    print(f"saved → {IMG_OUT.resolve()}")

if __name__ == "__main__":
    main()
