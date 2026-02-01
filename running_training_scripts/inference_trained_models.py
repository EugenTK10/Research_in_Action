from pathlib import Path
import numpy as np
from PIL import Image
import supervision as sv

from rfdetr import RFDETRMedium
from rfdetr.util.coco_classes import COCO_CLASSES

WEIGHTS_PATH = Path("../slurm_jobs/output/rf_detr_medium_modified/checkpoint_best_total.pth")
INPUT_DIR = Path("input_images_inference_test")
OUTPUT_DIR = Path("output_images_inference_test")
THRESHOLD = 0.5

"""
This script performs inference on images using a trained RF-DETR model. It loads images from the specified input directory,
applies the model to detect objects, annotates the images with bounding boxes and labels, and saves the annotated images to the output directory.
"""

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

model = RFDETRMedium(pretrain_weights=str(WEIGHTS_PATH))   # load your saved weights

box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()

img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

for img_path in sorted(INPUT_DIR.iterdir()):
    if not img_path.is_file() or img_path.suffix.lower() not in img_exts:
        continue

    image = Image.open(img_path).convert("RGB")
    detections = model.predict(image, threshold=THRESHOLD)

    CLASS_NAMES = ["broccoli"]  # put your class names in order: id 0, id 1, ...

    labels = [
        f"{CLASS_NAMES[int(c)]} {conf:.2f}"
        for c, conf in zip(detections.class_id, detections.confidence)
    ]

    annotated = image.copy()
    annotated = box_annotator.annotate(annotated, detections)
    annotated = label_annotator.annotate(annotated, detections, labels)

    out_path = OUTPUT_DIR / img_path.name  # keep same name
    if isinstance(annotated, np.ndarray):
        Image.fromarray(annotated).save(out_path)
    else:
        annotated.save(out_path)

    print(f"saved -> {out_path.resolve()}")
