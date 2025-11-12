# detect_image.py
from pathlib import Path
import numpy as np
from PIL import Image
import supervision as sv

# pick a size: RFDETRNano, RFDETRSmall, RFDETRMedium, RFDETRLarge
from rfdetr import RFDETRNano
from rfdetr.util.coco_classes import COCO_CLASSES

abs_path = Path(__file__).parent.parent.resolve()

IMG_IN = abs_path / "data/dog.png"
IMG_OUT = abs_path / "test/rf_detr_out.jpg"

model = RFDETRNano()              # loads COCO-pretrained weights

image = Image.open(IMG_IN).convert("RGB")
detections = model.predict(image, threshold=0.5)

labels = [f"{COCO_CLASSES[c]} {conf:.2f}"
          for c, conf in zip(detections.class_id, detections.confidence)]

annotated = image.copy()
annotated = sv.BoxAnnotator().annotate(annotated, detections)
annotated = sv.LabelAnnotator().annotate(annotated, detections, labels)

# robust save (works whether PIL or numpy)
if isinstance(annotated, np.ndarray):
    Image.fromarray(annotated).save(IMG_OUT)
else:
    annotated.save(IMG_OUT)

print(f"saved → {Path(IMG_OUT).resolve()}")

#import supervision as sv
#annot = sv.CircleAnnotator(radius=18, thickness=2)
#frame = annot.annotate(scene=frame, detections=dets)