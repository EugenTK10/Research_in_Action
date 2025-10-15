#!/usr/bin/env python3
"""
RF-DETR smoke test (variant-aware):
- Fetches a random image
- Runs RF-DETR (nano/base/etc.)
- Draws boxes & labels
- Saves an annotated image

Examples:
  # Use nano with default weights (repo decides where to pull from)
  python scripts/smoke_test_rfdetr.py --variant nano

  # Force a specific checkpoint
  python scripts/smoke_test_rfdetr.py --variant nano --weights weights/rfdetr_nano.pt
"""

import io
import argparse
import requests
from PIL import Image

# If you don't install with `-e`, uncomment the next two lines to force local import:
# import sys, os
# sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import supervision as sv

# Try several import patterns so this works across minor API changes.
def load_model(variant: str, threshold: float, weights_path: str | None):
    """
    Attempts, in order:
      1) RFDETR{Variant} class (e.g., RFDETRNano)
      2) RFDETRBase(variant=...)
      3) get_model("rfdetr-{variant}")
      4) RFDETRBase().load(weights_path)
    """
    # 1) Try explicit class (e.g., RFDETRNano)
    try:
        mod = __import__("rfdetr", fromlist=[f"RFDETR{variant.capitalize()}"])
        klass = getattr(mod, f"RFDETR{variant.capitalize()}")
        model = klass()
        if weights_path and hasattr(model, "load"):
            model.load(weights_path)
        return model, "explicit-class"
    except Exception:
        pass

    # 2) Try base+variant
    try:
        from rfdetr import RFDETRBase
        model = RFDETRBase(variant=variant)  # many repos support this
        if weights_path and hasattr(model, "load"):
            model.load(weights_path)
        return model, "base+variant"
    except Exception:
        pass

    # 3) Try factory (e.g., get_model("rfdetr-nano"))
    try:
        from rfdetr import get_model
        name = f"rfdetr-{variant}"
        model = get_model(name)
        if weights_path and hasattr(model, "load"):
            model.load(weights_path)
        return model, "factory"
    except Exception:
        pass

    # 4) Last resort: plain base + manual weights
    from rfdetr import RFDETRBase
    model = RFDETRBase()
    if weights_path and hasattr(model, "load"):
        model.load(weights_path)
        return model, "base+manual-weights"
    raise RuntimeError(
        "Could not construct RF-DETR model via known APIs. "
        "Check the repo's current init/factory signature."
    )

def fetch_random_image(width=768, height=512) -> Image.Image:
    url = f"https://picsum.photos/{width}/{height}"
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    return Image.open(io.BytesIO(resp.content)).convert("RGB")

def main(args):
    model, path = load_model(args.variant, args.threshold, args.weights)
    # Optional: some repos expose an optimization pass
    if args.optimize and hasattr(model, "optimize_for_inference"):
        model.optimize_for_inference()

    image = fetch_random_image(args.w, args.h)

    # Most repos expose predict(image, threshold=...)
    if not hasattr(model, "predict"):
        raise AttributeError("Model has no .predict(image, threshold=...) method.")

    detections = model.predict(image, threshold=args.threshold)

    # Fallback labels if class list unavailable
    try:
        from rfdetr.util.coco_classes import COCO_CLASSES
        labels = [
            f"{COCO_CLASSES[cid]} {conf:.2f}"
            for cid, conf in zip(detections.class_id, detections.confidence)
        ]
    except Exception:
        labels = [f"id{cid} {conf:.2f}" for cid, conf in zip(detections.class_id, detections.confidence)]

    annotated = image.copy()
    annotated = sv.BoxAnnotator().annotate(annotated, detections)
    annotated = sv.LabelAnnotator().annotate(annotated, detections, labels)

    annotated.save(args.out)
    print(f"[ok] {path}: wrote {args.out} | {len(detections)} detections")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="nano", help="model size (nano, base, large, ...)")
    ap.add_argument("--weights", default=None, help="optional checkpoint path")
    ap.add_argument("--out", default="smoke_out.jpg", help="output image path")
    ap.add_argument("--threshold", type=float, default=0.5, help="score threshold")
    ap.add_argument("--optimize", action="store_true", help="enable inference optimizations")
    ap.add_argument("--w", type=int, default=768, help="random image width")
    ap.add_argument("--h", type=int, default=512, help="random image height")
    main(ap.parse_args())
