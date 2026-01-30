import json
import math
import sys
from pathlib import Path
from datetime import datetime

"""
Script used to parse the LabelMe annotations to COCO JSON
"""

try:
    from PIL import Image
except ImportError:
    Image = None

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def polygon_area(points):
    """Shoelace formula. points: list[(x,y)] (not necessarily closed)."""
    if len(points) < 3:
        return 0.0
    area = 0.0
    n = len(points)
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0

def circle_to_coco(cx, cy, px, py, img_w, img_h, nseg=24):
    r = math.hypot(px - cx, py - cy)
    if r <= 0:
        return None

    # unclipped box
    x0 = cx - r
    y0 = cy - r
    x1 = cx + r
    y1 = cy + r

    # clip to image bounds
    x0c = clamp(x0, 0.0, float(img_w))
    y0c = clamp(y0, 0.0, float(img_h))
    x1c = clamp(x1, 0.0, float(img_w))
    y1c = clamp(y1, 0.0, float(img_h))

    w = max(0.0, x1c - x0c)
    h = max(0.0, y1c - y0c)
    if w == 0.0 or h == 0.0:
        return None

    bbox = [x0c, y0c, w, h]

    # segmentation: approximate circle with polygon
    seg = []
    for i in range(nseg):
        t = 2.0 * math.pi * (i / nseg)
        x = cx + r * math.cos(t)
        y = cy + r * math.sin(t)
        # COCO seg points can be outside bounds, but clipping is safer
        x = clamp(x, 0.0, float(img_w))
        y = clamp(y, 0.0, float(img_h))
        seg.extend([x, y])

    area = math.pi * r * r  # reasonable for circles
    return bbox, [seg], area

def rectangle_to_coco(p1, p2, img_w, img_h):
    x0, y0 = p1
    x1, y1 = p2
    x_min = clamp(min(x0, x1), 0.0, float(img_w))
    y_min = clamp(min(y0, y1), 0.0, float(img_h))
    x_max = clamp(max(x0, x1), 0.0, float(img_w))
    y_max = clamp(max(y0, y1), 0.0, float(img_h))
    w = max(0.0, x_max - x_min)
    h = max(0.0, y_max - y_min)
    if w == 0.0 or h == 0.0:
        return None
    bbox = [x_min, y_min, w, h]
    seg = [[x_min, y_min, x_max, y_min, x_max, y_max, x_min, y_max]]
    area = w * h
    return bbox, seg, area

def polygon_to_coco(points, img_w, img_h):
    if len(points) < 3:
        return None
    pts = [(clamp(x, 0.0, float(img_w)), clamp(y, 0.0, float(img_h))) for x, y in points]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    w = max(0.0, x_max - x_min)
    h = max(0.0, y_max - y_min)
    if w == 0.0 or h == 0.0:
        return None
    bbox = [x_min, y_min, w, h]
    seg = [[v for xy in pts for v in xy]]
    area = polygon_area(pts)
    return bbox, seg, area

def get_image_size(labelme_obj, train_dir: Path):
    w = labelme_obj.get("imageWidth")
    h = labelme_obj.get("imageHeight")
    if isinstance(w, int) and isinstance(h, int) and w > 0 and h > 0:
        return w, h

    # fallback: try to read the image
    image_path = labelme_obj.get("imagePath")
    if image_path:
        img_file = train_dir / Path(image_path).name
        if img_file.exists() and Image is not None:
            with Image.open(img_file) as im:
                return im.size[0], im.size[1]

    raise ValueError("Missing imageWidth/imageHeight and could not read image size (install Pillow).")


def main():
    train_dir = Path("train").resolve()
    if not train_dir.exists():
        raise FileNotFoundError(f"Train folder not found: {train_dir}")

    out_path = train_dir / "_annotations.coco.json"

    # Collect LabelMe jsons (exclude the output file if rerunning)
    json_files = sorted(
        p for p in train_dir.glob("*.json")
        if p.name != out_path.name
    )

    if not json_files:
        print(f"No .json files found in {train_dir}", file=sys.stderr)
        sys.exit(1)

    # First pass: gather all labels
    labels = set()
    for jf in json_files:
        try:
            obj = json.loads(jf.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[WARN] Failed to read {jf.name}: {e}", file=sys.stderr)
            continue
        for sh in obj.get("shapes", []):
            lab = sh.get("label")
            if isinstance(lab, str) and lab.strip():
                labels.add(lab.strip())

    if not labels:
        print("No labels found in shapes. Nothing to convert.", file=sys.stderr)
        sys.exit(1)

    label2cat = {lab: i + 1 for i, lab in enumerate(sorted(labels))}
    categories = [{"id": cid, "name": lab, "supercategory": ""} for lab, cid in label2cat.items()]

    coco = {
        "info": {
            "description": "Converted from LabelMe to COCO",
            "version": "1.0",
            "year": datetime.utcnow().year,
            "date_created": datetime.utcnow().isoformat() + "Z",
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": categories,
    }

    image_id = 1
    ann_id = 1
    skipped = 0

    for jf in json_files:
        try:
            obj = json.loads(jf.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[WARN] Failed to parse {jf.name}: {e}", file=sys.stderr)
            skipped += 1
            continue

        # image file name
        image_path = obj.get("imagePath")
        if isinstance(image_path, str) and image_path.strip():
            file_name = Path(image_path).name
        else:
            # fallback: assume same stem as json with .png
            file_name = jf.with_suffix(".png").name

        try:
            img_w, img_h = get_image_size(obj, train_dir)
        except Exception as e:
            print(f"[WARN] {jf.name}: {e}", file=sys.stderr)
            skipped += 1
            continue

        coco["images"].append({
            "id": image_id,
            "file_name": file_name,
            "width": img_w,
            "height": img_h,
        })

        shapes = obj.get("shapes", [])
        if not isinstance(shapes, list):
            shapes = []

        for sh in shapes:
            label = sh.get("label")
            if not isinstance(label, str) or label.strip() not in label2cat:
                continue
            cat_id = label2cat[label.strip()]

            stype = sh.get("shape_type") or "polygon"
            pts = sh.get("points", [])
            if not isinstance(pts, list):
                continue

            converted = None

            try:
                if stype == "circle":
                    # LabelMe circle: points[0] = center, points[1] = point on circumference
                    if len(pts) < 2:
                        continue
                    (cx, cy) = pts[0]
                    (px, py) = pts[1]
                    converted = circle_to_coco(cx, cy, px, py, img_w, img_h)

                elif stype == "rectangle":
                    if len(pts) < 2:
                        continue
                    converted = rectangle_to_coco(pts[0], pts[1], img_w, img_h)

                else:
                    # polygon (and everything else): treat as polygon
                    # labelme can store polygon points already
                    converted = polygon_to_coco(pts, img_w, img_h)

            except Exception as e:
                print(f"[WARN] {jf.name}: failed converting a shape ({stype}): {e}", file=sys.stderr)
                continue

            if converted is None:
                continue

            bbox, segmentation, area = converted

            coco["annotations"].append({
                "id": ann_id,
                "image_id": image_id,
                "category_id": cat_id,
                "bbox": [float(x) for x in bbox],           # [x,y,width,height]
                "area": float(area),
                "segmentation": segmentation,               # list of polygons
                "iscrowd": 0,
            })
            ann_id += 1

        image_id += 1

    out_path.write_text(json.dumps(coco, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}")
    print(f"Images: {len(coco['images'])}  Annotations: {len(coco['annotations'])}  Skipped JSONs: {skipped}")


if __name__ == "__main__":
    main()
