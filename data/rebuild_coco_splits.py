import json
import argparse
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".gif"}

"""
Script used to rebuild the annotations files after deleting the duplicate images from the train/val/test folders
"""

def scan_split_keys(root: Path, split_dirname: str, recursive: bool, ignore_ext: bool) -> set[str]:
    base = root / split_dirname
    if not base.is_dir():
        raise FileNotFoundError(f"Missing folder: {base}")

    pattern = "**/*" if recursive else "*"
    keys = set()
    for p in base.glob(pattern):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            keys.add(p.stem if ignore_ext else p.name)
    return keys

def load_json(p: Path) -> dict:
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)

def save_json(p: Path, obj: dict):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2), encoding="utf-8")

def fix_split(coco: dict, existing_keys: set[str], ignore_ext: bool) -> dict:
    images = coco.get("images", [])
    anns = coco.get("annotations", [])
    categories = coco.get("categories", [])
    info = coco.get("info", None)
    licenses = coco.get("licenses", None)

    # Keep images that still exist in the folder
    kept_images = []
    oldid_to_newid = {}
    new_img_id = 1

    for img in sorted(images, key=lambda x: x.get("id", 0)):
        fn = img.get("file_name", "")
        k = (Path(fn).stem if ignore_ext else Path(fn).name)
        if k in existing_keys:
            new_img = dict(img)
            oldid_to_newid[img["id"]] = new_img_id
            new_img["id"] = new_img_id
            # leave file_name as-is (your format is already basename)
            kept_images.append(new_img)
            new_img_id += 1

    kept_old_ids = set(oldid_to_newid.keys())

    # Keep annotations that belong to kept images, remap ids
    kept_anns = []
    new_ann_id = 1
    for ann in sorted(anns, key=lambda x: x.get("id", 0)):
        oid = ann.get("image_id")
        if oid in kept_old_ids:
            new_ann = dict(ann)
            new_ann["image_id"] = oldid_to_newid[oid]
            new_ann["id"] = new_ann_id
            kept_anns.append(new_ann)
            new_ann_id += 1

    out = {"images": kept_images, "annotations": kept_anns, "categories": categories}
    if info is not None:
        out["info"] = info
    if licenses is not None:
        out["licenses"] = licenses
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Dataset root containing train/ val(or valid)/ test/")
    ap.add_argument("--train-json", required=True, help="Path to old train COCO json")
    ap.add_argument("--val-json", required=True, help="Path to old val/valid COCO json")
    ap.add_argument("--test-json", required=True, help="Path to old test COCO json")
    ap.add_argument("--val-dir", default="valid", help="Folder name for validation split: val or valid")
    ap.add_argument("--outdir", required=True, help="Output directory for fixed jsons")
    ap.add_argument("--ignore-ext", action="store_true",
                    help="Match by stem (img1.jpg == img1.png). Default matches full filename.")
    ap.add_argument("--no-recursive", action="store_true", help="Do not scan subfolders inside splits")
    args = ap.parse_args()

    root = Path(args.root).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    recursive = not args.no_recursive

    # Scan current filenames in each split folder
    train_keys = scan_split_keys(root, "train", recursive, args.ignore_ext)
    val_keys   = scan_split_keys(root, args.val_dir, recursive, args.ignore_ext)
    test_keys  = scan_split_keys(root, "test", recursive, args.ignore_ext)

    # Load old split jsons
    train_coco = load_json(Path(args.train_json))
    val_coco   = load_json(Path(args.val_json))
    test_coco  = load_json(Path(args.test_json))

    # Fix them
    train_fixed = fix_split(train_coco, train_keys, args.ignore_ext)
    val_fixed   = fix_split(val_coco,   val_keys,   args.ignore_ext)
    test_fixed  = fix_split(test_coco,  test_keys,  args.ignore_ext)

    # Write
    save_json(outdir / "train.json", train_fixed)
    save_json(outdir / "val.json",   val_fixed)
    save_json(outdir / "test.json",  test_fixed)

    print("Wrote fixed COCO JSONs:")
    print(f"  train: {outdir/'train.json'} (images={len(train_fixed['images'])}, anns={len(train_fixed['annotations'])})")
    print(f"  val:   {outdir/'val.json'} (images={len(val_fixed['images'])}, anns={len(val_fixed['annotations'])})")
    print(f"  test:  {outdir/'test.json'} (images={len(test_fixed['images'])}, anns={len(test_fixed['annotations'])})")

if __name__ == "__main__":
    main()
