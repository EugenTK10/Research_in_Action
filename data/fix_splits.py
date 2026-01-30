#!/usr/bin/env python3
import argparse
import shutil
from pathlib import Path
from collections import defaultdict

"""
Script used to solve the train-test contamination, by deleting the images that have the same name and 
are located into multiple more than 1 folder (train or valid or test)
"""

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".gif"}

def key_for(path: Path, ignore_ext: bool) -> str:
    return path.stem if ignore_ext else path.name

def iter_images(folder: Path, recursive: bool):
    pattern = "**/*" if recursive else "*"
    for p in folder.glob(pattern):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            yield p

def index_split(root: Path, split: str, recursive: bool, ignore_ext: bool):
    """Return dict: key -> sorted list of paths"""
    d = defaultdict(list)
    base = root / split
    if not base.is_dir():
        raise FileNotFoundError(f"Missing folder: {base}")
    for p in iter_images(base, recursive):
        d[key_for(p, ignore_ext)].append(p)
    for k in d:
        d[k] = sorted(d[k])
    return d

def move_path(root: Path, src: Path, copies_root: Path, dry_run: bool):
    """Move src into copies/ preserving relative path from dataset root."""
    rel = src.relative_to(root)
    dest = copies_root / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dry_run:
        print(f"[DRY] move {src} -> {dest}")
        return
    shutil.move(str(src), str(dest))

def pick_first_and_move_rest(root, mapping, split, copies_root, dry_run):
    """Within a split, if multiple files share the same key, keep 1 and move the rest."""
    moved = 0
    kept_paths = {}
    for k, paths in mapping.items():
        keep = paths[0]
        kept_paths[k] = keep
        for extra in paths[1:]:
            move_path(root, extra, copies_root, dry_run)
            moved += 1
    return kept_paths, moved

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default=None,
                    help="Dataset root containing train/ valid/ test/. Default: current directory.")
    ap.add_argument("--keep", type=int, default=250, help="How many images to keep in valid and test.")
    ap.add_argument("--ignore-ext", action="store_true",
                    help="Compare by filename stem (img001.jpg == img001.png). Default compares full filename.")
    ap.add_argument("--no-recursive", action="store_true",
                    help="Do not search subfolders (class folders). Default is recursive.")
    ap.add_argument("--prefer", choices=["valid", "test"], default="valid",
                    help="If a key exists in both valid and test, keep it in this split and move the other.")
    ap.add_argument("--dry-run", action="store_true", help="Print actions but do not move anything.")
    args = ap.parse_args()

    root = Path(args.root).expanduser().resolve() if args.root else Path.cwd().resolve()
    recursive = not args.no_recursive
    keep_n = args.keep
    ignore_ext = args.ignore_ext

    train_dir = root / "train"
    valid_dir = root / "valid"
    test_dir = root / "test"
    for d in (train_dir, valid_dir, test_dir):
        if not d.is_dir():
            raise FileNotFoundError(f"Missing folder: {d}")

    copies_root = root / "copies"
    copies_root.mkdir(parents=True, exist_ok=True)

    print(f"Dataset root: {root}")
    print(f"Recursive: {recursive}")
    print(f"Compare mode: {'stem (ignore ext)' if ignore_ext else 'full filename'}")
    print(f"Keep in valid/test: {keep_n} each")
    print(f"Prefer on valid<->test collisions: {args.prefer}")
    print(f"Dry run: {args.dry_run}")

    # 1) Index all splits
    train_map = index_split(root, "train", recursive, ignore_ext)
    valid_map   = index_split(root, "valid",   recursive, ignore_ext)
    test_map  = index_split(root, "test",  recursive, ignore_ext)

    # 2) Remove duplicates within each split (same key multiple times in same split)
    train_keep_path, moved_train_internal = pick_first_and_move_rest(root, train_map, "train", copies_root, args.dry_run)
    valid_keep_path,   moved_valid_internal   = pick_first_and_move_rest(root, valid_map,   "valid",   copies_root, args.dry_run)
    test_keep_path,  moved_test_internal  = pick_first_and_move_rest(root, test_map,  "test",  copies_root, args.dry_run)

    # Update key sets after internal cleanup
    train_keys = set(train_keep_path.keys())
    valid_keys   = set(valid_keep_path.keys())
    test_keys  = set(test_keep_path.keys())

    # 3) Resolve valid<->test collisions (same key in both) by moving the non-preferred side
    collisions_vt = valid_keys & test_keys
    moved_vt = 0
    if collisions_vt:
        if args.prefer == "valid":
            # move from test
            for k in sorted(collisions_vt):
                move_path(root, test_keep_path[k], copies_root, args.dry_run)
                moved_vt += 1
                test_keys.remove(k)
                del test_keep_path[k]
        else:
            # move from valid
            for k in sorted(collisions_vt):
                move_path(root, valid_keep_path[k], copies_root, args.dry_run)
                moved_vt += 1
                valid_keys.remove(k)
                del valid_keep_path[k]

    # 4) Trim valid to keep_n (move the rest)
    moved_valid_trim = 0
    valid_sorted = sorted(valid_keys)
    if len(valid_sorted) > keep_n:
        for k in valid_sorted[keep_n:]:
            move_path(root, valid_keep_path[k], copies_root, args.dry_run)
            moved_valid_trim += 1
            del valid_keep_path[k]
        valid_keys = set(valid_keep_path.keys())

    # 5) Trim test to keep_n (move the rest)
    moved_test_trim = 0
    test_sorted = sorted(test_keys)
    if len(test_sorted) > keep_n:
        for k in test_sorted[keep_n:]:
            move_path(root, test_keep_path[k], copies_root, args.dry_run)
            moved_test_trim += 1
            del test_keep_path[k]
        test_keys = set(test_keep_path.keys())

    # 6) Ensure kept valid/test are unique vs train by moving train copies
    kept_evalid_keys = valid_keys | test_keys
    train_conflicts = train_keys & kept_evalid_keys
    moved_train_conflicts = 0
    for k in sorted(train_conflicts):
        move_path(root, train_keep_path[k], copies_root, args.dry_run)
        moved_train_conflicts += 1
        del train_keep_path[k]
    train_keys = set(train_keep_path.keys())

    # 7) Final report
    print("\n=== Summary ===")
    print(f"Internal duplicates moved: train={moved_train_internal}, valid={moved_valid_internal}, test={moved_test_internal}")
    print(f"valid<->test collisions moved: {moved_vt}")
    print(f"Trimmed to {keep_n}: moved from valid={moved_valid_trim}, moved from test={moved_test_trim}")
    print(f"Train copies removed to make valid/test unique: {moved_train_conflicts}")

    print("\n=== Final counts (by unique key) ===")
    print(f"Train keys remaining: {len(train_keys)}")
    print(f"valid keys remaining:   {len(valid_keys)} (target {keep_n})")
    print(f"Test keys remaining:  {len(test_keys)} (target {keep_n})")

    if len(valid_keys) < keep_n:
        print(f"\n[WARN] valid has only {len(valid_keys)} unique images available after cleanup (less than {keep_n}).")
    if len(test_keys) < keep_n:
        print(f"\n[WARN] test has only {len(test_keys)} unique images available after cleanup (less than {keep_n}).")

    print(f"\nMoved files are under: {copies_root}")

if __name__ == "__main__":
    main()
