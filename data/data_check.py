from pathlib import Path

"""
Script used to detect the train-test contamination by veryfing the names of the images.
"""

# Image extensions to consider
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".gif"}
IGNORE_EXTENSION = False
RECURSIVE = True

def collect(folder: Path) -> set[str]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing folder: {folder}")

    pattern = "**/*" if RECURSIVE else "*"
    out = set()

    for p in folder.glob(pattern):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            out.add(p.stem if IGNORE_EXTENSION else p.name)

    return out

def print_list(title: str, items: set[str]):
    items_sorted = sorted(items)
    print(f"\n{title} ({len(items_sorted)}):")
    if not items_sorted:
        print("  (none)")
        return
    for x in items_sorted:
        print("  " + x)


def main():
    # Connect to the path from the cluster of the datasets (the one that has train/ val/ test/)
    root = Path.home() / "datasets"
    train = root / "train"
    val = root / "valid"
    test = root / "test"

    train_names = collect(train)
    val_names = collect(val)
    test_names = collect(test)

    print(f"Running in: {root}")
    print(f"Train: {len(train_names)} images")
    print(f"Val:   {len(val_names)} images")
    print(f"Test:  {len(test_names)} images")
    print(f"Compare mode: {'ignore extension (stem)' if IGNORE_EXTENSION else 'full filename'}")
    print(f"Search mode:  {'recursive' if RECURSIVE else 'top-level only'}")

    print_list("Duplicates in BOTH train and val", train_names & val_names)
    print_list("Duplicates in BOTH train and test", train_names & test_names)
    print_list("Duplicates in BOTH val and test", val_names & test_names)
    print_list("Duplicates in ALL THREE (train, val, test)", train_names & val_names & test_names)


if __name__ == "__main__":
    main()