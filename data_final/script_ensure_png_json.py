from pathlib import Path
from collections import Counter

train_dir = Path("train").resolve()  # or set an absolute path

if not train_dir.exists():
    raise FileNotFoundError(f"Train folder not found: {train_dir}")

# count stems that appear as .png / .json (case-insensitive on suffix)
ext_counts = Counter()
stems_seen = set()

for p in train_dir.iterdir():
    if not p.is_file():
        continue
    suf = p.suffix.lower()
    if suf in {".png", ".json"}:
        ext_counts[(p.stem, suf)] += 1
        stems_seen.add(p.stem)

missing_png = 0
missing_json = 0
missing_any = 0

# (optional) keep examples to print
missing_png_examples = []
missing_json_examples = []

for stem in sorted(stems_seen):
    has_png = ext_counts.get((stem, ".png"), 0) > 0
    has_json = ext_counts.get((stem, ".json"), 0) > 0

    if not (has_png and has_json):
        missing_any += 1
        if not has_png:
            missing_png += 1
            if len(missing_png_examples) < 20:
                missing_png_examples.append(stem)
        if not has_json:
            missing_json += 1
            if len(missing_json_examples) < 20:
                missing_json_examples.append(stem)

print(f"Folder: {train_dir}")
print(f"Unique items (by stem): {len(stems_seen)}")
print(f"Missing at least one pair: {missing_any}")
print(f"  Missing .png:  {missing_png}")
print(f"  Missing .json: {missing_json}")

if missing_png_examples:
    print("\nExamples missing .png (stems):")
    for s in missing_png_examples:
        print(" ", s)

if missing_json_examples:
    print("\nExamples missing .json (stems):")
    for s in missing_json_examples:
        print(" ", s)
