from pathlib import Path
import shutil

# Option A (recommended): use train folder next to where you run the script
train_dir = Path("train").resolve()

# Option B: uncomment and set your real absolute path instead
# train_dir = Path("/mnt/d/University/Master/Year-1-Semester-2/RIA/Research_in_Action/test/train").resolve()

if not train_dir.exists():
    raise FileNotFoundError(f"Train folder not found: {train_dir}")

extra_dir = train_dir.parent / "extra"
extra_dir.mkdir(parents=True, exist_ok=True)

for p in train_dir.iterdir():
    if p.is_file() and "depth" in p.name.lower():
        dest = extra_dir / p.name

        # avoid overwriting if name already exists
        if dest.exists():
            stem, suffix = p.stem, p.suffix
            i = 1
            while True:
                candidate = extra_dir / f"{stem}__moved{i}{suffix}"
                if not candidate.exists():
                    dest = candidate
                    break
                i += 1

        shutil.move(str(p), str(dest))


print(f"Done. Moved depth files from {train_dir} -> {extra_dir}")
