
"""
prepare_dataset.py  — fixes flat dataset → ImageFolder structure
================================================================
Your files look like:  a1_JPG8dim.jpg  b1_JPG0rot.jpg  etc.
The letter is the FIRST CHARACTER of the filename.

This script copies every image into:
    dataset_ready/
        a/  a1_JPG8dim.jpg  a1_JPG8rot.jpg ...
        b/  b1_JPG0rot.jpg ...
        ...

Run ONCE before training:
    python prepare_dataset.py --src /path/to/flat/folder --dst dataset_ready
Then train:
    python train_braille_model.py --data dataset_ready
"""

import os, shutil, argparse
from pathlib import Path

VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True,
                    help="Folder containing flat images like a1_JPG8dim.jpg")
    ap.add_argument("--dst", default="dataset_ready",
                    help="Output folder (ImageFolder structure)")
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)

    if not src.is_dir():
        print(f"[Error] Source folder not found: {src}")
        return

    count = 0
    skipped = 0
    for f in src.iterdir():
        if f.suffix.lower() not in VALID_EXT:
            continue
        letter = f.name[0].lower()
        if not letter.isalpha():
            print(f"  [Skip] {f.name} — first char is not a letter")
            skipped += 1
            continue
        out_dir = dst / letter
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, out_dir / f.name)
        count += 1

    print(f"\n✓ Copied {count} images into '{dst}/'")
    if skipped:
        print(f"  Skipped {skipped} files")

    # Summary
    print("\nClass counts:")
    for letter in sorted(os.listdir(dst)):
        n = len(list((dst/letter).iterdir()))
        print(f"  {letter}: {n} images")
    print(f"\nNow run:  python train_braille_model.py --data {dst}")

if __name__ == "__main__":
    main()
