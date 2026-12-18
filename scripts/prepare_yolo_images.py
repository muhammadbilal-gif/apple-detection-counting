"""Make dataset/minneapple_yolo/images/ usable on your machine.

The files in dataset/minneapple_yolo/images/ are symlinks that point to the
original author's Mac (/Users/macbook/...). They only work on that machine.
Everyone else should run this once after cloning:

    python scripts/prepare_yolo_images.py

For every image whose symlink is broken, it hard-links the real image from
dataset/minneapple/<train|test>/images/ (or copies it if hard links are not
possible). Hard links take no extra disk space.

- Symlinks that already work (the author's machine) are left untouched.
- Replaced files are marked with `git update-index --skip-worktree`, so git
  does not show them as changes and nobody commits them by accident.
- Safe to run more than once.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "dataset" / "minneapple"
YOLO = REPO / "dataset" / "minneapple_yolo"

# YOLO split -> folder in the original dataset it was taken from
SPLITS = {"train": "train", "val": "train", "test": "test"}


def works(dst: Path, src: Path) -> bool:
    """True if dst already gives the right image (working symlink or real file)."""
    try:
        return dst.is_file() and dst.stat().st_size == src.stat().st_size
    except OSError:
        return False


def place(src: Path, dst: Path) -> str:
    """Put src at dst as a hard link, falling back to a copy."""
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
        return "linked"
    except OSError:
        shutil.copy2(src, dst)
        return "copied"


def hide_from_git(paths: list[Path]) -> None:
    """Tell git to ignore our local replacements of the tracked symlinks."""
    if not paths:
        return
    rel = [p.relative_to(REPO).as_posix() for p in paths]
    try:
        for i in range(0, len(rel), 200):
            subprocess.run(["git", "update-index", "--skip-worktree", "--", *rel[i:i + 200]],
                           cwd=REPO, check=True, capture_output=True)
        print("Marked the replaced files so git ignores them.")
    except (OSError, subprocess.CalledProcessError):
        print("Could not run git to hide the replaced files. Don't commit changes "
              "under dataset/minneapple_yolo/images/.")


def main() -> int:
    missing, replaced = [], []
    for split, source_split in SPLITS.items():
        label_dir = YOLO / "labels" / split
        image_dir = YOLO / "images" / split
        source_dir = SOURCE / source_split / "images"
        image_dir.mkdir(parents=True, exist_ok=True)

        done = {"linked": 0, "copied": 0, "ok": 0}
        for label in sorted(label_dir.glob("*.txt")):
            name = label.stem + ".png"
            src, dst = source_dir / name, image_dir / name

            if not src.is_file():
                missing.append(src)
                continue
            if works(dst, src):
                done["ok"] += 1
                continue
            done[place(src, dst)] += 1
            replaced.append(dst)

        total = sum(done.values())
        print(f"{split:5s}: {total} images ({done['linked']} linked, "
              f"{done['copied']} copied, {done['ok']} already working)")

    hide_from_git(replaced)

    if missing:
        print(f"\n{len(missing)} source images are missing, for example:\n  {missing[0]}")
        print("Make sure dataset/minneapple/train/images and test/images are downloaded.")
        return 1

    print("\nDone. dataset/minneapple_yolo/data.yaml is ready to use.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
