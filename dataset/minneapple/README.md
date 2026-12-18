---
license: cc-by-nc-sa-3.0
---

# MinneApple (COCO format)

A version of the MinneApple apple detection dataset with COCO-style annotations. This is the original, untouched copy the project starts from. The YOLO-format version used for training is in `../minneapple_yolo/`.

## Source

Downloaded from Hugging Face: `lauesa1/minne-apple-segmentation` (see `notebooks/01_environment_setup.ipynb.ipynb` for the download code).

## Contents

```text
minneapple/
├── train/
│   ├── images/      # 670 orchard images (.png)
│   └── train.json   # COCO annotations, 28,179 apples
└── test/
    ├── images/      # 331 orchard images (.png)
    └── test.json    # COCO annotations, 12,285 apples
```

- One class: `apple` (category id 1)
- 1,001 images and 40,464 apple annotations in total

## How the YOLO copy was made

The 670 training images were split 80/20 (seed 42) into 536 train and 134 val images and converted to YOLO labels. The 331 test images were kept as the test split. The split and labels were made in `notebooks/02_dataset_preparation.ipynb.ipynb`.

The YOLO image folders contain shortcuts (symlinks) to these images, using paths on the original author's Mac, so they only work on that machine. On any other machine, run this once after cloning:

```bash
python scripts/prepare_yolo_images.py
```

The script replaces each broken shortcut with a hard link to the real image in this folder, leaves working shortcuts alone, and tells git to ignore the local replacements.

## Team notes

- Don't edit or delete files in this folder. If you need a changed version (for example with hard-negative images), create a new folder next to it such as `dataset/hard_negatives/` and describe it in the main README.
- Don't commit generated `*.cache` label files. They are rebuilt automatically.

## License and citation

Licensed under CC BY-NC-SA 3.0 (attribution, non-commercial, share-alike). If you use this dataset in a report or paper, cite the original MinneApple work:

> N. Häni, P. Roy and V. Isler, "MinneApple: A Benchmark Dataset for Apple Detection and Segmentation," *IEEE Robotics and Automation Letters*, vol. 5, no. 2, pp. 852–858, 2020.
