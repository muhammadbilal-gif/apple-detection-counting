# Apple Detection and Counting in Orchards with YOLOv8

A lightweight computer vision project that detects and counts apples in real orchard images using YOLOv8n. The images are hard: apples overlap, hide behind leaves and branches, and the lighting changes a lot from shot to shot.

This is a team project. Most of this README explains how we work together, so anyone on the team can clone the repo, run things, add an experiment and open a pull request without guessing.

---

## Team

| Member | GitHub | Role |
|---|---|---|
| Muhammad Bilal | [@muhammadbilal-gif](https://github.com/muhammadbilal-gif) | Repo maintainer, reviews and merges PRs |
| Syed Qasim Hassan | — | Contributor |

New teammate? Add yourself to this table in your first pull request.

---

## Quick start (for teammates)

### 1. Get the code

The repo is large (about 2 GB) because the dataset and model weights are committed, so the first clone takes a while.

**GitHub Desktop**
1. Open GitHub Desktop.
2. Click **File** → **Clone repository...**
3. Click the **URL** tab.
4. Paste `https://github.com/muhammadbilal-gif/apple-detection-counting`
5. Pick a local folder, then click **Clone**.

**Command line**
```bash
git clone https://github.com/muhammadbilal-gif/apple-detection-counting.git
cd apple-detection-counting
```

**Slow connection or the clone keeps failing?** Skip the dataset images (about 1.5 GB) and download everything else (about 275 MB):
```bash
git config --global http.version HTTP/1.1
git clone --filter=blob:none --sparse https://github.com/muhammadbilal-gif/apple-detection-counting.git
cd apple-detection-counting
git sparse-checkout set --no-cone "/*" "!/dataset/minneapple/train/images/" "!/dataset/minneapple/test/images/" "!/dataset/minneapple_yolo/images/"
```
Then add the folder to GitHub Desktop with **File** → **Add local repository**. You can run the app and edit code with this setup. Run `git sparse-checkout disable` later if you need the images for training. A warning about files that "should have been pointers" is harmless.

### 2. Set up Python

Use Python 3.10 or newer.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Run the web app

From the repo root:

```bash
streamlit run app/app.py
```

The app finds the model weights relative to the repo, so it works no matter where you cloned it.

### 4. Prepare the dataset (only for training or evaluation)

The files in `dataset/minneapple_yolo/images/` are shortcuts (symlinks) that point to the original author's Mac, so they only work on that machine. Everyone else runs this once after cloning:

```bash
python scripts/prepare_yolo_images.py
```

It replaces each broken shortcut with the real image from `dataset/minneapple/` (a hard link, so no extra disk space). Shortcuts that already work are left alone, and git is told to ignore the local replacements, so nothing shows up as a change. It's safe to run again. You don't need it just to use the app.

### 5. Pick the right device

The original models were trained on an Apple M1 Pro, so the notebooks use `device="mps"`. Change it to match your machine:

| Your machine | Use |
|---|---|
| Mac with Apple Silicon | `device="mps"` |
| NVIDIA GPU | `device=0` |
| Anything else | `device="cpu"` (slow for training, fine for inference) |

---

## How we work together

### Branches

Nobody pushes straight to `main`. Every change goes through a branch and a pull request.

| Branch prefix | Use it for | Example |
|---|---|---|
| `feature/` | New features in the app or pipeline | `feature/batch-upload` |
| `exp/` | A new training experiment | `exp/hard-negatives` |
| `fix/` | Bug fixes | `fix/app-model-paths` |
| `docs/` | README and documentation | `docs/team-readme` |

### Day-to-day flow

1. Pull the latest `main` before you start (GitHub Desktop: **Fetch origin**, then **Pull origin**).
2. Create your branch from `main` (GitHub Desktop: **Current Branch** → **New Branch**).
3. Make small, focused commits with clear messages, for example `Add hard-negative images for leaf false positives`.
4. Push your branch and open a pull request into `main`.
5. Get at least one teammate to review before merging.
6. Delete the branch after it is merged.

### Pull request checklist

Before asking for a review, check that:

- [ ] The app still starts with `streamlit run app/app.py`
- [ ] No absolute paths like `/Users/<name>/...` or `C:\Users\<name>\...` were added, including inside symlinks
- [ ] No `.DS_Store`, `.ipynb_checkpoints`, `runs/` or `*.cache` files are included
- [ ] No changes under `dataset/minneapple_yolo/images/`
- [ ] New experiments follow the experiment rules below
- [ ] The results tables in this README are updated if numbers changed

### Picking up work

We track tasks with GitHub Issues. Before starting something, open an issue (or comment on an existing one) so two people don't end up doing the same thing. Assign the issue to yourself and link it in your pull request with `Closes #<issue number>`.

### Open tasks

| Task | Status |
|---|---|
| Leaves detected as apples in the app. Mostly caused by the app's colour bug (fixed): on the test set, green false detections dropped from 857 to 60. Re-check on your own images. Most remaining "false" detections are real apples the dataset doesn't label (fallen or in the background) | Re-check, then decide if hard-negative mining is still needed |
| Add the 960px model to `reports/final_test_comparison.csv` and `reports/final_test_count_comparison.csv` | Open |
| Replace the hard-coded `~/Apple-Detection-Project` paths in the notebooks with repo-relative paths | Open |
| `02_dataset_preparation` creates image symlinks with absolute Mac paths. Make them work for everyone without the extra script step | Open, needs team decision |
| Re-check the app's model comparison numbers after the colour-channel fix (counts were too low before) | Open |
| Rename the notebooks to drop the double `.ipynb.ipynb` extension and merge `all work.ipynb` with `02_dataset_preparation` | Open |
| Move the dataset out of git and download it with a script, so clones are small | Open, needs team decision |

---

## Experiment rules

To keep results comparable across teammates, every new experiment should follow these rules unless the experiment is specifically about changing one of them.

**Training defaults**
- Start from `yolov8n.pt` (pretrained)
- `epochs=50`, `patience=15`, `seed=42`
- Same split: 536 train / 134 val / 331 test images
- Change one thing at a time compared to the baseline

**Evaluation defaults**
- Detection metrics on the **test** split with `model.val(split="test")`
- Counting with `conf=0.30`, `iou=0.7`
- Report Precision, Recall, mAP50, mAP50-95, MAE, RMSE and counting bias

**Where things go**
- Weights and training output: `models/<experiment>/<run_name>/`
- Result CSVs and test plots: `reports/`
- Commit only `best.pt` for new runs, not `last.pt`, to keep the repo smaller
- Add a row to the experiments and results tables below

---

## Dataset

**MinneApple** (COCO-format version), downloaded from Hugging Face (`lauesa1/minne-apple-segmentation`).

| | Images | Apple annotations |
|---|---|---|
| Train (original) | 670 | 28,179 |
| Test | 331 | 12,285 |
| **Total** | **1,001** | **40,464** |

The 670 training images were split 80/20 (seed 42) into **536 train** and **134 val** images. The YOLO-format copy lives in `dataset/minneapple_yolo/`. Its labels are real files, but its images are shortcuts to the original author's Mac, so on any other machine run `python scripts/prepare_yolo_images.py` first. `data.yaml` uses paths relative to its own folder, so after that it works on any machine.

See [`dataset/minneapple/README.md`](dataset/minneapple/README.md) for the source, license and citation.

---

## Experiments

All four runs use YOLOv8n, 50 epochs, patience 15 and seed 42.

| # | Experiment | Image size | Batch | Augmentation changes vs baseline | Folder |
|---|---|---|---|---|---|
| 1 | Baseline | 640 | 4 | none | `models/baseline/yolov8n_baseline` |
| 2 | Augmented | 640 | 4 | `degrees=5`, `shear=2`, `mixup=0.1` | `models/augmented/yolov8n_augmented` |
| 3 | Reduced augmentation | 640 | 4 | `degrees=2`, `shear=1` | `models/reduced_augmentation/yolov8n_reduced_augmentation` |
| 4 | Improved resolution | 960 | 2 | none | `models/improved/yolov8n_960` |

---

## Results (test set, 331 images)

### Detection

| Model | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Baseline 640 | 0.757 | 0.664 | 0.737 | 0.400 |
| Augmented 640 | 0.779 | 0.657 | 0.737 | 0.374 |
| Reduced augmentation 640 | 0.758 | 0.667 | 0.732 | 0.383 |
| **Improved 960** | **0.793** | **0.685** | **0.772** | **0.450** |

### Counting (conf 0.30, 12,285 real apples)

| Model | Predicted total | MAE | RMSE | Bias |
|---|---|---|---|---|
| Baseline 640 | 12,629 | 6.211 | 8.123 | +1.039 |
| **Augmented 640** | **12,442** | **5.955** | **8.000** | **+0.474** |
| Reduced augmentation 640 | 13,231 | 6.556 | 8.742 | +2.858 |
| Improved 960 | 11,700 | 6.613 | 8.891 | −1.767 |

The 960px model has the best detection metrics. The augmented 640px model counts most accurately, which is why it is the default model in the app. Positive bias means the model over-counts, negative means it under-counts.

---

## Web app

The Streamlit app (`app/app.py`) lets you:
- Upload an orchard image and detect and count apples
- Pick any of the four models and adjust the confidence threshold
- Run all four models on the same image and compare their counts
- See a summary of the project and the results

---

## Project structure

```text
apple-detection-counting/
├── app/
│   └── app.py                     # Streamlit web app
├── dataset/
│   ├── minneapple/                # Original COCO-format dataset (train/test + JSON)
│   └── minneapple_yolo/           # YOLO labels, image shortcuts + data.yaml
├── models/
│   ├── baseline/                  # Experiment 1
│   ├── augmented/                 # Experiment 2
│   ├── reduced_augmentation/      # Experiment 3
│   └── improved/                  # Experiment 4 (960px)
├── notebooks/
│   ├── 01_environment_setup.ipynb.ipynb
│   ├── 02_dataset_preparation.ipynb.ipynb
│   └── all work.ipynb             # Full training + evaluation workflow
├── reports/                       # Result CSVs and test-set plots
├── scripts/
│   └── prepare_yolo_images.py     # Fixes the image shortcuts on non-author machines
├── baseline_test/                 # Baseline test-set plots
├── runs/                          # Old Ultralytics prediction output (not tracked for new runs)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Tech stack

Python, PyTorch, Ultralytics YOLOv8, OpenCV, NumPy, Pandas, Matplotlib, Streamlit, Jupyter, Git and GitHub.

---

## License

The MinneApple dataset is licensed under **CC BY-NC-SA 3.0** (per its dataset card). You must give attribution, you cannot use it commercially, and anything you share that builds on it must use the same license.
