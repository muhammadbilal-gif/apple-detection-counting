# Lightweight Apple Detection and Counting in Complex Orchard Environments Using YOLO

## Project Overview
This project develops a computer vision system for automatically detecting and counting apples in complex orchard environments using YOLOv8.

The system aims to detect apples under challenging conditions, including overlapping fruits, partial visibility, leaves, branches, and varying lighting.

## Technologies Used
- Python
- PyTorch
- YOLOv8 (Ultralytics)
- OpenCV
- NumPy
- Pandas
- Streamlit
- Jupyter Notebook
- Git and GitHub

## Dataset
**MinneApple Dataset**

- 1,001 orchard images
- 40,464 apple annotations
- 670 training images
- 331 testing images

## Model Experiments
The project includes four model configurations:

1. YOLOv8n Baseline (640px)
2. YOLOv8n with Data Augmentation (640px)
3. YOLOv8n with Reduced Augmentation (640px)
4. YOLOv8n Improved Resolution (960px)

## Current Results
The experiments evaluate:
- Precision
- Recall
- mAP50
- mAP50-95
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Counting Bias

The 960px model achieved the strongest detection metrics, while the augmented 640px model achieved the lowest test counting MAE among the original experiments.

## Web Application
A Streamlit application provides:
- Apple detection from uploaded images
- Automatic apple counting
- Confidence adjustment
- Model comparison
- Project information

## Current Development Status
The main experiments and initial Streamlit application have been completed.

**Current improvement task:** Reduce false-positive detections, particularly when leaves are incorrectly identified as apples.

The next development stage will investigate hard-negative examples and model improvements.

## Project Structure

```text
Apple-Detection-Project/
│
├── app/
│   └── app.py
│
├── dataset/
│   ├── minneapple/
│   ├── minneapple_yolo/
│   └── hard_negatives/
│
├── models/
│   ├── baseline/
│   ├── augmented/
│   ├── reduced_augmentation/
│   └── improved/
│
├── notebooks/
│
├── reports/
│
└── README.md
```

## Team Collaboration
This project is developed collaboratively. Team members can contribute to:
- Reducing false-positive detections.
- Improving dataset quality.
- Experimenting with model configurations.
- Evaluating detection and counting performance.
- Improving the Streamlit application.

## License
The MinneApple dataset is licensed under CC BY-NC-SA 3.0 US. Please follow its attribution and non-commercial use requirements.
