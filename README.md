# Lightweight Apple Detection and Counting in Complex Orchard Environments Using YOLO

## Project Overview

Apple Detection and Counting is a deep learning-based project designed to detect and count apples in complex orchard environments using the YOLOv8n object detection model.

The project uses the MinneApple dataset to train and evaluate different YOLOv8n configurations. It investigates how different training configurations and image resolutions affect apple detection and counting performance.

A Streamlit web application is also developed to provide an interactive interface where users can upload orchard images, select a trained model, and view apple detection and counting results.

## Problem Statement

Detecting and counting apples in orchard environments is challenging because apples can overlap, appear at different sizes, and be partially hidden by leaves and branches.

Manual counting is time-consuming and difficult for large orchards. This project explores an automated approach using deep learning to make apple detection and counting more efficient.

## Project Objectives

- Develop an automated apple detection and counting system.
- Use YOLOv8n for object detection.
- Prepare and use the MinneApple dataset.
- Train and compare different model configurations.
- Evaluate detection and counting performance.
- Develop a Streamlit-based application for practical testing.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep learning framework |
| YOLOv8n | Object detection model |
| Ultralytics | YOLO implementation and training |
| OpenCV | Image processing |
| NumPy | Numerical operations |
| Pandas | Results and data handling |
| Streamlit | Web application |
| Jupyter Notebook | Experiment development |
| GitHub | Project version control |

## Dataset

**MinneApple Dataset**

The project uses the MinneApple dataset, which contains orchard images with annotated apples.

Dataset preparation includes:
- Image and annotation processing.
- Conversion of annotations into YOLO format.
- Training, validation, and testing split.
- Label verification.

Dataset split:

| Split | Images |
|---|---:|
| Training | 536 |
| Validation | 134 |
| Testing | 331 |
| **Total** | **1001** |

The dataset contains one object class: `apple`.

## Model Architecture

The project uses YOLOv8n (YOLOv8 Nano), a lightweight object detection model.

It was selected because it provides a relatively small model size and computational requirements while supporting real-time object detection applications.

The model predicts:
- Apple locations using bounding boxes.
- Confidence scores for detections.
- Total detected apple count.

## Experimental Configurations

Four model configurations were trained and evaluated:

| Experiment | Configuration |
|---|---|
| 1 | Baseline YOLOv8n at 640px |
| 2 | YOLOv8n with augmentation at 640px |
| 3 | YOLOv8n with reduced augmentation at 640px |
| 4 | Improved YOLOv8n at 960px resolution |

The experiments provide a comparison of detection and counting performance under different configurations.

## Evaluation Metrics

The project uses the following metrics:

- **Precision:** Measures how many predicted apples are correct.
- **Recall:** Measures how many actual apples are detected.
- **mAP50:** Measures detection accuracy at an Intersection over Union threshold of 0.50.
- **mAP50-95:** Measures detection performance across multiple IoU thresholds.
- **MAE:** Measures the average absolute difference between actual and predicted apple counts.
- **RMSE:** Measures counting errors while giving greater weight to larger errors.
- **Bias:** Measures whether the model tends to overcount or undercount.

## Streamlit Web Application

The project includes an interactive web application named **Orchard AI | Apple Detection**.

Main features:
- Upload orchard images.
- Select between four trained YOLO models.
- Detect apples using bounding boxes.
- Display confidence scores.
- Show the predicted apple count.
- Compare detection results from different model configurations.

**Live Application:** [Add your Streamlit Cloud URL here]

## Repository Structure

```text
apple-detection-counting/
│
├── app/
│ ├── app.py
│ └── requirements.txt
│
├── dataset/
│ ├── minneapple/
│ └── minneapple_yolo/
│
├── models/
│ ├── baseline/
│ ├── augmented/
│ ├── reduced_augmentation/
│ └── improved/
│
├── notebooks/
│ ├── 01_environment_setup.ipynb
│ ├── 02_dataset_preparation.ipynb
│ ├── 03_model_training.ipynb
│ ├── 04_model_evaluation.ipynb
│ └── 05_apple_counting.ipynb
│
├── reports/
├── scripts/
├── requirements.txt
├── packages.txt
├── README.md
└── yolov8n.pt
```

## Installation and Usage

Clone the repository:

```bash
git clone https://github.com/muhammadbilal-gif/apple-detection-counting.git
```

Move into the project directory:

```bash
cd apple-detection-counting
```

Install application dependencies:

```bash
pip install -r app/requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app/app.py
```

Open the local URL provided by Streamlit in your browser.

## Project Limitations

- Some apples may be partially hidden by leaves and branches.
- Leaves and other orchard objects may sometimes produce false detections.
- Detection and counting performance can vary depending on image quality and resolution.
- Performance in different orchard environments may require further evaluation.

## Future Improvements

- Improve detection of partially visible apples.
- Reduce false positive detections.
- Evaluate the model on additional orchard datasets.
- Improve counting accuracy in dense orchard environments.
- Explore model optimization for deployment on resource-limited devices.

## Project Team

This project was developed as a semester project by a team of BS Computer Science students.

**Instructor:** Muhammad Haseeb

## License and Dataset

The MinneApple dataset is subject to its original licensing terms. Users should review the dataset license before redistribution or commercial use.

This repository contains project implementation and experimental materials. Refer to the original dataset source for dataset licensing details.

## GitHub Repository

https://github.com/muhammadbilal-gif/apple-detection-counting





