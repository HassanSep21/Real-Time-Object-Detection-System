# Real-Time Object Detection System

A real-time traffic surveillance system built with **YOLOv5** and **OpenCV** that detects and classifies vehicles in video streams, with an analytics dashboard for post-processing insights.

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.x-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-YOLOv5-orange) ![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green)

- **Model**: YOLOv5l (via `torch.hub`)
- **Framework**: PyTorch with MPS/CPU support
- **Video I/O**: OpenCV
- **Analytics**: Matplotlib, NumPy

---

## Features

- Frame-by-frame vehicle detection with bounding boxes and class labels
- Confidence-score thresholding to filter weak detections
- Live FPS tracking during inference
- Analytics dashboard with detections over time, class distribution, and confidence breakdown
- Labeled output video export

---

## Sample Output

### Original Frame (Unmarked)

![Unmarked Frame](assets/unmarked_frame.png)

### Detected Frame (Marked)

![Marked Frame](assets/marked_frame.png)

---

## Setup & Usage

```bash
# Install dependencies
pip install torch torchvision opencv-python matplotlib numpy

# Place your video file
cp your_video.mp4 data/heavy_traffic.mp4

# Run the detection pipeline
python detection.py
```

Output files:
- `labeled_video.mp4` — annotated video
- `traffic_analysis_dashboard.png` — analytics dashboard

---

## Analytics Dashboard

The post-processing dashboard includes:
- Object detections over time (per frame)
- Vehicle class distribution
- Average model confidence per class
- Summary statistics table

---

## Project Structure

```
.
├── data/
│   └── heavy_traffic.mp4
├── assets/
│   ├── unmarked_frame.png
│   └── marked_frame.png
├── detection.py
├── labeled_video.mp4
└── traffic_analysis_dashboard.png
```