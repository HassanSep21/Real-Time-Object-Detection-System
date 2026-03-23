# Real Time Object Detection System

## 1. Project Setup

### 1.1. Import Dependencies
import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
from time import time
from collections import defaultdict
import warnings

### 1.2. Configure Warnings

warnings.filterwarnings("ignore", category=FutureWarning) # Remove spam warnings

## 2. Data Input Configuration

### 2.1. Video Source Setup
video_path = "data/heavy_traffic.mp4" # Path to video file
stream = cv2.VideoCapture(video_path) # OpenCV VideoCapture object to read frames
out_file = "labeled_video.mp4"        # Output video file

## 3. Model Loading

### 3.1. Repository Validation Override
torch.hub._validate_not_a_forked_repo=lambda a,b,c: True

### 3.2. YOLOv5 Model Initialization
model = torch.hub.load('ultralytics/yolov5', 'yolov5l', pretrained=True, force_reload=True)
device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
model.to(device)

print(f"Model is running on: {device}")

## 4. Frame Processing Function

### 4.1. Object Detection Function
def score_frame(frame, model):
    results = model([frame], size=1280)

    labels = results.xyxyn[0][:, -1].cpu().numpy()
    cord = results.xyxyn[0][:, :-1].cpu().numpy()

    return labels, cord

### 4.2. Visualization Function
def plot_boxes(results, frame, model):
    labels, cord = results
    n = len(labels)
    x_shape, y_shape = frame.shape[1], frame.shape[0]
    SCORE_THRESHOLD = 0.2

    for i in range(n):
        row = cord[i]

        # If score less than the threshold (0.2), skip
        if row[4] < SCORE_THRESHOLD:
            continue

        x1 = int(row[0] * x_shape)
        y1 = int(row[1] * y_shape)
        x2 = int(row[2] * x_shape)
        y2 = int(row[3] * y_shape)

        bgr = (0, 255, 0) # Color of the box (Blue, Green, Red)
        classes = model.names
        label_font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.rectangle(frame, (x1, y1), (x2, y2), bgr, 2)
        cv2.putText(frame, classes[labels[i]], (x1, y1), label_font, 0.9, bgr, 2)

    return frame

## 5. Video Stream Initialization

### 5.1. Stream Validation
player = stream
assert player.isOpened()

### 5.2. Frame Dimensions
x_shape = int(player.get(cv2.CAP_PROP_FRAME_WIDTH))
y_shape = int(player.get(cv2.CAP_PROP_FRAME_HEIGHT))

## 6. Analytics Initialization

### 6.1. Setup Analytics Tracking
detection_stats = {
    'total_detections': 0,
    'detections_per_frame': [],
    'class_counts': defaultdict(int),
    'confidence_scores': defaultdict(list),
    'frames_processed': 0
}

## 7. Video Writer Configuration

### 7.1. Output Video Setup
fps = stream.get(cv2.CAP_PROP_FPS)
four_cc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(out_file, four_cc, fps, (x_shape, y_shape))

print(f'Original video FPS: {fps}')

## 8. Main Processing Pipeline

### 8.1. Frame-by-Frame Detection Loop
i = 0
while True:
    start_time = time()
    ret, frame = player.read()
    if not ret:
        break

    # Run detection
    results = score_frame(frame, model)
    labels, cord = results

    frame_detections = 0
    SCORE_THRESHOLD = 0.2

    for idx in range(len(labels)):
        confidence = cord[idx][4]
        if confidence >= SCORE_THRESHOLD:
            class_name = model.names[int(labels[idx])]
            detection_stats['class_counts'][class_name] += 1
            detection_stats['confidence_scores'][class_name].append(confidence)
            detection_stats['total_detections'] += 1
            frame_detections += 1

    detection_stats['detections_per_frame'].append(frame_detections)
    detection_stats['frames_processed'] += 1

    # Draw boxes on frame
    frame = plot_boxes(results, frame, model)

    end_time = time()
    fps = 1 / np.round(end_time - start_time, 3)

    if len(frame.shape) == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

    if i % 10 == 0:
        print(f'Frame: {i:.2f} | FPS: {fps:.2f} | Detections: {frame_detections}', end='\r')

    out.write(frame)
    i += 1

print(f"\nTotal frames: {detection_stats['frames_processed']}")

## 9. Resource Cleanup

### 9.1. Release Video Resources
stream.release()
out.release()

## 10. Analytics Dashboard Generation

### 10.1. Visual Analysis
#### 10.1.1. Comprehensive Analytics Dashboard
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Traffic Analysis Dashboard - Object Detection Results', fontsize=16, fontweight='bold')

#### 10.1.2. Detections per Frame Over Time
ax1 = axes[0, 0]
ax1.plot(detection_stats['detections_per_frame'], color='#2E86AB', linewidth=1.5)
ax1.fill_between(range(len(detection_stats['detections_per_frame'])),
                  detection_stats['detections_per_frame'], alpha=0.3, color='#2E86AB')
ax1.set_xlabel('Frame Number', fontsize=11)
ax1.set_ylabel('Number of Detections', fontsize=11)
ax1.set_title('Object Detections Over Time', fontsize=12, fontweight='bold')
ax1.grid(True, alpha=0.3)

#### 10.1.3. Object Class Distribution
ax2 = axes[0, 1]
classes = list(detection_stats['class_counts'].keys())
counts = list(detection_stats['class_counts'].values())
colors = plt.cm.Set3(range(len(classes)))
bars = ax2.barh(classes, counts, color=colors)
ax2.set_xlabel('Count', fontsize=11)
ax2.set_title('Vehicle Classification Distribution', fontsize=12, fontweight='bold')
ax2.grid(True, alpha=0.3, axis='x')

# Count labels on bars
for bar in bars:
    width = bar.get_width()
    ax2.text(width, bar.get_y() + bar.get_height()/2,
             f' {int(width)}', ha='left', va='center', fontweight='bold')

#### 10.1.4. Average Confidence by Class
ax3 = axes[1, 0]
avg_confidences = {cls: np.mean(scores) for cls, scores in detection_stats['confidence_scores'].items()}
classes_conf = list(avg_confidences.keys())
conf_values = [avg_confidences[cls] * 100 for cls in classes_conf]  # Convert to percentage
bars = ax3.bar(classes_conf, conf_values, color='#A23B72')
ax3.set_ylabel('Average Confidence (%)', fontsize=11)
ax3.set_title('Model Confidence by Object Class', fontsize=12, fontweight='bold')
ax3.set_ylim(0, 100)
ax3.grid(True, alpha=0.3, axis='y')
plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45, ha='right')

# Percentage labels on bars
for bar in bars:
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.1f}%', ha='center', va='bottom', fontweight='bold')

#### 10.1.5. Summary Statistics Table
ax4 = axes[1, 1]
ax4.axis('off')

# Summary statistics
avg_detections_per_frame = detection_stats['total_detections'] / detection_stats['frames_processed']
most_common_class = max(detection_stats['class_counts'].items(), key=lambda x: x[1])
overall_avg_conf = np.mean([score for scores in detection_stats['confidence_scores'].values() for score in scores])

summary_data = [
    ['Total Frames Processed', f"{detection_stats['frames_processed']:,}"],
    ['Total Objects Detected', f"{detection_stats['total_detections']:,}"],
    ['Avg Detections/Frame', f"{avg_detections_per_frame:.2f}"],
    ['Most Common Class', f"{most_common_class[0]} ({most_common_class[1]} detections)"],
    ['Overall Avg Confidence', f"{overall_avg_conf*100:.2f}%"],
    ['Unique Classes Found', f"{len(detection_stats['class_counts'])}"],
]

table = ax4.table(cellText=summary_data,
                  colLabels=['Metric', 'Value'],
                  cellLoc='left',
                  loc='center',
                  colWidths=[0.6, 0.4])

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 2.5)

#### 10.1.6. Styling Dashboard

# Style the header
for i in range(2):
    table[(0, i)].set_facecolor('#2E86AB')
    table[(0, i)].set_text_props(weight='bold', color='white')

# Alternate row colors
for i in range(1, len(summary_data) + 1):
    for j in range(2):
        if i % 2 == 0:
            table[(i, j)].set_facecolor('#F0F0F0')

ax4.set_title('Summary Statistics', fontsize=12, fontweight='bold', pad=20)

#### 10.1.7. Save Dashboard
plt.tight_layout()
plt.savefig('traffic_analysis_dashboard.png', dpi=300, bbox_inches='tight')
print("\nDashboard saved as 'traffic_analysis_dashboard.png'")
plt.show()

### 10.2 Text Report
print("\n" + "=" * 80)
print("                             TRAFFIC ANALYSIS REPORT")
print("=" * 80)

print(f"\nOVERALL STATISTICS")
print(f"   Total Frames Analyzed: {detection_stats['frames_processed']:,}")
print(f"   Total Objects Detected: {detection_stats['total_detections']:,}")
print(f"   Average Detections per Frame: {avg_detections_per_frame:.2f}")
print(f"   Processing FPS: ~{fps:.2f}")

print(f"\nVEHICLE CLASSIFICATION BREAKDOWN")
sorted_classes = sorted(detection_stats['class_counts'].items(), key=lambda x: x[1], reverse=True)
for idx, (class_name, count) in enumerate(sorted_classes, 1):
    percentage = (count / detection_stats['total_detections']) * 100
    avg_conf = np.mean(detection_stats['confidence_scores'][class_name]) * 100
    print(f"   {idx}. {class_name.capitalize():<15} : {count:>5} detections ({percentage:>5.2f}%) | Avg Confidence: {avg_conf:.1f}%")

print(f"\nTRAFFIC DENSITY INSIGHTS")
max_detections = max(detection_stats['detections_per_frame'])
min_detections = min(detection_stats['detections_per_frame'])
max_frame = detection_stats['detections_per_frame'].index(max_detections)
min_frame = detection_stats['detections_per_frame'].index(min_detections)

print(f"   Peak Traffic Frame: #{max_frame} ({max_detections} objects)")
print(f"   Lightest Traffic Frame: #{min_frame} ({min_detections} objects)")
print(f"   Traffic Density Range: {min_detections} - {max_detections} objects/frame")

print(f"\nMODEL PERFORMANCE")
print(f"   Overall Average Confidence: {overall_avg_conf*100:.2f}%")
print(f"   Detection Threshold Used: {SCORE_THRESHOLD * 100}%")
print(f"   Unique Object Classes Found: {len(detection_stats['class_counts'])}")

print("\n" + "=" * 80)
print(f"Dashboard saved to 'traffic_analysis_dashboard.png'")
print(f"Labeled video saved to '{out_file}'")
print("=" * 80 + "\n")
