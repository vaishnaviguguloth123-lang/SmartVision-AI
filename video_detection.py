

import cv2
import os
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolo26n.pt")

# Video path
video_path = r"C:\Users\VAISHNAVI\Downloads\WhatsApp Video 2026-12-15 at 5.05.58 PM.mp4"

# Create output folder
os.makedirs("outputs", exist_ok=True)

# Open video
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Cannot open video!")
    exit()

# Video information
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 25

# Output video
output_path = "outputs/processed_video.mp4"
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

print("SmartVision AI processing started!")

frame_count = 0
max_frames = 300  # Process up to 300 frames for testing

while frame_count < max_frames:
    success, frame = cap.read()

    if not success:
        break

    # Detect and track objects
    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        verbose=False
    )

    # Draw boxes and tracking IDs
    annotated_frame = results[0].plot()

    # Save output
    out.write(annotated_frame)

    # Display output
    cv2.imshow("SmartVision AI - Video Tracking", annotated_frame)

    frame_count += 1

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

print("Processing completed!")
print("Frames processed:", frame_count)
print("Saved video:", output_path)
