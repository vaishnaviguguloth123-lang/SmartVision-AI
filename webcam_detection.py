
import cv2
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolo26n.pt")

# Open laptop webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not access webcam.")
    exit()

print("SmartVision AI Webcam Detection Started!")
print("Press Q to stop.")

while True:
    success, frame = cap.read()

    if not success:
        print("Could not read webcam frame.")
        break

    # Detect and track objects
    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        verbose=False
    )

    # Draw bounding boxes and labels
    annotated_frame = results[0].plot()

    # Display webcam video
    cv2.imshow("SmartVision AI - Object Detection", annotated_frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release webcam
cap.release()
cv2.destroyAllWindows()

print("Webcam detection stopped.")
