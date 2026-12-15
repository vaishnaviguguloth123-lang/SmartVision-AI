
from ultralytics import YOLO

# Load the pretrained YOLO model
model = YOLO("yolo26n.pt")

# Detect objects in a sample image
results = model.predict(
    source="https://ultralytics.com/images/bus.jpg",
    show=True,
    save=True
)

print("Object detection completed!")
