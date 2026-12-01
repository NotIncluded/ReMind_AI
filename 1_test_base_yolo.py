from ultralytics import YOLO

# 1. Load pre-trained YOLOv11 nano model (downloads automatically on first run)
model = YOLO("yolo11n.pt")

# 2. Run detection on a sample image and save the visual result with boxes
results = model.predict(source="test_images/sample_eating.jpg", save=True, conf=0.4)

# 3. Print what YOLO found
for result in results:
    for box in result.boxes:
        class_id = int(box.cls[0])
        class_name = model.names[class_id]
        confidence = float(box.conf[0])
        # Coordinates: x1, y1 (top-left) to x2, y2 (bottom-right)
        coords = box.xyxy[0].tolist()
        print(f"Detected: {class_name} ({confidence:.2f}) at {coords}")