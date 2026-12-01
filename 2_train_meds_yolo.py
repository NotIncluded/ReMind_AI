from ultralytics import YOLO

if __name__ == '__main__':
    # 1. Start from the pre-trained YOLOv11n weights
    model = YOLO("yolo11n.pt")

    # 2. Train on the downloaded medication dataset
    model.train(
        data="datasets/medication/data.yaml", # Path to the dataset's YAML file
        epochs=30,                            # 30 epochs takes ~5-15 mins on your GPU
        imgsz=640,                            # Standard YOLO image size
        batch=16,                             # Fits easily in 12GB VRAM
        device=0,                             # Use your NVIDIA GPU (device 0)
        workers=4,
        amp=False,
        name="yolo_medication"                # Saves to runs/detect/yolo_medication/
    )