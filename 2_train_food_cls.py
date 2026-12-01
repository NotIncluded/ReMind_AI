import os
os.environ["PIN_MEMORY"] = "false"  # Stops the Windows CUDA pin_memory crash

import torch
from ultralytics import YOLO

# if __name__ == "__main__":
#     # Load your Epoch 3 weights so you don't lose progress, but with faster settings
#     model = YOLO("runs/classify/yolo_food_cls-4/weights/last.pt")
#     model.train(
#         data="datasets/remind_food",
#         epochs=27,                  # Remaining epochs (since 3 are already done)
#         imgsz=224,
#         batch=64,                   # Back up to 64 now that the game is closed
#         device=0,
#         workers=4,                  # Safe sweet spot for Windows RAM
#         name="yolo_food_cls_full"
#     )

if __name__ == "__main__":
    model = YOLO("runs/classify/yolo_food_cls_full/weights/last.pt")
    model.train(resume=True)