import os
import glob
import random
import shutil

FOOD_TRAIN_DIR = "datasets/remind_food/train"
MED_IMG_DIR = "datasets/medication/train/images"
MED_LBL_DIR = "datasets/medication/train/labels"
NUM_NEGATIVES = 200

# Collect all food images across all 100 classes
all_food_imgs = glob.glob(os.path.join(FOOD_TRAIN_DIR, "*", "*.jpg"))
selected = random.sample(all_food_imgs, min(NUM_NEGATIVES, len(all_food_imgs)))

for i, img_path in enumerate(selected):
    new_name = f"neg_food_{i:04d}"
    shutil.copy(img_path, os.path.join(MED_IMG_DIR, f"{new_name}.jpg"))
    # Create an empty .txt label file (tells YOLO: "zero pills in this image")
    open(os.path.join(MED_LBL_DIR, f"{new_name}.txt"), "w").close()

print(f"Added {len(selected)} food images as hard negatives to datasets/medication/train/")