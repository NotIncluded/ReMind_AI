from PIL import Image, ImageFile
from ultralytics import YOLO
import glob

# Prevent crashes from truncated images in food datasets
ImageFile.LOAD_TRUNCATED_IMAGES = True

# --- 1. LOAD MODELS ---
# Stage 1A: General detector (person, bowl, cup, bottle, spoon, fork)
yolo_general = YOLO("yolo11n.pt")

# Stage 1B: Your custom medication detector
yolo_meds = YOLO("models/yolo_meds.pt")

# Stage 2: Your trained YOLO11-cls Food Classifier (THFOOD-100)
food_model = YOLO("models/yolo_food_cls.pt")


def classify_cropped_food(pil_image, box_coords):
    """Crops the bounding box region and classifies the Thai dish."""
    x1, y1, x2, y2 = map(int, box_coords)
    cropped_img = pil_image.crop((x1, y1, x2, y2))

    result = food_model.predict(cropped_img, verbose=False)[0]
    top_idx = int(result.probs.top1)
    top_conf = float(result.probs.top1conf)

    return result.names[top_idx], top_conf


def analyze_daily_activity(image_path):
    """Runs the 2-stage pipeline and generates a text description."""
    pil_img = Image.open(image_path).convert("RGB")
    w, h = pil_img.size

    # 1. Run General YOLO
    gen_results = yolo_general.predict(image_path, conf=0.35, verbose=False)[0]
    detected_general = {}
    for box in gen_results.boxes:
        cls_name = yolo_general.names[int(box.cls[0])]
        detected_general[cls_name] = box.xyxy[0].tolist()

    # 2. Run Medication YOLO
    med_results = yolo_meds.predict(image_path, conf=0.70, verbose=False)[0]
    detected_meds = [yolo_meds.names[int(box.cls[0])] for box in med_results.boxes]

    # 3. Decision Logic -> Generate Activity Text Description
    utensils = ["spoon", "fork", "knife", "dining table"]
    drink_containers = ["cup", "bottle", "wine glass"]

    # Priority 1: Check if medication is present
    if len(detected_meds) > 0:
        return {
            "activity": "Taking medication",
            "meal_label": None,
            "description": f"Activity logged: Taking medication (detected {detected_meds[0]})."
        }

    # Priority 2: Check if food container or eating utensils are present
    for container in ["bowl"]:
        if container in detected_general:
            dish_name, conf = classify_cropped_food(pil_img, detected_general[container])
            return {
                "activity": "Eating",
                "meal_label": dish_name,
                "description": f"Activity logged: Eating a meal ({dish_name}, {conf*100:.1f}% confidence)."
            }

    if any(u in detected_general for u in utensils):
        dish_name, conf = classify_cropped_food(pil_img, [0, 0, w, h])
        return {
            "activity": "Eating",
            "meal_label": dish_name,
            "description": f"Activity logged: Eating a meal ({dish_name}, {conf*100:.1f}% confidence)."
        }

    # Priority 3: Check if drinking container is present
    if any(d in detected_general for d in drink_containers):
        return {
            "activity": "Drinking",
            "meal_label": "Beverage / Water",
            "description": "Activity logged: Drinking water or a beverage."
        }

    # Priority 4 (Fallback): Close-up food on a flat plate (COCO has no 'plate' class)
    dish_name, conf = classify_cropped_food(pil_img, [0, 0, w, h])
    if conf >= 0.70:
        return {
            "activity": "Eating",
            "meal_label": dish_name,
            "description": f"Activity logged: Eating a meal ({dish_name}, {conf*100:.1f}% confidence)."
        }

    return {
        "activity": "Unknown",
        "meal_label": None,
        "description": "No eating, drinking, or medication activity detected."
    }


# --- TEST IT ---
if __name__ == "__main__":
    for img_path in glob.glob("test_images/*.*"):
        result = analyze_daily_activity(img_path)
        print(f"[{img_path}] -> {result['description']}")