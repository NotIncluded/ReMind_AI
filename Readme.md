# ReMind AI Module — Complete Model, Training & Technical Reference

This document summarizes everything about the AI computer vision module built for **ReMind** during Semester 1: what models are used, how they were trained, how `3_full_pipeline.py` works end-to-end, the engineering problems solved along the way, and what comes next in Semester 2.

---

## 1. System Overview & Core Design Philosophy

* **Goal (Objective 2):** Automatically recognize daily routine activities (*Taking medication*, *Eating*, *Drinking*) and classify Thai meal types from user-captured smartphone photos to reduce manual data entry for older adults (aged 50–80) and caregivers.
* **100% Local Execution (PDPA Compliance):** All model training and inference run locally on PyTorch / Ultralytics YOLO11. No patient meal or medication images are sent to third-party cloud APIs (such as OpenAI or Gemini Vision), complying with Thailand's **Personal Data Protection Act (PDPA)** and avoiding per-image API costs.
* **Safety Boundary (No Medication Classification):** Stage 2 meal classification runs **only** when Stage 1 indicates *Eating*. Medication photos stop at Stage 1 (*Taking medication*) because the team deliberately excluded automated pill/drug identification to ensure safe usage for older adults—keeping the app as a supportive activity logger rather than a clinical verification tool.

---

## 2. Two-Stage Pipeline Architecture (`3_full_pipeline.py`)

Instead of using one monolithic model, ReMind uses a **sequential two-stage architecture**:

```text
[User Photo]
     │
     ▼
┌──────────────────────────────────────────────────────────┐
│ STAGE 1: Activity & Region Detection                     │
│  • Stage 1A: yolo11n.pt (COCO bowls, utensils, drinks)   │
│  • Stage 1B: yolo_meds.pt (custom pills & blister packs) │
│  • Priority Rules: Medication (P1) > Eating/Drinking     │
└────┬─────────────────────────┬───────────────────────────┘
     │                         │
     ├─► If Pills Detected ────┴─► Log: "Taking medication" (STOP — never sent to Stage 2)
     ├─► If Drinkware Only ──────► Log: "Drinking"
     └─► If Eating Cues (or Flat-Plate Fallback ≥ 70%)
                  │
                  ▼
┌──────────────────────────────────────────────────────────┐
│ STAGE 2: Fine-Grained Thai Meal Classification           │
│  • Model: yolo_food_cls.pt (YOLO11s-cls on THFOOD-100)   │
│  • Input: Cropped food container region (or full frame)  │
│  • Output: Top Thai dish class (00–99) + confidence      │
└─────────────────┬────────────────────────────────────────┘
                  │
                  ▼
        [Structured JSON Output]
  { "activity", "meal_label", "description" }
```

### Why Two Stages Instead of One Detector?
1. **Scalability without Bounding-Box Labeling:** Adding a new Thai or everyday dish in Stage 2 only requires dropping images into a new class folder—no manual bounding-box annotation is needed.
2. **Higher Fine-Grained Accuracy:** Stage 2 dedicates 100% of its capacity to distinguishing subtle visual textures between 100 Thai dishes rather than splitting capacity with object localization.
3. **Framework Consistency:** Migrating Stage 2 from `MobileNetV3-Small` to `YOLO11s-cls` unified Stage 1 and Stage 2 under a single Ultralytics YOLO11 codebase, eliminating PyTorch `state_dict` mismatches, class-mapping bugs, and truncated-image loading crashes.

---

## 3. Model Breakdown & Specifications

### Stage 1A: General Eating & Drinking Detector (`yolo11n.pt`)
* **Architecture:** Ultralytics `YOLO11n` (Nano object detector, pretrained on MS COCO).
* **Role:** Detects everyday meal and drink indicators—specifically bowls, utensils (`spoon`, `fork`, `knife`), and drinkware (`cup`, `bottle`, `wine glass`).
* **Known Limitation:** Default MS COCO lacks a `plate` or generic `food` class, which previously caused close-up flat-plate meal photos without visible bowls/utensils to be missed (fixed via the confidence-gated fallback).

### Stage 1B: Custom Medication Detector (`yolo_meds.pt`)
* **Architecture:** Ultralytics `YOLO11n` (custom-trained object detector).
* **Classes:** `pills`, `pack` (blister packs).
* **Hard-Negative Retraining (`add_hard_negatives.py` + `2_train_meds_yolo.py`):**
  * *Problem:* Earlier versions trained only on positive pill images occasionally mistook white rice, chopped garlic, or small food garnishes for pills at lower confidence thresholds (`conf = 0.40`).
  * *Solution:* Added **200 empty-labeled food/bowl images** as hard negatives during retraining and kept Medication at Priority 1.
* **Verified Test Metrics (368-image medication test set):**
  * **mAP50:** `99.5%`
  * **mAP50-95:** `99.0%`
  * **Precision:** `99.7%`
  * **Recall:** `99.5%`
  * **Inference Speed:** `2.2 ms / image` (GPU)
  * *(Note: `pack` had only 2 instances in the validation split, so validation metrics reflect `pills` heavily; class balancing is planned for Semester 2.)*

### Stage 2: Thai Meal Classifier (`yolo_food_cls.pt`)
* **Architecture:** Ultralytics `YOLO11s-cls` (Small image classifier — 86 layers, ~5.57M parameters, 12.3 GFLOPs).
* **Dataset (`THFOOD-100`):**
  * **Total Images:** `53,459` expert-labeled images across **100 Thai dishes** (`00`–`99`), upgraded from the initial `THFOOD-50` + `Food-101` prototype.
  * **Split:** `29,387` train / `10,696` validation / `13,376` held-out test images.
* **Training Configuration (`2_train_food_cls.py`):**
  * **Epochs:** `30`
  * **Input Resolution:** All images resized uniformly to `224 × 224` pixels.
  * **Data Augmentation:** **None implemented yet** in Semester 1 (baseline run on clean resized images; lighting/blur/crop augmentations are scheduled for Semester 2).
* **Verified Test Metrics (13,376-image `THFOOD-100` test set):**
  * **Top-1 Accuracy:** `92.6%`
  * **Top-5 Accuracy:** `99.1%`
  * **Inference Speed:** `0.7 ms / image` (GPU)
  * **Combined End-to-End GPU Speed (Stage 1 + Stage 2):** `~2.9 ms / image`

---

## 4. Hardware, Environment & Engineering Fixes

### Hardware & Software Stack
* **GPU:** NVIDIA GeForce RTX 5060 Ti (`sm_120` Blackwell architecture)
* **OS / Language:** Windows, Python `3.12`
* **Deep Learning Stack:** PyTorch `2.11.0+cu128`, Ultralytics `YOLO11`

### Key Problems Solved During Development
1. **RTX 5060 Ti Compatibility:** Upgraded PyTorch from CUDA `12.4` (`cu124`) to CUDA `12.8` (`cu128`) so PyTorch natively supports the `sm_120` compute capability.
2. **Windows Virtual Memory & DLL Crashes:**
   * Bypassed Windows Smart App Control DLL blocking.
   * Disabled DataLoader `pin_memory` (`PIN_MEMORY=false`) and set `workers=0` to prevent `cudaErrorAlreadyMapped`, Windows pagefile exhaustion (`WinError 1455`), and antivirus file-locking interruptions during 53k-image training.
3. **Flat-Plate Meal Fallback:** Added a confidence-gated fallback so that when Stage 1 detects no pills, drinkware, or bowls/utensils, `yolo_food_cls.pt` evaluates the full frame and logs *Eating a meal* if confidence meets the threshold.

---

## 5. End-to-End Verification Results (`3_full_pipeline.py`)

Validated across **25 local test images** (15 medication photos + 10 eating photos):
* **Medication Detection:** **15 / 15 (100%)** logged as `Taking medication (detected pills)`.
* **Pill False Positives on Food:** **0 / 10 (0%)** after hard-negative retraining.
* **Eating Detection:** **10 / 10 (100%)** logged as `Eating a meal`, including all 6 previously missed flat-plate photos (`R0175`, `R0500`, `R0511`).
* **Real-World Observation:** Benchmark-style Thai food images scored `96.8%–100.0%` confidence, whereas a casual real-world photo (`sample_eats2.jpg`) scored `51.0%`—confirming the need for real-world smartphone fine-tuning and caregiver-editable logs in Semester 2.

---

## 6. Repository Structure & Git Hygiene

```text
ReMind_AI/
├── .gitignore                 # Excludes datasets/, runs/, *.pt, *.cache
├── 1_test_base_yolo.py        # Initial COCO YOLO11n detection test
├── 2_train_food_cls.py        # Trains YOLO11s-cls on THFOOD-100 (30 epochs, 224x224)
├── 2_train_meds_yolo.py       # Trains custom YOLO11n medication detector
├── add_hard_negatives.py      # Generates empty-label hard negatives from food images
├── 3_full_pipeline.py         # End-to-end two-stage inference & JSON output script
└── test_images/               # 25 sample eating & medication images for verification
```

* **Git Best Practice:** Keep `datasets/`, `runs/`, and `.pt` weight files excluded via `.gitignore`. Share trained weights (`yolo_meds.pt` ~5 MB, `yolo_food_cls.pt` ~11 MB) via **GitHub Releases** rather than committing binary weights into Git history.

---

## 7. Semester 1 vs. Semester 2 Scope (Important for Defense)

| Area | Completed in Semester 1 | Planned for Semester 2 |
| :--- | :--- | :--- |
| **Stage 1** | Object/activity detection (`yolo11n.pt` + `yolo_meds.pt`), 200 hard negatives, region cropping, flat-plate fallback. *(No standalone Stage 1 dish classification experiments yet.)* | Unified 3-class Stage 1 detector (`food`, `drink`, `medication`), blister-pack (`pack`) class balancing, full Stage 1 precision/recall/FP benchmark (Tasks 1.1 & 1.3). |
| **Stage 2** | 30-epoch `yolo11s-cls` on `THFOOD-100` (`224×224`, no augmentation yet) achieving `92.6%` Top-1 / `99.1%` Top-5. | Merge 15–25 everyday non-Thai/home dishes (from `Food-101`/`UEC-Food256`), add lighting/blur/angle data augmentation, map class IDs `00–99` to Thai/English dish names (Task 1.1). |
| **Integration & Testing** | Local standalone script (`3_full_pipeline.py`) tested on 25 sample images. | Wrap AI pipeline into a REST API service connected to the backend/Android app, measure end-to-end latency, and test with real user smartphone photos + caregiver review UI (Tasks 1.2 & 1.3). |