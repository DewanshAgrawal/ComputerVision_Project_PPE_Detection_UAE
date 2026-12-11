# PPE Detection in UAE Site Conditions: YOLOv8m vs RT-DETR-L

Detecting hardhats and safety vests (and their absence) on construction sites, under the conditions Gulf cameras actually see: sandstorm haze, noon sun bleaching colours, heat shimmer and hard shadows. The study compares a CNN detector (YOLOv8m) with a transformer detector (RT-DETR-L) in two phases:

1. **Baseline:** both models trained on the Roboflow Construction Site Safety dataset.
2. **Data-centric:** the same models trained on a larger dataset, adding SHWD helmet and head images and a custom UAE weather augmentation pipeline. Evaluated on the same test split as Phase 1.

> **Status:** both phases retrained after fixing a label-mapping bug in the first version (see below). Results are on the same held-out test split.

## Classes

| ID | Class | Meaning |
|---|---|---|
| 0 | Hardhat | Worker wearing a hardhat |
| 1 | NO-Hardhat | Bare head (violation) |
| 2 | Safety Vest | Worker wearing a hi-vis vest |
| 3 | NO-Safety Vest | Worker without a vest (violation) |

## Phase 1 results

Roboflow Construction Site Safety **v30**, remapped by name to 4 classes: 521 train, 114 validation and 82 test images. Both models were trained for 50 epochs at 640 px (seed 42) on one NVIDIA L4. Scores are on the held-out **test** split.

| Model | mAP50 | mAP50-95 | Precision | Recall | Inference (ms/img, L4) |
|---|---|---|---|---|---|
| YOLOv8m | 0.633 | 0.388 | 0.805 | 0.588 | 5.9 |
| RT-DETR-L | **0.680** | **0.412** | **0.845** | **0.602** | 15.5 |

mAP50 by class:

| Class | Test boxes | YOLOv8m | RT-DETR-L |
|---|---|---|---|
| Hardhat | 110 | 0.789 | 0.827 |
| NO-Hardhat | 41 | 0.501 | 0.514 |
| Safety Vest | 61 | 0.663 | 0.745 |
| NO-Safety Vest | 90 | 0.580 | 0.634 |

**Example output (test split, unedited Ultralytics plots)**

![Ground truth vs RT-DETR-L predictions on test images](ppe-detection/results/plots/test_predictions_rtdetr.jpg)

Left: the hand-labelled boxes. Right: what RT-DETR-L predicts, with confidence scores. It finds most hardhats and vests, including small, distant workers. Its misses are visible too: the worker in camouflage (top middle) and the worker with the shovel (bottom left) are not flagged.

<details>
<summary>YOLOv8m predictions and confusion matrices</summary>

![YOLOv8m predictions on test images](ppe-detection/results/plots/test_predictions_yolov8m.jpg)

| RT-DETR-L | YOLOv8m |
|---|---|
| ![RT-DETR-L normalised confusion matrix](ppe-detection/results/plots/confusion_rtdetr.png) | ![YOLOv8m normalised confusion matrix](ppe-detection/results/plots/confusion_yolov8m.png) |

The "background" row shows missed objects. NO-Hardhat is missed most often (27% for RT-DETR-L, 34% for YOLOv8m).

</details>

**Findings**

- RT-DETR-L is more accurate on every class (+0.047 mAP50 overall), but YOLOv8m is about 2.6x faster. For real-time CCTV on edge hardware, YOLOv8m is the practical choice; for offline audit of recorded footage, RT-DETR-L.
- Both models detect PPE that is present (hardhats, vests) much better than PPE that is missing. The violation classes have lower recall, which is the error that matters most on a site.
- The training set is small (521 images), so these numbers are a baseline, not a ceiling.

## Phase 2 results

Training set: the 521 Phase 1 images, plus 1,000 SHWD images (helmets and bare heads only) and 1,000 UAE-weather augmented copies of the Roboflow images (2,521 in total). Validation and test splits are unchanged, so the numbers compare directly with Phase 1.

| Model | Phase 1 mAP50 | Phase 2 mAP50 | Change |
|---|---|---|---|
| YOLOv8m | 0.633 | 0.597 | -0.036 |
| RT-DETR-L | 0.680 | 0.656 | -0.024 |

mAP50 by class, Phase 1 → Phase 2:

| Class | YOLOv8m | RT-DETR-L |
|---|---|---|
| Hardhat | 0.789 → **0.840** | 0.827 → **0.849** |
| NO-Hardhat | 0.501 → 0.476 | 0.514 → 0.518 |
| Safety Vest | 0.663 → 0.685 | 0.745 → 0.641 |
| NO-Safety Vest | 0.580 → 0.386 | 0.634 → 0.615 |

**What this shows**

- SHWD did what it was meant to for helmets: Hardhat improved for both models.
- Overall, Phase 2 made both models slightly **worse**, and the vest classes took the hit (YOLOv8m NO-Safety Vest fell by 0.19). SHWD labels only helmets and heads, so every vest and bare torso in its 1,000 images is unlabelled. The model learns to treat them as background, which suppresses vest detections.
- Lesson: mixing in a partially labelled dataset helps the labelled classes and hurts the rest. A fix would be to pseudo-label vests in the SHWD images with the Phase 1 model, or to use only the SHWD crops around heads.
- Phase 1 RT-DETR-L remains the best model (0.680 mAP50).

## UAE augmentation pipeline

Built with Albumentations in `src/augment.py`:

| Transform | Simulates |
|---|---|
| Sandstorm overlay (custom) | Khamseen dust haze with a warm ochre cast |
| Sun bleach (custom) | Noon sun washing out hardhat and vest colours |
| Grid distortion | Heat shimmer over hot asphalt |
| Random shadow | Hard directional shadows from scaffolding |
| Sun flare, fog, rain, blur, noise, cutout | Glare, low visibility, camera artefacts, occlusion |

## Lessons from the first run

The first version read class IDs under the wrong names. The Roboflow export has 25 classes in alphabetical order (`Excavator, Gloves, Hardhat, Ladder, ...`), but the config assumed the 10-class Kaggle ordering (`Hardhat, Mask, NO-Hardhat, ...`). Excavators were scored as "Hardhat", and a clean-up step deleted every box with an ID of 10 or more, which removed the cones, vests and vehicles. In Phase 2, SHWD helmets and heads were then merged into the wrong classes.

The fix is `src/build_dataset.py`. It never trusts a class ID: it reads each source's own class list, maps labels **by name** to the four target classes, and prints a per-class box count for every split so a mismatch shows up before training.

## Repository structure

```
PPE_Detection_UAE.ipynb      Colab notebook that runs the full study end to end
ppe-detection/
  configs/                   Dataset YAMLs (generated by build_dataset.py)
  data/download_dataset.py   Roboflow downloader
  src/build_dataset.py       Name-based label remapping; merges SHWD and background images
  src/augment.py             UAE augmentation pipeline (demo grid or offline generation)
  src/train.py               Unified training CLI for YOLOv8 and RT-DETR
  src/evaluate.py            Test-set evaluation to CSV
  src/compare.py             Comparison plots and FPS benchmark
  src/visualize.py           Ground truth vs YOLO vs RT-DETR prediction grid
```

## How to run

1. Copy this repo to Google Drive at `MyDrive/ppe-detection`.
2. In Colab, add your Roboflow API key as a secret named `ROBOFLOW_API_KEY`.
3. Open `PPE_Detection_UAE.ipynb` on an L4 (or better) GPU and run the cells top to bottom.

## Datasets

- [Construction Site Safety](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety), Roboflow Universe, version 30 (CC BY 4.0). Version 1 has only 46 Safety Vest boxes in train, so use v30.
- [Safety Helmet Wearing Dataset (SHWD)](https://github.com/njvisionpower/Safety-Helmet-Wearing-Dataset)

## Team

Dewansh Agrawal, Ahmed Alnuaimi, Abdullah Siddiqui. College of Engineering, American University of Sharjah.
