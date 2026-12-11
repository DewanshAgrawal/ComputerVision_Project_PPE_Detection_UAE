# PPE Detection in UAE Site Conditions: YOLOv8m vs RT-DETR-L

Detecting hardhats and safety vests (and their absence) on construction sites, under the conditions Gulf cameras actually see: sandstorm haze, noon sun bleaching colours, heat shimmer and hard shadows. The study compares a CNN detector (YOLOv8m) with a transformer detector (RT-DETR-L) in two phases:

1. **Baseline:** both models trained on the Roboflow Construction Site Safety dataset.
2. **UAE conditions:** the same models trained on a larger dataset, adding SHWD helmet and head images and a custom UAE weather augmentation pipeline. Evaluated on the Phase 1 test split and on a UAE-condition copy of it (same images with glare, dust and bleaching applied).

> **Status:** both phases retrained after fixing a label-mapping bug in the first version (see below). Under UAE conditions, Phase 2 RT-DETR-L scores 0.611 mAP50 against 0.551 for Phase 1.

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

Phase 2 asks one question: does training on UAE-style conditions keep the detector working when the camera sees glare, dust and bleached colours?

**Training set (2,521 images):** the 521 Phase 1 images, 1,000 UAE-augmented copies of them made by `src/augment.py` (sun glare and flare, harsh shadow, sandstorm haze, UV bleaching, blur, sensor noise, heat shimmer), and 1,000 SHWD images (helmets and bare heads). Validation and test images are the same as in Phase 1.

![Phase 2 training samples](ppe-detection/results/plots/phase2_training_samples.jpg)
*Top: UAE-augmented training images. Bottom: SHWD images, which label only helmets and heads.*

Both phases were scored on two versions of the same 82 test images:

- **Clean:** the original Roboflow test split.
- **UAE conditions:** every test image gets one harsh-sun effect (overexposure, shadow or flare) and one dust or bleach effect, plus random blur and a warm cast (fixed seed, labels unchanged).

### Test mAP50

| Model | Clean, Phase 1 | Clean, Phase 2 | UAE conditions, Phase 1 | UAE conditions, Phase 2 |
|---|---|---|---|---|
| YOLOv8m | 0.633 | 0.597 | 0.520 | **0.548** |
| RT-DETR-L | **0.680** | 0.656 | 0.551 | **0.611** |

mAP50 by class on the UAE-condition test images, Phase 1 → Phase 2:

| Class | YOLOv8m | RT-DETR-L |
|---|---|---|
| Hardhat | 0.662 → **0.753** | 0.699 → **0.800** |
| NO-Hardhat | 0.395 → **0.430** | 0.418 → **0.459** |
| Safety Vest | 0.650 → **0.663** | 0.629 → **0.681** |
| NO-Safety Vest | 0.371 → 0.347 | 0.457 → **0.504** |

![UAE-condition test examples](ppe-detection/results/plots/uae_condition_examples.jpg)
*Each row: the original test image, the same image under UAE conditions, then Phase 1 and Phase 2 RT-DETR-L predictions on the UAE version (confidence ≥ 0.4). In the washed-out CCTV frame (bottom row) Phase 1 finds almost nothing, while Phase 2 still picks out the workers.*

**What this shows**

- **The UAE augmentation works.** Under harsh conditions, Phase 1 RT-DETR-L drops from 0.680 to 0.551 mAP50. The Phase 2 model keeps 0.611, recovering about half of that loss, and improves on all four classes. YOLOv8m gains too (0.520 → 0.548).
- **The cost is on clean images**, where Phase 2 is slightly worse (RT-DETR-L 0.680 → 0.656). Most of that comes from the vest classes. SHWD labels only helmets and heads, so the vests and torsos in its 1,000 images count as background and push vest scores down.
- **The dataset limits the result.** Roboflow v30 has only 521 training images, and none were taken in the Gulf. A larger set of real UAE site footage with vest labels on every image would likely close the clean-image gap. The cheapest next step is to label the vests in the SHWD images using the Phase 1 model.
- **Which model to use:** Phase 2 RT-DETR-L for outdoor cameras in UAE conditions. Phase 1 RT-DETR-L for clean, well-lit footage.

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
PPE_Detection_UAE.ipynb      Colab notebook that produced the results (Phase 1, Phase 2, UAE stress test)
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

1. Open `PPE_Detection_UAE.ipynb` in Colab on an L4 (or better) GPU.
2. Add your Roboflow API key as a Colab secret named `ROBOFLOW_API_KEY`.
3. For Phase 2, set `SHWD` in the Phase 2 data cell to a folder of SHWD images and YOLO labels.
4. Run the cells top to bottom. Results go to `MyDrive/ppe-retrain-4class-v30/`.

## Datasets

- [Construction Site Safety](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety), Roboflow Universe, version 30 (CC BY 4.0). Version 1 has only 46 Safety Vest boxes in train, so use v30.
- [Safety Helmet Wearing Dataset (SHWD)](https://github.com/njvisionpower/Safety-Helmet-Wearing-Dataset)

## Team

Dewansh Agrawal, Ahmed Alnuaimi, Abdullah Siddiqui. College of Engineering, American University of Sharjah.
