#!/usr/bin/env python3
"""
build_dataset.py — Build a clean 4-class PPE dataset from the Roboflow export
(and optionally SHWD + background images), remapping every label BY NAME.

Why this script exists
----------------------
The first version of this project assumed the Roboflow export used the
10-class Kaggle ordering (Hardhat, Mask, NO-Hardhat, ...). The export actually
has 25 classes in alphabetical order (Excavator, Gloves, Hardhat, Ladder, ...),
so class IDs were read under the wrong names, and a "clean-up" step deleted
every box with ID >= 10 (cones, vests, vehicles). This script never trusts a
class ID: it reads the source's own class list and maps names to targets.

Target classes:
    0 Hardhat   1 NO-Hardhat   2 Safety Vest   3 NO-Safety Vest

Usage:
    # Phase 1: Roboflow only
    python src/build_dataset.py --roboflow data/construction_site_safety --out data/ppe4_p1

    # Phase 2: + SHWD helmets/heads + background (negative) images
    python src/build_dataset.py --roboflow data/construction_site_safety --out data/ppe4_p2 \\
        --shwd data/shwd --negatives data/negatives
"""

import argparse
import random
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TARGET = ["Hardhat", "NO-Hardhat", "Safety Vest", "NO-Safety Vest"]
SHWD_MAP = {"helmet": "Hardhat", "hat": "Hardhat", "head": "NO-Hardhat"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def load_names(yaml_path: Path) -> list:
    cfg = yaml.safe_load(yaml_path.read_text())
    names = cfg["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    return list(names)


def remap_roboflow(src: Path, out: Path, counts: dict) -> None:
    src_names = load_names(src / "data.yaml")
    missing = [t for t in TARGET if t not in src_names]
    if missing:
        sys.exit(f"Source data.yaml has no class named {missing}. Names found: {src_names}")
    id_map = {i: TARGET.index(n) for i, n in enumerate(src_names) if n in TARGET}
    print(f"Roboflow export: {len(src_names)} classes. Kept: "
          + ", ".join(f"{i}:{src_names[i]}->{TARGET[t]}" for i, t in id_map.items()))

    for split in ("train", "valid", "test"):
        img_dir, lbl_dir = src / split / "images", src / split / "labels"
        if not img_dir.exists():
            continue
        o_img, o_lbl = out / split / "images", out / split / "labels"
        o_img.mkdir(parents=True, exist_ok=True)
        o_lbl.mkdir(parents=True, exist_ok=True)
        for img in img_dir.iterdir():
            if img.suffix.lower() not in IMG_EXT:
                continue
            lines = []
            lbl = lbl_dir / (img.stem + ".txt")
            if lbl.exists():
                for line in lbl.read_text().splitlines():
                    parts = line.split()
                    if len(parts) == 5 and int(parts[0]) in id_map:
                        t = id_map[int(parts[0])]
                        lines.append(" ".join([str(t)] + parts[1:]))
                        counts[split][TARGET[t]] += 1
            shutil.copy2(img, o_img / ("rf_" + img.name))
            (o_lbl / ("rf_" + img.stem + ".txt")).write_text("\n".join(lines))


def voc_to_yolo(xml_path: Path, img_path: Path) -> list:
    with Image.open(img_path) as im:
        w, h = im.size
    lines = []
    for obj in ET.parse(xml_path).getroot().findall("object"):
        name = SHWD_MAP.get(obj.find("name").text.strip().lower())
        if name is None:
            continue
        bb = obj.find("bndbox")
        x1, y1, x2, y2 = (float(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        lines.append(f"{TARGET.index(name)} {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} "
                     f"{(x2-x1)/w:.6f} {(y2-y1)/h:.6f}")
    return lines


def add_shwd(src: Path, out: Path, counts: dict, max_images: int, seed: int) -> None:
    xmls = {p.stem: p for p in src.rglob("*.xml")}
    imgs = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXT and p.stem in xmls)
    random.Random(seed).shuffle(imgs)
    if max_images:
        imgs = imgs[:max_images]
    cut = int(len(imgs) * 0.85)   # SHWD goes to train/valid only; test stays Roboflow
    for split, part in (("train", imgs[:cut]), ("valid", imgs[cut:])):
        o_img, o_lbl = out / split / "images", out / split / "labels"
        for img in part:
            lines = voc_to_yolo(xmls[img.stem], img)
            for l in lines:
                counts[split][TARGET[int(l.split()[0])]] += 1
            shutil.copy2(img, o_img / ("shwd_" + img.name))
            (o_lbl / ("shwd_" + img.stem + ".txt")).write_text("\n".join(lines))
    print(f"SHWD: added {cut} train / {len(imgs) - cut} valid images")


def add_negatives(src: Path, out: Path) -> None:
    o_img, o_lbl = out / "train" / "images", out / "train" / "labels"
    n = 0
    for img in src.iterdir():
        if img.suffix.lower() in IMG_EXT:
            shutil.copy2(img, o_img / ("bg_" + img.name))
            (o_lbl / ("bg_" + img.stem + ".txt")).write_text("")
            n += 1
    print(f"Negatives: added {n} empty-label images to train")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roboflow", required=True, help="Roboflow YOLOv8 export folder (contains data.yaml)")
    ap.add_argument("--out", required=True, help="Output dataset folder")
    ap.add_argument("--shwd", help="SHWD folder (VOC XML + JPEG)")
    ap.add_argument("--shwd-max", type=int, default=0, help="Cap on SHWD images (0 = all)")
    ap.add_argument("--negatives", help="Folder of PPE-free images to add with empty labels")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    src = (PROJECT_ROOT / a.roboflow).resolve()
    out = (PROJECT_ROOT / a.out).resolve()
    if out.exists():
        shutil.rmtree(out)
    counts = {s: Counter() for s in ("train", "valid", "test")}

    remap_roboflow(src, out, counts)
    if a.shwd:
        add_shwd((PROJECT_ROOT / a.shwd).resolve(), out, counts, a.shwd_max, a.seed)
    if a.negatives:
        add_negatives((PROJECT_ROOT / a.negatives).resolve(), out)

    yaml_path = PROJECT_ROOT / "configs" / f"{out.name}.yaml"
    yaml_path.write_text(yaml.safe_dump({
        "path": out.as_posix(), "train": "train/images", "val": "valid/images",
        "test": "test/images", "nc": len(TARGET), "names": TARGET}, sort_keys=False))

    print(f"\nBoxes per class (written to {yaml_path.relative_to(PROJECT_ROOT)}):")
    print(f"  {'class':<16}" + "".join(f"{s:>8}" for s in counts))
    for t in TARGET:
        print(f"  {t:<16}" + "".join(f"{counts[s][t]:>8}" for s in counts))


if __name__ == "__main__":
    main()
