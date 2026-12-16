#!/usr/bin/env python3
"""
SigmaFOD-TileNPU — Google Colab / Kaggle (CUDA T4/P100) YOLOX-Nano-Lite Fine-Tuning & ONNX Export Rehberi.

Bu betik, TexasInstruments/edgeai-yolox (Apache-2.0) deposunu kullanarak
6 sinifli FOD veri setinde YOLOX-Nano-Lite (416x416) modelini egitir ve
TI TIDL SDK 11.0 ile %100 uyumlu statik batch=1 Opset-11 ONNX ciktisi uretir.

Colab / Kaggle kullanim adimlari:
  1. !git clone --depth 1 https://github.com/TexasInstruments/edgeai-yolox.git
  2. !cd edgeai-yolox && pip install -r requirements.txt && pip install -e . --no-build-isolation
  3. Veri setini COCO JSON formatina cevirip `datasets/fod/` altina yerlestirin
     (veya `python3 training/train_yolox_colab.py --make-coco --yolo-root dataset_work --out datasets/fod`).
  4. Egitim:
     python3 edgeai-yolox/tools/train.py -f training/yolox_nano_lite_fod_exp.py -d 1 -b 32 --fp16 -c yolox_nano_ti_lite.pth
  5. Statik Opset-11 ONNX export (TIDL uyumlu):
     python3 edgeai-yolox/tools/export_onnx.py --output-name yolox_fod.onnx -f training/yolox_nano_lite_fod_exp.py -c best_ckpt.pth --opset 11 --no-onnxsim
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

CLASSES = ["bolt_nut", "washer", "wire_metal", "clamp_tool", "plastic_debris", "stone_fod"]


def yolo_split_to_coco_json(img_dir: Path, lbl_dir: Path, out_json: Path) -> None:
    images = []
    annotations = []
    ann_id = 1
    categories = [{"id": i, "name": name} for i, name in enumerate(CLASSES)]

    for img_id, img_path in enumerate(sorted(img_dir.glob("*.jpg")), 1):
        with Image.open(img_path) as im:
            w, h = im.size
        images.append({"id": img_id, "file_name": img_path.name, "width": w, "height": h})

        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = int(float(parts[0]))
            cx, cy, bw, bh = map(float, parts[1:5])
            x1 = (cx - bw * 0.5) * w
            y1 = (cy - bh * 0.5) * h
            pw = bw * w
            ph = bh * h
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cls_id,
                    "bbox": [round(x1, 2), round(y1, 2), round(pw, 2), round(ph, 2)],
                    "area": round(pw * ph, 2),
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps({"images": images, "annotations": annotations, "categories": categories}),
        encoding="utf-8",
    )
    print(f"COCO JSON yazildi: {out_json} ({len(images)} goruntu, {len(annotations)} etiket)")


def write_exp_file(out_path: Path, data_dir: str) -> None:
    exp_code = f'''#!/usr/bin/env python3
import os
from yolox.exp import Exp as MyExp

class Exp(MyExp):
    def __init__(self):
        super().__init__()
        self.depth = 0.33
        self.width = 0.25
        self.act = "relu"            # TI AM67A C7x-MMA INT8 dostu (SiLU yerine ReLU)
        self.input_size = (416, 416)
        self.test_size = (416, 416)
        self.num_classes = {len(CLASSES)}
        self.data_dir = "{data_dir}"
        self.train_ann = "instances_train.json"
        self.val_ann = "instances_val.json"
        self.max_epoch = 60
        self.no_aug_epochs = 10
        self.warmup_epochs = 3
        self.data_num_workers = 4
        self.eval_interval = 5
        self.exp_name = "yolox_nano_lite_fod"
'''
    out_path.write_text(exp_code, encoding="utf-8")
    print(f"YOLOX-Nano-Lite Exp dosyasi yazildi: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLOX-Nano-Lite COCO donusturucu ve Exp uretici")
    parser.add_argument("--yolo-root", type=Path, required=True, help="prepare_dataset.py ciktisi (dataset_work)")
    parser.add_argument("--out", type=Path, default=Path("datasets/fod"))
    parser.add_argument("--exp-out", type=Path, default=Path("training/yolox_nano_lite_fod_exp.py"))
    args = parser.parse_args()

    for split in ("train", "val"):
        yolo_split_to_coco_json(
            args.yolo_root / split / "images",
            args.yolo_root / split / "labels",
            args.out / "annotations" / f"instances_{split}.json",
        )
    write_exp_file(args.exp_out, str(args.out))


if __name__ == "__main__":
    main()
