"""把 COCO2017 的 captions JSON 转成项目统一使用的 CSV。

用法（在项目根目录）：

    python -m src.data.prepare_COCO            # 生成 train + val 两个 CSV
    python -m src.data.prepare_COCO --verify   # 只校验产出，不重写

输入（需自行下载，不入库）：
    data/COCO2017/annotations/captions_train2017.json
    data/COCO2017/annotations/captions_val2017.json

输出（与 Flickr30k 一样都放在 data/annotations/ 下，train.py 的默认路径与之对应）：
    data/annotations/captions_train2017.csv   ~118287 张图 / ~591753 条 caption
    data/annotations/captions_val2017.csv        5000 张图 /  ~25010 条 caption

CSV 列：filename, img_id, id, caption
    filename 形如 000000123456.jpg（COCO 的 12 位补零文件名）
    img_id 与 id 都是 COCO 原始整数 id
"""

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "COCO2017"
CAPTION_DIR = DATA_DIR / "annotations"

TRAIN_JSON_PATH = CAPTION_DIR / "captions_train2017.json"
VAL_JSON_PATH = CAPTION_DIR / "captions_val2017.json"

OUT_DIR = PROJECT_ROOT / "data" / "annotations"
TRAIN_CSV_PATH = OUT_DIR / "captions_train2017.csv"
VAL_CSV_PATH = OUT_DIR / "captions_val2017.csv"

# 官方规模，用于产出后核对
EXPECTED = {
    "train": {"images": 118287, "captions": 591753},
    "val": {"images": 5000, "captions": 25010},
}


def _write_one(json_path: Path, csv_path: Path, split: str) -> tuple:
    """把一个 split 的 captions JSON 转成 CSV。

    Returns:
        (图片数, caption 数)
    """
    if not json_path.is_file():
        sys.exit(
            f"[缺少输入] 找不到 {json_path}\n"
            "  COCO2017 的标注需要单独下载（不入库），放到 "
            f"{CAPTION_DIR} 下即可：\n"
            "    http://images.cocodataset.org/annotations/annotations_trainval2017.zip\n"
        )

    print(f"[{split}] 读取 {json_path.name} ...")
    with open(json_path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    annotations = obj.get("annotations", [])
    images = obj.get("images", [])

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    n_caption = 0
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "img_id", "id", "caption"])
        writer.writeheader()
        for ann in annotations:
            img_id = ann["image_id"]
            writer.writerow({
                "filename": str(img_id).zfill(12) + ".jpg",
                "img_id": img_id,
                "id": ann["id"],
                "caption": ann["caption"],
            })
            n_caption += 1
            if n_caption % 50000 == 0:
                print(f"     已写入 {n_caption} 条 caption")

    n_image = len({ann["image_id"] for ann in annotations})
    expect = EXPECTED[split]
    mark_i = "OK" if n_image == expect["images"] else "!!"
    mark_c = "OK" if n_caption == expect["captions"] else "!!"
    print(f"[{split}] 完成 -> {csv_path}")
    print(f"[{split}]   图片 {n_image}（期望 {expect['images']}）[{mark_i}]"
          f"  caption {n_caption}（期望 {expect['captions']}）[{mark_c}]"
          f"  json 内 images 字段 {len(images)}")
    return n_image, n_caption


def annotate() -> None:
    """生成 train + val 两个 CSV。"""
    print("生成标准化 CSV")
    _write_one(TRAIN_JSON_PATH, TRAIN_CSV_PATH, "train")
    _write_one(VAL_JSON_PATH, VAL_CSV_PATH, "val")


def verify() -> None:
    """核对已产出的 CSV 与官方规模是否一致。"""
    ok = True
    for split, csv_path in (("train", TRAIN_CSV_PATH), ("val", VAL_CSV_PATH)):
        if not csv_path.is_file():
            print(f"[{split}] 缺少 {csv_path}")
            ok = False
            continue
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        n_caption = len(rows)
        n_image = len({r["img_id"] for r in rows})
        expect = EXPECTED[split]
        good = (n_image == expect["images"] and n_caption == expect["captions"])
        ok = ok and good
        print(f"[{split}] 图片 {n_image}/{expect['images']}  "
              f"caption {n_caption}/{expect['captions']}  [{'OK' if good else '!!'}]")

    # 图片目录（训练时才会用到，缺失只告警不中断）
    for name in ("train2017", "val2017"):
        d = DATA_DIR / name
        if d.is_dir() and any(d.iterdir()):
            print(f"[images] {d} 在位")
        else:
            print(f"[images][warn] {d} 不存在或为空：训练/评估时会读不到图")

    if not ok:
        sys.exit("校验失败：CSV 规模与官方不一致，请重新运行 annotate")


def main() -> None:
    p = argparse.ArgumentParser(description="COCO2017 captions -> CSV")
    p.add_argument("--verify", action="store_true", help="只校验产出，不重写")
    args = p.parse_args()
    if args.verify:
        verify()
    else:
        annotate()


if __name__ == "__main__":
    main()
