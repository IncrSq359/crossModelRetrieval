import sys
import argparse
import torch
from torchao.quantization import quantize_, Int8WeightOnlyConfig
from pathlib import Path
from src.evaluate import evaluate
from src.data import CreateDataset, val_transform
from src.model import load_bert, load_convnext
from src.model.DualTower import DualTowerModel
from src.train import (VAL_FLICKR_CSV_PATH, VAL_FLICKR_IMG_PATH,
                       VAL_COCO_CSV_PATH, VAL_COCO_IMG_PATH, fmt_metrics)
from src.utils.hf_local import load_tokenizer
from src.utils.log import _Tee
from src.utils.env_check import pick_amp, resolve_workers, pick_device
import time
PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT/"output"/"dual_tower"/"best_20261130_061637_coco01.pt"
CONVNEXT_PATH = PROJECT_ROOT / "data" / "raw" / "convnext_tiny_1k_224_ema.pth"
OUT_DIR = PROJECT_ROOT/"output"/"dual_tower"


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--quantize", action="store_true")
    p.add_argument("--data", type=str, default="flickr")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--run-name", type=str, default="")
    p.add_argument(
        "--amp", choices=["auto", "bf16", "fp16", "none"], default="auto")
    p.add_argument("--workers", type=int, default=-
                   1, help="-1 表示自动（Windows 0，其它 8）")
    args = p.parse_args(argv)
    return args


def eval(args, size, batch_size=256, quantize=False, data="flickr", device="cuda"):
    device = pick_device(args.device)
    amp_type = pick_amp(args.amp, device)
    workers = resolve_workers(args.workers)
    if (data == "flickr"):
        csv_path = VAL_FLICKR_CSV_PATH
        images_path = VAL_FLICKR_IMG_PATH
    else:
        csv_path = VAL_COCO_CSV_PATH
        images_path = VAL_COCO_IMG_PATH
    tokenizer = load_tokenizer(use_fast=True)
    ds = CreateDataset(csv_path, images_path, val_transform(),
                       tokenizer, 32, pretokenize=True)
    size = min(5000, size)
    batch_size = min(batch_size,size)
    print(f"测试数据集:{data},规模:{size}")
    # model
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    bert = load_bert()
    convnext = load_convnext(CONVNEXT_PATH)
    model = DualTowerModel(convnext, bert, 512, False).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    #eval
    t0 = time.perf_counter()
    metrics = evaluate(model, ds, images_path,
                       batch_size, device, amp_dtype=amp_type, workers=workers, max_images=size)
    eval_time = time.perf_counter()-t0
    print(f"  [origin]time:{eval_time}  " + fmt_metrics(metrics))
    if quantize:
        quantize_(model, Int8WeightOnlyConfig())
        t0 = time.perf_counter()
        metrics = evaluate(model, ds, images_path,
                    batch_size, device, amp_dtype=amp_type, workers=workers, max_images=size)
        eval_time = time.perf_counter()-t0
        print(f"  [quantize]time:{eval_time}  " + fmt_metrics(metrics))


def main(argv=None):
    args = parse_args(argv)
    tag = time.strftime("%Y%m%d_%H%M%S")

    if (args.run_name):
        tag = f"{tag}_{args.run_name}"
    out_dir = OUT_DIR/f"eval_{tag}.log"
    old_out, old_err = sys.stdout, sys.stderr
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    out_file = open(out_dir, "a", encoding="utf-8", buffering=1)
    sys.stdout = _Tee(old_out, out_file)
    sys.stderr = _Tee(old_err, out_file)
    print(f"args:{args}")
    try:
        eval(args,args.size, args.batch_size, args.quantize, args.data, args.device)
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        sys.stdout, sys.stderr = old_out, old_err
        if out_file is not None:
            out_file.close()


if __name__ == "__main__":
    main()
