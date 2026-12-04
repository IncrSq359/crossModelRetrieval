"""线上口径评估：小批量查询 对 全量图库。

图库 embedding 走磁盘缓存（首跑生成，之后直接加载）；查询按线上节奏逐批计时，
报告批耗时、每请求成本与吞吐。

    python eval.py --data coco --gallery-split train --query-size 64
    python eval.py --data coco --gallery-split val --task i2t
    python eval.py --data coco --task both --compare-quant
    python eval.py --data flickr --gallery-limit 256 --query-size 32   # 本机冒烟
"""

import argparse
import sys
import time
from pathlib import Path

import torch

from src.data import (gallery_filenames, read_rows)
from src.infer import (build_backend, i2t_spec, print_quant_delta, print_report,
                       quantize_weight_only, t2i_spec, trt_available)
from src.model.model import load_dual_tower
from src.train import (PROJECT_ROOT, TRAIN_CSV_PATH, TRAIN_IMG_PATH,
                       VAL_COCO_CSV_PATH, VAL_COCO_IMG_PATH,
                       VAL_FLICKR_CSV_PATH, VAL_FLICKR_IMG_PATH)
from src.utils.env_check import pick_amp, pick_device, resolve_workers
from src.utils.hf_local import load_tokenizer
from src.utils.log import _Tee

MODEL_PATH = PROJECT_ROOT / "output" / \
    "dual_tower" / "best_20261130_061637_coco01.pt"
CONVNEXT_PATH = PROJECT_ROOT / "data" / "raw" / "convnext_tiny_1k_224_ema.pth"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="线上口径：小批量查询 对 全量图库")
    p.add_argument("--data", choices=["coco", "flickr"], default="coco")
    p.add_argument("--gallery-split", choices=["train", "val"], default="train",
                   help="coco 图库用 train2017 还是 val2017（测试集）")
    p.add_argument("--gallery-limit", type=int, default=0, help="图库图片数，0=全量")
    p.add_argument("--task", choices=["t2i", "i2t", "both"], default="t2i",
                   help="t2i=文本查图；i2t=图查文本（含 JPEG 解码开销）")
    p.add_argument("--query-size", type=int, default=64,
                   help="查询条数：t2i 是 caption 数，i2t 是图片数")
    p.add_argument("--query-from", choices=["auto", "val", "train"], default="auto",
                   help="t2i 查询取自哪个划分；auto=与图库一致（这样才有召回）")
    p.add_argument("--batch-sizes", default="1,8,32", help="查询批大小，逗号分隔")
    p.add_argument("--repeats", type=int, default=1, help="查询集重复轮数")
    p.add_argument("--backend", choices=["auto", "eager", "compile", "tensorrt"],
                   default="auto")
    p.add_argument("--gallery-batch", type=int, default=128)
    p.add_argument("--max-len", type=int, default=32)
    p.add_argument("--workers", type=int, default=-1)
    p.add_argument("--decode", choices=["gpu", "cpu"], default="gpu")
    p.add_argument("--decode-threads", type=int, default=4,
                   help="GPU 解码时的并发线程数，1 表示串行")
    p.add_argument("--decode-workers", type=int, default=0,
                   help="CPU 解码的子进程数，>0 时与 GPU 编码重叠")
    p.add_argument("--qps-target", type=float, default=0.0,
                   help=">0 时改用端到端到达模拟，输出单请求 P50/P99")
    p.add_argument("--duration", type=float, default=5.0,
                   help="端到端模拟时长（秒），请求数 = qps-target * duration")
    p.add_argument("--max-wait-ms", type=float, default=20.0,
                   help="端到端模拟的攒批等待上限")
    p.add_argument("--pad-batch", type=int, default=0,
                   help="把每批补齐到这个倍数的固定尺寸；0=关闭")
    p.add_argument("--torch-threads", type=int, default=1,
                   help="PyTorch 的 CPU 线程数，推理场景建议 1")
    p.add_argument("--quantize", action=argparse.BooleanOptionalAction, default=False,
                   help="只跑量化后的模型")
    p.add_argument(
        "--trt-quant", choices=["none", "int8", "fp8"], default="none")
    p.add_argument("--calib-size", type=int, default=256,
                   help="校准图片数")
    p.add_argument("--compare-quant", action=argparse.BooleanOptionalAction,
                   default=False, help="同一批查询跑原样与量化两份并对比")
    p.add_argument("--rebuild-cache", action=argparse.BooleanOptionalAction,
                   default=False)
    p.add_argument(
        "--amp", choices=["auto", "bf16", "fp16", "none"], default="auto")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out-dir", default=str(PROJECT_ROOT / "output"),
                   help="日志与图库缓存的根目录")
    p.add_argument("--run-name", default="")
    return p.parse_args(argv)


def _pick(data, split):
    """按数据集与划分返回 (标注 csv, 图片目录)。"""
    if data == "coco":
        return ((TRAIN_CSV_PATH, TRAIN_IMG_PATH) if split == "train"
                else (VAL_COCO_CSV_PATH, VAL_COCO_IMG_PATH))
    return VAL_FLICKR_CSV_PATH, VAL_FLICKR_IMG_PATH


def run(args):
    # 主线程只负责发 CUDA kernel，不需要多核；线程池开满会和解码子进程抢 CPU
    torch.set_num_threads(args.torch_threads)
    device = pick_device(args.device)
    amp = pick_amp(args.amp, device)
    query_from = args.gallery_split if args.query_from == "auto" else args.query_from
    csv_path, images_path = _pick(args.data, args.gallery_split)
    query_csv, _ = _pick(args.data, query_from)
    if not Path(csv_path).is_file():
        raise SystemExit(f"缺少图库标注 {csv_path}；COCO 只在云端，本机请用 --data flickr")

    rows = read_rows(csv_path)
    filenames = gallery_filenames(rows, args.gallery_limit)
    same_split = Path(query_csv) == Path(csv_path)
    print(f"[cfg] data={args.data} 图库={args.gallery_split}({len(filenames)}) "
          f"task={args.task} 查询={args.query_size} batches={args.batch_sizes} "
          f"backend={args.backend} trt={'y' if trt_available() else 'n'} "
          f"amp={amp} device={device}")

    model, meta = load_dual_tower(MODEL_PATH, CONVNEXT_PATH, device=device)
    print(f"[model] embed_dim={meta['embed_dim']} "
          f"proj={'MLP' if meta['proj_mlp'] else 'Linear'} "
          f"参数={meta['n_params'] / 1e6:.1f}M")

    # ---------- 变体：原样 / 量化 ----------
    variants = [("origin", model)]
    if args.compare_quant:
        variants.append(("int8", quantize_weight_only(model)))
    elif args.quantize:
        variants = [("int8", quantize_weight_only(model))]
    calib = None
    backend = args.backend
    sizes = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
    if backend == "tensorrt" and args.trt_quant != "none":
        from src.data.dataset import load_Image_List, val_transform
        x = load_Image_List(Path(images_path), filenames[:args.calib_size],
                            val_transform(), device, 4)
        calib = [x[i:i + 32] for i in range(0, x.shape[0], 32)]
        print(f"[calib] {x.shape[0]} 张校准图，{len(calib)} 个批")
    # torchao 量化层用自定义 kernel，TensorRT 无法编译
    if backend == "tensorrt" and (args.quantize or args.compare_quant):
        print("[warn] torchao 量化与 TensorRT 不兼容，本次改用 eager")
        backend = "eager"
    # TensorRT engine 的优化档由 max_batch 决定，必须覆盖实际最大批大小
    variants = [(n, build_backend(m, backend, seq_len=args.max_len,
                                  max_batch=max(sizes), trt_quant=args.trt_quant, calib=calib))
                for n, m in variants]

    # ---------- 任务上下文 ----------
    cache_dir = Path(args.out_dir) / "gallery_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    ctx = {
        "args": args, "ckpt": MODEL_PATH, "dim": meta["embed_dim"],
        "cache_dir": cache_dir, "rows": rows, "filenames": filenames,
        "images_path": images_path, "device": device, "amp": amp,
        "sizes": sizes,
        "same_split": same_split,
        "query_rows": rows if same_split else read_rows(query_csv),
        "query_name": Path(query_csv).name,
        "tokenizer": load_tokenizer(use_fast=True),
        "workers": resolve_workers(args.workers),
        "decode": args.decode,
        "decode_threads": args.decode_threads,
        "decode_workers": args.decode_workers,
        "pad_batch": args.pad_batch
    }

    # ---------- 基准 ----------
    for task in (["t2i", "i2t"] if args.task == "both" else [args.task]):
        spec = (t2i_spec if task == "t2i" else i2t_spec)(ctx, model)
        print(f"\n===== {spec['title']} =====")
        found = {}
        for name, mdl in variants:
            out = spec["run"](mdl)
            print(f"\n[{name}]")
            print_report(out, note=spec["note"])
            found[name] = out
        if len(found) == 2:
            print_quant_delta(found["origin"], found["int8"])


def main(argv=None):
    args = parse_args(argv)
    tag = time.strftime("%Y%m%d_%H%M%S") + \
        (f"_{args.run_name}" if args.run_name else "")
    log_dir = Path(args.out_dir) / "dual_tower"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(log_dir / f"eval_{tag}.log",
                    "a", encoding="utf-8", buffering=1)
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = _Tee(old_out, log_file), _Tee(old_err, log_file)
    print(f"args:{args}")
    try:
        run(args)
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        sys.stdout, sys.stderr = old_out, old_err
        log_file.close()


if __name__ == "__main__":
    main()
