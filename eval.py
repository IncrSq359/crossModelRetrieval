"""线上口径评估：小批量查询 对 全量图库。

图库 embedding 走磁盘缓存（首跑生成，之后直接加载）；查询按线上节奏逐批计时，
报告每请求延迟的 P50/P90/P99 与吞吐。图库默认是 COCO train2017 全量。

    python eval.py --data coco --query-size 64 --batch-sizes 1,8,32
    python eval.py --data flickr --gallery-limit 256 --query-size 32   # 本机冒烟
"""

import argparse
import sys
import time
from pathlib import Path

import torch

from src.data import (cache_signature, ensure_gallery, gallery_filenames,
                      read_rows, sample_query_rows)
from src.infer import bench_queries, build_backend, print_report, trt_available
from src.model.model import load_dual_tower
from src.train import (PROJECT_ROOT, TRAIN_CSV_PATH, TRAIN_IMG_PATH,
                       VAL_COCO_CSV_PATH, VAL_FLICKR_CSV_PATH,
                       VAL_FLICKR_IMG_PATH)
from src.utils.env_check import pick_amp, pick_device
from src.utils.hf_local import load_tokenizer
from src.utils.log import _Tee

MODEL_PATH = PROJECT_ROOT / "output" / "dual_tower" / "best_20261130_061637_coco01.pt"
CONVNEXT_PATH = PROJECT_ROOT / "data" / "raw" / "convnext_tiny_1k_224_ema.pth"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="线上口径：小批量查询 对 全量图库")
    p.add_argument("--data", choices=["coco", "flickr"], default="coco")
    p.add_argument("--gallery-limit", type=int, default=0, help="图库图片数，0=全量")
    p.add_argument("--query-size", type=int, default=64, help="查询 caption 条数")
    p.add_argument("--query-from", choices=["val", "train"], default="val",
                   help="coco 用 val 查询（真实）；train 可算自检索召回")
    p.add_argument("--batch-sizes", default="1,8,32", help="查询批大小，逗号分隔")
    p.add_argument("--repeats", type=int, default=1, help="查询集重复轮数")
    p.add_argument("--backend", choices=["auto", "eager", "compile", "tensorrt"],
                   default="auto")
    p.add_argument("--gallery-batch", type=int, default=128)
    p.add_argument("--max-len", type=int, default=32)
    p.add_argument("--quantize", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--rebuild-cache", action=argparse.BooleanOptionalAction,
                   default=False)
    p.add_argument("--amp", choices=["auto", "bf16", "fp16", "none"], default="auto")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out-dir", default=str(PROJECT_ROOT / "output"),
                   help="日志与图库缓存的根目录")
    p.add_argument("--run-name", default="")
    return p.parse_args(argv)


def _pick_dataset(name):
    """返回 (图库 csv, 图库图片目录, 默认查询 csv)。"""
    if name == "coco":
        return TRAIN_CSV_PATH, TRAIN_IMG_PATH, VAL_COCO_CSV_PATH
    return VAL_FLICKR_CSV_PATH, VAL_FLICKR_IMG_PATH, VAL_FLICKR_CSV_PATH


def run(args):
    device = pick_device(args.device)
    amp = pick_amp(args.amp, device)
    csv_path, images_path, query_csv = _pick_dataset(args.data)
    if args.query_from == "train":
        query_csv = csv_path
    if not Path(csv_path).is_file():
        raise SystemExit(f"缺少图库标注 {csv_path}；COCO 只在云端，本机请用 --data flickr")

    rows = read_rows(csv_path)
    filenames = gallery_filenames(rows, args.gallery_limit)
    print(f"[cfg] data={args.data} 图库={len(filenames)} 查询={args.query_size} "
          f"batches={args.batch_sizes} backend={args.backend} "
          f"trt={'y' if trt_available() else 'n'} amp={amp} device={device}")

    model, meta = load_dual_tower(MODEL_PATH, CONVNEXT_PATH, device=device)
    print(f"[model] embed_dim={meta['embed_dim']} "
          f"proj={'MLP' if meta['proj_mlp'] else 'Linear'} "
          f"参数={meta['n_params'] / 1e6:.1f}M")

    # ---------- 图库（磁盘缓存） ----------
    cache_dir = Path(args.out_dir) / "gallery_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    stem = cache_dir / f"gallery_{args.data}_{len(filenames)}"
    sig = cache_signature(MODEL_PATH, args.max_len, meta["embed_dim"],
                          args.gallery_limit, len(filenames))
    t0 = time.perf_counter()
    gallery, gmeta = ensure_gallery(model, filenames, images_path, stem, sig,
                                    rebuild=args.rebuild_cache,
                                    batch_size=args.gallery_batch,
                                    device=device, amp_dtype=amp)
    print(f"[gallery] {tuple(gallery.shape)} "
          f"{'命中缓存' if gmeta['cached'] else '新建'} {time.perf_counter() - t0:.1f}s")

    # ---------- 查询 ----------
    pos = {fn: i for i, fn in enumerate(filenames)}
    if Path(query_csv) == Path(csv_path):
        qrows = sample_query_rows(rows, args.query_size, filenames)
        gt = torch.tensor([pos[r["filename"]] for r in qrows], dtype=torch.long)
        qnote = "查询取自图库自身 caption，召回为自检索（偏乐观）"
    else:
        qrows = read_rows(query_csv)[: args.query_size]
        gt = None
        qnote = f"查询来自 {Path(query_csv).name}，图库无对应图片，只报延迟"
    enc = load_tokenizer(use_fast=True)([r["caption"] for r in qrows],
                                        padding="max_length", truncation=True,
                                        max_length=args.max_len, return_tensors="pt")
    print(f"[query] {len(qrows)} 条 caption")

    # ---------- 加速后端 ----------
    model = build_backend(model, args.backend, seq_len=args.max_len)
    if args.quantize:
        from torchao.quantization import Int8WeightOnlyConfig, quantize_
        quantize_(model, Int8WeightOnlyConfig())
        print("[quant] torchao int8 weight-only 已应用（只覆盖 Linear）")

    # ---------- 基准 ----------
    sizes = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
    out = bench_queries(model, gallery.to(device), enc["input_ids"],
                        enc["attention_mask"], gt=gt, batch_sizes=sizes,
                        device=device, amp_dtype=amp, repeats=args.repeats)
    print()
    print_report(out, note=f"{qnote}；批P* 为一整批的端到端耗时，"
                           f"线上单请求 P99 ≈ 批P99 + 攒批等待(批大小/QPS)")


def main(argv=None):
    args = parse_args(argv)
    tag = time.strftime("%Y%m%d_%H%M%S") + (f"_{args.run_name}" if args.run_name else "")
    log_dir = Path(args.out_dir) / "dual_tower"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(log_dir / f"eval_{tag}.log", "a", encoding="utf-8", buffering=1)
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
