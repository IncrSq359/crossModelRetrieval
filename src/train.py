"""双塔两阶段端到端训练：MS COCO 训练，COCO val + Flickr30k 双数据集评估。

--------------------------------------------------------------------------
数据约定
--------------------------------------------------------------------------
训练：COCO2017 train（118287 图 / 591753 caption）
评估：
    COCO2017 val  5000 图 / 25010 caption  —— 同域验证集，用于选 best
    Flickr30k     全量 31014 图 / 155070 caption —— 只用前 N 张做候选池，
                  从不参与训练，因此是干净的跨域泛化指标

两个评估集都用 **COCO val 的规模（5000 张图）** 做候选池，这样两边的
Recall@1 可以直接横向比较。Flickr30k 从未参与训练，所以从全部 31014 张
里取任意 5000 张都没有训练集污染。

--------------------------------------------------------------------------
score 与 best 选择
--------------------------------------------------------------------------
score = (T2I@1 + I2T@1) / 2，默认在 COCO val 上算（--score-on 可切到 flickr）。
Recall@K 的绝对值完全由候选池大小决定，所以必须先统一规模再比较。

--------------------------------------------------------------------------
启动参数预设（--preset，可切换）
--------------------------------------------------------------------------
    auto        默认。Windows 用 local，Linux 用 cloud
    local       单卡 12GB 笔记本（batch 64 / workers 8 / 12 epoch）
    cloud       RTX 5090 32GB + 25 核（batch 256 / workers 16 / 20 epoch）
    cloud-long  同上，大 batch 长训练（batch 768 / embed 512 / 解冻更深）
    smoke       冒烟测试，几十秒验证环境和显存

--------------------------------------------------------------------------
产物与命名（多次训练全部保留，不会互相覆盖）
--------------------------------------------------------------------------
    train_<tag>.log          完整控制台输出
    best_<tag>.pt            按 score 选出的最优权重
    last_<tag>.pt            最近一个 epoch 的权重（用于 --resume）
    metrics_<tag>.csv        每个 epoch 一行，可直接画曲线
    train_log_<tag>.jsonl    同上但为 JSON，保留全部字段
    config_<tag>.json        本次全部超参 + 环境信息

用法（在项目根目录，注意是模块方式运行）：

    python -m src.data.prepare_COCO          # 先由 JSON 生成 CSV
    python -m src.train --preset smoke       # 冒烟
    python -m src.train --preset cloud-long --run-name exp01
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
import copy

import torch
from transformers import AutoTokenizer
from torch.utils.data import DataLoader

from .data import CreateDataset, BatchSampler, train_transform, val_transform
from .utils.env_check import (
    describe_env, pick_device, pick_amp, resolve_workers, check_inputs, check_disk)
from .model.model import (load_bert, load_convnext, trainable_parameter_summary,
                          unfreeze_bert_last_layers, unfreeze_convnext_last_stages)
from .model.DualTower import DualTowerModel
from .utils.loss import info_nce_loss, info_nce_loss_queue
from .utils.log import _Tee
from .utils.embedding_queue import EmbeddingQueue
from .utils.hf_local import load_tokenizer  # 本地优先，避免每次训练都碰 HF
from .evaluate import evaluate

SRC_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_ROOT.parent
DATA_PATH = PROJECT_ROOT / "data"

TRAIN_CSV_PATH = DATA_PATH / "annotations" / "captions_train2017.csv"
VAL_COCO_CSV_PATH = DATA_PATH / "annotations" / "captions_val2017.csv"
VAL_FLICKR_CSV_PATH = DATA_PATH / "annotations" / "captions_flickr30k.csv"

TRAIN_IMG_PATH = DATA_PATH / "COCO2017" / "train2017"
VAL_COCO_IMG_PATH = DATA_PATH / "COCO2017" / "val2017"
VAL_FLICKR_IMG_PATH = DATA_PATH / "flickr30k" / "flickr30k-images"

CONVNEXT_URL = "https://dl.fbaipublicfiles.com/convnext/convnext_tiny_1k_224_ema.pth"

PRESETS = {
    "local": dict(
        batch_size=64, accum=1, workers=8, eval_batch_size=128, prefetch_factor=4,
        epochs=12, stage1_epochs=2, lr_proj=1e-3, lr_enc=2e-5,
    ),
    "cloud": dict(
        batch_size=256, accum=1, workers=16, eval_batch_size=256, prefetch_factor=2,
        epochs=20, stage1_epochs=2, lr_proj=1e-3, lr_enc=3e-5,
    ),
    "cloud-long": dict(
        batch_size=768, accum=1, workers=20, eval_batch_size=256, prefetch_factor=2,
        epochs=20, stage1_epochs=2, lr_proj=1.5e-3, lr_enc=3e-5, proj_lr_scale=0.3, layer_lr_decay=0.9, caption_passes=5,
        weight_decay=0.05, unfreeze_conv_stages=2, unfreeze_bert_layers=6, embed_dim=512,
        log_interval=100, queue_size=1024
    ),
    "smoke": dict(
        batch_size=8, accum=1, workers=2, eval_batch_size=32, prefetch_factor=2,
        epochs=2, stage1_epochs=1, limit_batches=3, limit_val=64,
    ),
}


def resolve_preset(name):
    """auto -> 按操作系统挑默认预设。"""
    if name == "auto":
        return "local" if os.name == "nt" else "cloud"
    if name not in PRESETS:
        raise SystemExit(f"未知 preset: {name}，可选 {sorted(PRESETS)} 或 auto")
    return name


def parse_args(argv=None):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--preset", default="auto")
    known, _ = pre.parse_known_args(argv)
    preset = resolve_preset(known.preset)

    p = argparse.ArgumentParser(description="双塔两阶段端到端训练（COCO 训练 / 双集评估）")
    p.add_argument("--preset", default=preset,
                   choices=sorted(PRESETS) + ["auto"])
    # 数据路径（默认对应 prepare_COCO.py 的产出，可按需覆盖）
    p.add_argument("--train-csv", default=str(TRAIN_CSV_PATH))
    p.add_argument("--train-images", default=str(TRAIN_IMG_PATH))
    p.add_argument("--val-coco-csv", default=str(VAL_COCO_CSV_PATH))
    p.add_argument("--val-coco-images", default=str(VAL_COCO_IMG_PATH))
    p.add_argument("--val-flickr-csv", default=str(VAL_FLICKR_CSV_PATH))
    p.add_argument("--val-flickr-images", default=str(VAL_FLICKR_IMG_PATH))
    p.add_argument("--convnext-weights", default=str(PROJECT_ROOT /
                                                     "data" / "raw" / "convnext_tiny_1k_224_ema.pth"))
    p.add_argument("--hf-local-dir", default="",
                   help="BERT 的本地目录（含 config.json / model.safetensors / "
                        "tokenizer.json）。为空时按优先级自动找："
                        "data/raw/bert-base-uncased/ → 本机 HF 缓存 → 联网。"
                        "先用 python -m src.utils.hf_local export 导出一份传到云端")
    p.add_argument("--max-len", type=int, default=32)
    # 训练
    p.add_argument("--epochs", type=int, default=12, help="总 epoch 数")
    p.add_argument("--stage1-epochs", type=int,
                   default=2, help="只训投影的 epoch 数")
    p.add_argument("--batch-size", type=int, default=64,
                   help="batch（InfoNCE 负例数 = 它）")
    p.add_argument("--accum", type=int, default=1, help="梯度累积步数（不增加负例数）")
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--embed-dim", type=int, default=256)
    p.add_argument("--queue-size", type=int, default=4096)
    # 学习率
    p.add_argument("--lr-proj", type=float,
                   default=1e-3, help="投影层 lr（阶段1）")
    p.add_argument("--lr-enc", type=float,
                   default=2e-5, help="编码器 lr（阶段2）")
    p.add_argument("--proj-lr-scale", type=float,
                   default=0.3, help="阶段2 投影层 lr 的缩放系数")
    p.add_argument("--layer-lr-decay", type=float, default=0.9)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--momentum-weight",type=float,default=0.999)
    # 解冻
    p.add_argument("--unfreeze-conv-stages", type=int,
                   default=1, help="解冻 ConvNeXt 最后几个 stage")
    p.add_argument("--unfreeze-bert-layers", type=int,
                   default=2, help="解冻 BERT 最后几层")
    # 性能
    p.add_argument(
        "--amp", choices=["auto", "bf16", "fp16", "none"], default="auto")
    p.add_argument("--workers", type=int, default=-
                   1, help="-1 表示自动（Windows 0，其它 8）")
    p.add_argument("--prefetch-factor", type=int,
                   default=4, help="每个 worker 预取的 batch 数")
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--grad-clip", type=float, default=1.0)
    # 记录
    p.add_argument(
        "--out", default=str(PROJECT_ROOT / "output" / "dual_tower"))
    p.add_argument("--log-file", default="",
                   help="空表示 <out>/train_<tag>.log；可含 {tag} 占位；none 表示不写文件")
    p.add_argument("--run-name", default="",
                   help="本次运行的名字，会拼进所有产物文件名（如 best_<tag>_lr3e5.pt）")
    p.add_argument("--log-interval", type=int, default=20)
    p.add_argument("--val-every", type=int, default=1)
    p.add_argument("--save-every", type=int, default=1)
    # 评估
    p.add_argument("--flickr-gallery", type=int, default=5000,
                   help="Flickr30k 评估的候选池大小；0 表示用全部 31014 张。"
                        "默认 5000，与 COCO val 对齐，两个数字才可比")
    p.add_argument("--score-on", choices=["coco", "flickr"], default="coco",
                   help="score = (T2I@1 + I2T@1)/2 在哪个数据集上算（用于选 best）")
    p.add_argument(
        "--eval-coco", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--eval-flickr",
                   action=argparse.BooleanOptionalAction, default=True)
    # 数据
    p.add_argument("--caption-passes", type=int, default=1,
                   help="每个 epoch 遍历几遍 caption（每图 5 条，5 = 一轮用完）")
    # 杂项
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", default="")
    p.add_argument("--limit-batches", type=int, default=0,
                   help="每个 epoch 最多跑几个 batch（冒烟测试用）")
    p.add_argument("--limit-val", type=int, default=0,
                   help="评估候选池最多用多少张图（冒烟测试用，两边同时生效）")

    p.set_defaults(**PRESETS[preset])  # 预设覆盖 argparse 默认值，命令行参数仍可再覆盖
    args = p.parse_args(argv)
    args.preset = preset
    return args


_DEEPEST = 10 ** 6  # 哨兵：表示「排在该塔所有层之后」，实际层号由调用方解析


def _layer_depth(name: str) -> int:
    """把参数名映射成「从浅到深」的整数序号，用于分层学习率衰减。

    BERT:     bert.layers.<i>                -> i
    ConvNeXt: convnext.downsample_layers.<i> -> 2i      （下采样在 stage i 之前）
              convnext.stages.<i>            -> 2i + 1
              convnext.norm                  -> _DEEPEST（跟随该塔最深层）
    其余（embedding 等）                      -> 0
    """
    nums = [int(t) for t in name.split(".") if t.isdigit()]
    if name.startswith("bert.layers.") and nums:
        return nums[0]
    if name.startswith("convnext.downsample_layers."):
        return 2 * (nums[0] if nums else 0)
    if name.startswith("convnext.stages."):
        return 2 * (nums[0] if nums else 0) + 1
    if name.startswith("convnext.norm"):
        return _DEEPEST
    return 0


def _tower_of(name: str) -> str:
    return "bert" if name.startswith("bert.") else "convnext"


def build_optimizer(model, args, lr_proj):
    """投影层用 lr_proj；两个编码器按「逐层衰减」给 lr_enc × decay^Δ。

    - 同一批参数绝不能出现在两个 group（PyTorch 会直接 ValueError）
    - 1 维参数（bias / LayerNorm 的 γ、β）一律不做 weight decay
      —— 投影层里的 LayerNorm 也属于此类，所以不能只按 "proj_" 前缀分类
    - 两个塔的层号各自归一化，不混在同一个尺度上比较
    """
    proj_decay, proj_nodecay = [], []
    entries = []          # (塔, 原始层号, 是否不做 wd, param)

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        no_decay = p.ndim == 1
        if name.startswith("proj_"):
            (proj_nodecay if no_decay else proj_decay).append(p)
            continue
        entries.append((_tower_of(name), _layer_depth(name), no_decay, p))

    # 第一遍：每个塔的最大「有限」层号（哨兵不参与）
    max_depth = {}
    for tower, depth, _, _ in entries:
        if depth < _DEEPEST:
            max_depth[tower] = max(max_depth.get(tower, depth), depth)

    # 第二遍：哨兵归到该塔最深层，再按 (塔, 层号, 是否 wd) 分桶
    buckets: dict[tuple[str, int], dict[str, list]] = {}
    for tower, depth, no_decay, p in entries:
        if depth >= _DEEPEST:
            depth = max_depth.get(tower, 0)
        slot = buckets.setdefault((tower, depth), {"decay": [], "nodecay": []})
        slot["nodecay" if no_decay else "decay"].append(p)

    groups = []
    if proj_decay:
        groups.append({"params": proj_decay, "lr": lr_proj,
                       "weight_decay": args.weight_decay})
    if proj_nodecay:
        groups.append({"params": proj_nodecay, "lr": lr_proj,
                       "weight_decay": 0.0})

    for (tower, depth) in sorted(buckets):
        lr = args.lr_enc * (args.layer_lr_decay ** (max_depth[tower] - depth))
        slot = buckets[(tower, depth)]
        if slot["decay"]:
            groups.append({"params": slot["decay"], "lr": lr,
                           "weight_decay": args.weight_decay})
        if slot["nodecay"]:
            groups.append({"params": slot["nodecay"], "lr": lr,
                           "weight_decay": 0.0})

    if not groups:
        raise SystemExit("[optimizer] 没有可训练参数")

    # 保险：确认没有参数被重复收集
    seen, dup = set(), 0
    for g in groups:
        for p in g["params"]:
            if id(p) in seen:
                dup += 1
            seen.add(id(p))
    if dup:
        raise SystemExit(f"[optimizer] 参数重复分组：{dup} 个")

    return torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)


def make_scheduler(opt, total_steps, warmup_steps):
    """线性 warmup + cosine 衰减，按优化器步计数。"""
    total_steps = max(1, total_steps)
    warmup_steps = max(1, min(warmup_steps, total_steps - 1))

    def fn(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(opt, fn)


def save_checkpoint(path, model, opt, sched, scaler, epoch, best, args, stage):
    """保存完整状态（模型 + 优化器 + 调度器 + scaler + 超参）。

    只存权重是不够的：AdamW 的 exp_avg 丢了等于重新 warmup，cosine 调度器
    丢了 lr 会跳回起点，fp16 的 scaler 丢了可能立刻梯度下溢。
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "optimizer": opt.state_dict() if opt is not None else None,
        "scheduler": sched.state_dict() if sched is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "best": best,
        "stage": stage,
        "args": vars(args),
        "embed_dim": model.embed_dim,
    }, path)


def append_jsonl(path, record):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_metrics_csv(path, history):
    """把每个 epoch 的指标重写成一张表（行数很少，直接整表重写最省心）。"""
    if not history:
        return
    cols = []
    for rec in history:
        for key in rec:
            if key not in cols:
                cols.append(key)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for rec in history:
            writer.writerow({k: rec.get(k, "") for k in cols})


def fmt_metrics(metrics):
    """把指标字典格式化成一行；n_images / n_captions 是整数，单独处理。"""
    parts = []
    for k, v in metrics.items():
        parts.append(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}")
    return " ".join(parts)


def score_of(metrics):
    """score = (T2I@1 + I2T@1) / 2；缺指标时返回 -1 表示无效。"""
    if "T2I@1" not in metrics or "I2T@1" not in metrics:
        return -1.0
    return 0.5 * (metrics["T2I@1"] + metrics["I2T@1"])


def run(args):
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    amp_dtype = pick_amp(args.amp, device)
    workers = resolve_workers(args.workers)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True

    print(f"[args] preset={args.preset}")
    print(f"[args] {json.dumps({k: v for k, v in vars(args).items() if k not in ('preset',)}, ensure_ascii=False)}")
    describe_env(device)
    check_disk(out_dir)
    check_inputs(args)
    print(
        f"[env] amp={amp_dtype} workers={workers} prefetch={args.prefetch_factor}")

    # ---------- 模型 ----------
    convnext = load_convnext(args.convnext_weights)
    bert = load_bert(hf_local_dir=args.hf_local_dir or None)
    model = DualTowerModel(convnext, bert, embed_dim=args.embed_dim).to(device)
    n_train, n_total = trainable_parameter_summary(model)
    mo_enc = copy.deepcopy(model)
    for p in mo_enc.parameters():
        p.requires_grad = False
    mo_enc.eval()
    print(f"[model] 可训练 {n_train/1e6:.2f}M / 总计 {n_total/1e6:.2f}M")
    q_img = EmbeddingQueue(args.queue_size, args.embed_dim, device)
    q_txt = EmbeddingQueue(args.queue_size, args.embed_dim, device)

    # ---------- 数据 ----------
    tokenizer = load_tokenizer(  # 本地优先：本地目录 → HF 缓存 → 联网
        args.hf_local_dir or None, use_fast=True)
    print("[data] 读取并预编码 caption ...")
    train_ds = CreateDataset(args.train_csv, args.train_images,
                             train_transform(), tokenizer,
                             maxLen=args.max_len, pretokenize=True)
    val_coco_ds = val_flickr_ds = None
    if args.eval_coco:
        val_coco_ds = CreateDataset(args.val_coco_csv, args.val_coco_images,
                                    val_transform(), tokenizer,
                                    maxLen=args.max_len, pretokenize=True)
    if args.eval_flickr:
        val_flickr_ds = CreateDataset(args.val_flickr_csv, args.val_flickr_images,
                                      val_transform(), tokenizer,
                                      maxLen=args.max_len, pretokenize=True)

    n_train_img = len({r["filename"] for r in train_ds.rows})
    print(f"[data] train {n_train_img} 图 / {len(train_ds)} 条 caption")
    if val_coco_ds is not None:
        print(f"[data] COCO val    {len({r['filename'] for r in val_coco_ds.rows})} 图"
              f" / {len(val_coco_ds)} 条 caption")
    if val_flickr_ds is not None:
        print(f"[data] Flickr30k   {len({r['filename'] for r in val_flickr_ds.rows})} 图"
              f" / {len(val_flickr_ds)} 条 caption（仅评估，不参与训练）")

    sampler = BatchSampler(train_ds.rows, args.batch_size,
                           seed=args.seed, passes=args.caption_passes)
    train_loader = DataLoader(
        train_ds, batch_sampler=sampler, num_workers=workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=workers > 0,
        prefetch_factor=args.prefetch_factor if workers > 0 else None,
    )
    batches_per_epoch = len(train_loader)
    if args.limit_batches:
        batches_per_epoch = min(batches_per_epoch, args.limit_batches)
    steps_per_epoch = math.ceil(batches_per_epoch / args.accum)
    print(f"[data] {len(sampler)} 个 batch/epoch（每 batch {args.batch_size} 图，"
          f"caption 遍历 {args.caption_passes} 遍），实际每 epoch {batches_per_epoch} 步")

    start_epoch, best, resume_ckpt = 0, -1.0, None
    stage1_end = min(args.stage1_epochs, args.epochs)

    def stage_of(epoch):
        return 1 if epoch < stage1_end else 2

    # ---------- 断点续训 ----------
    if args.resume:
        resume_ckpt = torch.load(
            args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(resume_ckpt["model"])
        start_epoch = int(resume_ckpt["epoch"]) + 1
        best = float(resume_ckpt["best"])
        print(f"[resume] 从 epoch {start_epoch} 继续，best={best:.4f}")

    stage = stage_of(start_epoch)
    if stage == 2:
        c = unfreeze_convnext_last_stages(
            model.convnext, args.unfreeze_conv_stages)
        b = unfreeze_bert_last_layers(model.bert, args.unfreeze_bert_layers)
        print(f"[unfreeze] convnext {c/1e6:.2f}M + bert {b/1e6:.2f}M")
    lr_proj = args.lr_proj * (args.proj_lr_scale if stage == 2 else 1.0)
    opt = build_optimizer(model, args, lr_proj)
    total_steps = steps_per_epoch * max(1, args.epochs - start_epoch)
    sched = make_scheduler(opt, total_steps, int(
        total_steps * args.warmup_ratio))
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    if resume_ckpt is not None and resume_ckpt.get("stage") == stage:
        try:
            opt.load_state_dict(resume_ckpt["optimizer"])
            if resume_ckpt.get("scheduler") is not None:
                sched.load_state_dict(resume_ckpt["scheduler"])
            if resume_ckpt.get("scaler") is not None and scaler.is_enabled():
                scaler.load_state_dict(resume_ckpt["scaler"])
            print("[resume] 优化器状态已恢复")
        except (ValueError, KeyError) as exc:
            print(f"[resume] 优化器状态不兼容，按新优化器继续：{exc}")

    # ---------- 记录文件（全部带 tag，多次训练互不覆盖） ----------
    tag = args.run_tag
    log_path = out_dir / f"train_log_{tag}.jsonl"
    csv_path = out_dir / f"metrics_{tag}.csv"
    cfg_path = out_dir / f"config_{tag}.json"
    best_path = out_dir / f"best_{tag}.pt"
    last_path = out_dir / f"last_{tag}.pt"
    env_info = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": str(device),
        "amp": str(amp_dtype),
        "gpu": torch.cuda.get_device_properties(0).name if device.type == "cuda" else None,
        "args": {k: v for k, v in vars(args).items()},
    }
    cfg_path.write_text(json.dumps(
        env_info, ensure_ascii=False, indent=2), encoding="utf-8")
    history = []

    # ---------- 训练 ----------
    for epoch in range(start_epoch, args.epochs):
        epoch_stage = stage_of(epoch)
        if epoch_stage != stage:
            # 进入微调阶段：解冻 + 换优化器（参数集和 lr 都变了，不能沿用旧状态）
            c = unfreeze_convnext_last_stages(
                model.convnext, args.unfreeze_conv_stages)
            b = unfreeze_bert_last_layers(
                model.bert, args.unfreeze_bert_layers)
            n_train, _ = trainable_parameter_summary(model)
            print(
                f"[unfreeze] convnext {c/1e6:.2f}M + bert {b/1e6:.2f}M，可训练 {n_train/1e6:.2f}M")
            stage = epoch_stage
            opt = build_optimizer(
                model, args, args.lr_proj * args.proj_lr_scale)
            total_steps = steps_per_epoch * max(1, args.epochs - epoch)
            sched = make_scheduler(opt, total_steps, int(
                total_steps * args.warmup_ratio))
        sampler.set_epoch(epoch)
        model.train()
        opt.zero_grad(set_to_none=True)
        running, seen, step = 0.0, 0, 0
        t0 = time.perf_counter()
        params = [p for g in opt.param_groups for p in g["params"]]

        for step, (images, ids, mask, _) in enumerate(train_loader):
            if args.limit_batches and step >= args.limit_batches:
                break
            images = images.to(device, non_blocking=True)
            ids = ids.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                img_emb, txt_emb = model(images, ids, mask)
                loss = info_nce_loss_queue(
                    img_emb, txt_emb, q_img.get(), q_txt.get(), args.temperature)

            scaled = loss / args.accum
            if scaler.is_enabled():
                scaler.scale(scaled).backward()
            else:
                scaled.backward()

            running += loss.item()  # .item() 把标量摘出计算图，否则显存泄漏
            seen += images.shape[0]
            is_last = (step + 1) == batches_per_epoch
            if (step + 1) % args.accum == 0 or is_last:
                if scaler.is_enabled():
                    scaler.unscale_(opt)  # 必须先 unscale，否则 clip 裁的是放大后的范数
                    torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
                    opt.step()
                sched.step()  # 按优化器步计数，和 --accum 配合的唯一正确位置

                opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for p_mo,p_on in zip(mo_enc.parameters(),model.parameters()):
                        p_mo.lerp_(p_on.detach(),1.0-args.momentum_weight)
                    img_emb_mo, txt_emb_mo = mo_enc(images, ids, mask)
                    q_img.push(img_emb_mo.float())
                    q_txt.push(txt_emb_mo.float())
                if args.log_interval and ((step + 1) // args.accum) % args.log_interval == 0:
                    lr_now = opt.param_groups[0]["lr"]
                    speed = seen / max(1e-9, time.perf_counter() - t0)
                    print(f"  ep{epoch+1} step{step+1}/{batches_per_epoch} "
                          f"loss {running/(step+1):.4f} lr_proj {lr_now:.2e} {speed:.1f} img/s")

        epoch_loss = running / max(1, min(batches_per_epoch, step + 1))
        epoch_time = time.perf_counter() - t0
        record = {"epoch": epoch + 1, "stage": stage, "loss": round(epoch_loss, 5),
                  "time_s": round(epoch_time, 1),
                  "img_per_s": round(batches_per_epoch * args.batch_size / max(1e-9, epoch_time), 1)}
        if device.type == "cuda":
            record["peak_gb"] = round(
                torch.cuda.max_memory_allocated() / 2**30, 2)
        print(f"[epoch {epoch+1}/{args.epochs}] stage{stage} loss {epoch_loss:.4f} {epoch_time:.1f}s"
              + (f" peak {record['peak_gb']}GB" if "peak_gb" in record else ""))

        # ---------- 评估（COCO val + Flickr30k，候选池规模统一） ----------
        if (epoch + 1) % args.val_every == 0:
            scores = {}
            for name, ds, images_path, enabled in (
                ("coco", val_coco_ds, args.val_coco_images, args.eval_coco),
                ("flickr", val_flickr_ds, args.val_flickr_images, args.eval_flickr),
            ):
                if not enabled or ds is None:
                    continue
                if name == "coco":
                    # 0 = 用全部 5000 张；--limit-val 只在冒烟测试时截断
                    cap = args.limit_val or 0
                else:
                    cap = args.limit_val or args.flickr_gallery
                metrics = evaluate(model, ds, images_path, args.eval_batch_size, device,
                                   amp_dtype, workers, max_images=cap)
                sc = score_of(metrics)
                scores[name] = sc
                record.update({f"{name}_{k}": (round(v, 5) if isinstance(v, float) else v)
                               for k, v in metrics.items()})
                tagtxt = "" if not cap else f"  (候选池前 {metrics['n_images']} 张图)"
                print(f"  [{name}]  " + fmt_metrics(metrics)
                      + f"  score {sc:.4f}{tagtxt}")

            # 两个数据集规模一致才提示可比较，否则明确警告
            sizes = {n: record.get(f"{n}_n_images") for n in scores}
            if len(sizes) == 2 and len(set(sizes.values())) > 1:
                print(f"  [warn] 两个评估集候选池规模不同 {sizes}，"
                      "Recall@1 不可直接横向比较")

            score = scores.get(args.score_on, -1.0)
            record["score"] = round(score, 5)
            record["score_on"] = args.score_on

            if score > best:
                best = score
                save_checkpoint(best_path, model, opt, sched, scaler,
                                epoch, best, args, stage)
                print(
                    f"  -> 新的 best ({best:.4f} on {args.score_on}) 已保存 {best_path.name}")

        history.append(record)
        append_jsonl(log_path, record)
        write_metrics_csv(csv_path, history)
        if args.save_every and (epoch + 1) % args.save_every == 0:
            save_checkpoint(last_path, model, opt, sched, scaler,
                            epoch, best, args, stage)

    save_checkpoint(last_path, model, opt, sched, scaler,
                    args.epochs - 1, best, args, stage)
    print(f"[done] best={best:.4f} (score_on={args.score_on})")
    if best_path.exists():
        print(f"[done] tag={tag} 权重 {best_path.name} / {last_path.name}")
    else:
        print(f"[done] tag={tag} 本次没有产生有效 score，未生成 {best_path.name}；"
              f"最终权重在 {last_path.name}")
    print(
        f"[done] 日志与指标 {log_path.name} / {csv_path.name} / {cfg_path.name}，目录 {out_dir}")


def main(argv=None):
    args = parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 本次运行的所有产物（权重/日志/指标）共用同一个 tag，互不覆盖
    tag = time.strftime("%Y%m%d_%H%M%S")
    if args.run_name:
        tag = f"{tag}_{args.run_name}"
    args.run_tag = tag

    log_file = None
    old_out, old_err = sys.stdout, sys.stderr
    if args.log_file.lower() != "none":
        if args.log_file:
            log_path = Path(args.log_file.replace("{tag}", tag))
        else:
            log_path = out_dir / f"train_{tag}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = open(log_path, "a", encoding="utf-8", buffering=1)
        sys.stdout = _Tee(old_out, log_file)
        sys.stderr = _Tee(old_err, log_file)
        print(f"[log] tag={tag} 完整输出同时写入 {log_path}")

    try:
        run(args)
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        sys.stdout, sys.stderr = old_out, old_err
        if log_file is not None:
            log_file.close()


if __name__ == "__main__":
    main()
