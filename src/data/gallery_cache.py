"""图库清单与 embedding 磁盘缓存。

图库 embedding 落成 .npy + .json；签名不匹配时自动重建

图库清单永远按图片出现顺序取前缀，所以前 N 张的 embedding 必然是
全量embedding 的前若干行（caption 图库按 imgpos 筛）,限量请求因此
可以直接切全量缓存，不必重建
"""

import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..utils.env_check import autocast_ctx
from .dataset import ImageListDataset, val_transform


def cache_signature(ckpt_path, max_len, embed_dim, limit, n_files):
    """缓存签名：checkpoint 或任一关键参数变化都要重建"""
    p = Path(ckpt_path)
    try:
        st = p.stat()
        head = f"{p.name}:{st.st_size}:{int(st.st_mtime)}"
    except OSError:
        head = f"{p}:missing"
    raw = f"{head}|len={max_len}|dim={embed_dim}|limit={limit}|n={n_files}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]

def find_gallery(ctx, prefix):
    """寻找同类缓存

    Args:
        cache_dir: 缓存目录
        prefix: 文件名前缀，e.g. "gallery_flickr_train"
        n_needed: 请求的图库行数
        sig_for: 由 (limit, n) 生成签名，用来校验候选缓存是否仍然有效
    Returns:
        (stem, sig) 或 None。返回最小的那个可用候选，避免切太多
    """
    args = ctx["args"]
    n = len(ctx["filenames"])
    cache_dir = ctx["cache_dir"]
    prefix = f"{prefix}_{args.data}_{args.gallery_split}"

    best = None
    for js in Path(cache_dir).glob(f"{prefix}_*.json"):
        try:
            count = int(js.stem.rsplit("_", 1)[1])
        except (IndexError, ValueError):
            continue
        if count < n:
            continue
        stem = js.with_suffix("")
        meta = json.loads(js.read_text(encoding="utf-8")
                          ) if js.is_file() else None
        # 全量缓存（limit=0）与限量缓存（limit=n）
        for limit in (0, count):
            sig = cache_signature(
                ctx["ckpt"], args.max_len, ctx["dim"], limit, count)
            if meta.get("signature") == sig:
                if best is None or count < best[0]:
                    best = (count, stem, sig)
                break
    return None if best is None else (best[1], best[2])


def load_img_prefix(stem, sig, n):
    """图片图库缓存命中时取前 n 行"""
    npy = Path(str(stem) + ".npy")
    js = Path(str(stem) + ".json")
    meta = json.loads(js.read_text(encoding="utf-8")) if js.is_file() else None
    if meta is None or not npy.is_file():
        return None
    if meta.get("signature") != sig or int(meta.get("n", 0)) < n:
        return None
    emb = np.array(np.load(str(npy), mmap_mode="r")[:n])
    sliced = int(meta["n"]) > n
    meta.update(cached=True, source="切片" if sliced else "命中缓存")
    return torch.from_numpy(emb), meta


def load_caption_prefix(stem, sig, n_img):
    """caption 图库缓存命中时筛出属于前 n_img 张图的 caption"""
    npy = Path(str(stem) + ".npy")
    pos_npy = Path(str(stem) + "_imgpos.npy")
    js = Path(str(stem) + ".json")
    meta = json.loads(js.read_text(encoding="utf-8")) if js.is_file() else None
    if meta is None or not npy.is_file() or not pos_npy.is_file():
        return None
    if meta.get("signature") != sig:
        return None
    img_pos = np.load(str(pos_npy))
    keep = np.flatnonzero(img_pos < n_img)
    emb = np.array(np.load(str(npy), mmap_mode="r")[keep])
    sliced = len(keep) < len(img_pos)
    meta.update(cached=True, n=int(len(keep)),
                source="切片" if sliced else "命中缓存")
    return torch.from_numpy(emb), torch.from_numpy(img_pos[keep]), meta

def ensure_gallery(model, ctx, prefix,grows=None):
    """命中签名就加载缓存，否则重建。返回 (Tensor [N, d], meta)

    Args:
        ctx: 上下文
        prefix：gallery | caps
    """
    args, filenames, images_path = ctx["args"], ctx["filenames"], ctx["images_path"]
    rebuild = args.rebuild_cache
    batch_size = args.gallery_batch
    device = ctx["device"]         
    amp_dtype = ctx["amp"]
    workers = ctx["workers"]
    n = len(ctx["filenames"])
    stem = ctx["cache_dir"] / f"{prefix}_{args.data}_{args.gallery_split}_{n}"
    if not rebuild:
        # find_gallery 返回 (stem, sig) 二元组；返回 None 表示没有可用缓存
        best = find_gallery(ctx, prefix)
        if best is not None:
            loaded = (load_img_prefix if prefix == "gallery"
                      else load_caption_prefix)(best[0], best[1], n)
            if loaded is not None:      # 缓存文件缺失或过期时退回重建
                return loaded
    if prefix == "gallery":
        emb, meta = build_gallery (model, filenames, images_path, stem, batch_size,
                                device, amp_dtype, workers)
    else:
        emb, img_pos, meta = build_caption_gallery(model, grows, filenames, stem, ctx["tokenizer"],
                                                       args.max_len, batch_size, device, amp_dtype)
    sig = cache_signature(ctx["ckpt"], args.max_len,
                          ctx["dim"], args.gallery_limit, meta["n"])
    meta.update(signature=sig, cached=False, source="新建")
    Path(str(stem) + ".json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    if prefix=="gallery":
        return torch.from_numpy(emb), meta 
    else:
        return torch.from_numpy(emb), torch.from_numpy(img_pos), meta
    
@torch.no_grad()
def build_gallery(model, filenames, images_path, stem, batch_size=128,
                  device=None, amp_dtype=None, workers=0):
    """编码图库图片并落盘 <stem>.npy / <stem>.json

    Args:
        model: DualTowerModel，需已在 device 上
        filenames: 图库图片名列表
        images_path: 图片目录
        stem: 输出路径前缀（无扩展名）
        batch_size: 图库批大小，离线阶段不影响线上延迟
        device: 设备
        amp_dtype: autocast dtype，None 关闭
        workers: DataLoader 进程数，Windows 建议 0
    Returns:
        (numpy.ndarray [N, d], meta dict)
    """
    stem = Path(stem)
    ds = ImageListDataset(filenames, images_path, val_transform())
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=workers, pin_memory=(device.type == "cuda"))
    chunks = []
    t0 = time.perf_counter()
    for images in loader:
        images = images.to(device, non_blocking=True)
        with autocast_ctx(device, amp_dtype):
            chunks.append(model.encode_image(images).float().cpu())
    emb = torch.cat(chunks, 0).numpy()
    meta = {"n": int(emb.shape[0]), "dim": int(emb.shape[1]),
            "images": str(images_path), "build_s": round(time.perf_counter() - t0, 2)}
    np.save(str(stem) + ".npy", emb)
    Path(str(stem) + ".json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return emb, meta


@torch.no_grad()
def build_caption_gallery(model, rows, filenames, stem, tokenizer, max_len=32,
                          batch_size=256, device=None, amp_dtype=None):
    """编码 caption 图库并落盘 <stem>.npy / <stem>_imgpos.npy / <stem>.json

    Args:
        model: DualTowerModel，需已在 device 上
        rows: 图库内图片的 caption 行
        filenames: 图库图片清单，用来把每条 caption 映射回图片行号
        stem: 输出路径前缀（无扩展名）
        tokenizer: BertTokenizer
        max_len: 截断长度，需与训练一致
        batch_size: 编码批大小
        device: 计算设备
        amp_dtype: autocast dtype，None 关闭
    Returns:
        (emb ndarray [N, d], img_pos ndarray [N] int64, meta dict)
    """
    stem = Path(stem)
    pos = {fn: i for i, fn in enumerate(filenames)}
    img_pos = np.asarray([pos[r["filename"]] for r in rows], dtype=np.int64)
    chunks = []
    t0 = time.perf_counter()
    for s in range(0, len(rows), batch_size):
        enc = tokenizer([r["caption"] for r in rows[s:s + batch_size]],
                        padding="max_length", truncation=True, max_length=max_len,
                        return_tensors="pt")
        ids = enc["input_ids"].to(device)
        msk = enc["attention_mask"].to(device)
        with autocast_ctx(device, amp_dtype):
            chunks.append(model.encode_text(ids, msk).float().cpu())
    emb = torch.cat(chunks, 0).numpy()
    meta = {"n": int(emb.shape[0]), "dim": int(emb.shape[1]), "kind": "caption",
            "build_s": round(time.perf_counter() - t0, 2)}
    np.save(str(stem) + ".npy", emb)
    np.save(str(stem) + "_imgpos.npy", img_pos)
    Path(str(stem) + ".json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return emb, img_pos, meta

def _ckpt_embed_dim(ckpt_path):
    """从 checkpoint 读出 embed_dim，不构造模型"""
    try:
        ck = torch.load(ckpt_path, map_location="cpu",
                        weights_only=True, mmap=True)
    except Exception:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ck["model"] if "model" in ck else ck
    key = "proj_img.3.weight" if "proj_img.3.weight" in state else "proj_img.weight"
    return int(state[key].shape[0])


def adopt(npy_path, data, split, ckpt, max_len=32, out_dir=None, limit=0):
    """把一个已有的 .npy 图库收纳成命名规范、带签名边车的合法缓存

    行顺序必须与 gallery_filenames(rows, 0) 一致（图片在 CSV 里首次出现的顺序），
    否则召回会因为 gt 指错向量而崩掉

    Args:
        npy_path: 已有的图库 embedding [N, d]
        data: coco / flickr，决定缓存名里的数据集段
        split: train / val，对应 --gallery-split
        ckpt: 生成该 npy 时用的 checkpoint，用来算签名
        max_len: 训练时的文本截断长度
        out_dir: 缓存目录的上级（与 eval.py 的 --out-dir 同义，实际落在 <out_dir>/gallery_cache）；
            留空则表示 npy 已经在该缓存目录里
        limit: 该 npy 是用多大的 --gallery-limit 建的，0 表示全量
    Returns:
        (stem, meta)
    """
    npy_path = Path(npy_path)
    if not npy_path.is_file():
        raise FileNotFoundError(npy_path)

    emb = np.load(str(npy_path), mmap_mode="r")
    shape = tuple(emb.shape)
    del emb  # 先释放 mmap，否则 Windows 上没法改名
    if len(shape) != 2:
        raise ValueError(f"{npy_path} 不是二维矩阵，而是 {shape}")
    n, dim = int(shape[0]), int(shape[1])
    expect = _ckpt_embed_dim(ckpt)
    if dim != expect:
        raise ValueError(
            f"{npy_path} 维度 {dim} 与 checkpoint 的 embed_dim {expect} 不一致")

    cache_dir = Path(out_dir) / "gallery_cache" if out_dir else npy_path.parent
    cache_dir.mkdir(parents=True, exist_ok=True)
    stem = cache_dir / f"gallery_{data}_{split}_{n}"
    target = Path(str(stem) + ".npy")
    if npy_path.resolve() != target.resolve():
        npy_path.replace(target)

    meta = {"n": n, "dim": dim, "kind": "image", "limit": limit,
            "signature": cache_signature(ckpt, max_len, dim, limit, n),
            "cached": False, "source": "新建"}
    Path(str(stem) + ".json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return stem, meta


def _main(argv=None):
    import argparse

    p = argparse.ArgumentParser(description="把已有 .npy 图库收纳成合法缓存")
    p.add_argument("--npy", required=True, help="已有的图库 embedding 文件")
    p.add_argument("--data", required=True, choices=["coco", "flickr"])
    p.add_argument("--split", default="train", choices=["train", "val"])
    p.add_argument("--ckpt", required=True, help="生成该 npy 时用的 checkpoint")
    p.add_argument("--max-len", type=int, default=32)
    p.add_argument("--limit", type=int, default=0,
                   help="建库时的 --gallery-limit，0=全量")
    p.add_argument("--out-dir", default="", help="缓存目录，默认与 npy 同目录")
    a = p.parse_args(argv)
    stem, meta = adopt(a.npy, a.data, a.split, a.ckpt, a.max_len,
                       a.out_dir or None, a.limit)
    print(f"[ok] {stem}.npy")
    print(f"[ok] {stem}.json  {json.dumps(meta, ensure_ascii=False)}")


if __name__ == "__main__":
    _main()
