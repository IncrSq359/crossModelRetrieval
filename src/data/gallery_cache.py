"""图库清单与 embedding 磁盘缓存。

线上只编码查询，图库 embedding 属于离线产物。每次评估都重算一遍既慢又没意义，
所以这里把图库 embedding 落成 .npy + .json；签名不匹配时自动重建。

图库清单永远按图片出现顺序取前缀，所以「前 N 张」的 embedding 必然是
「全量」embedding 的前若干行（caption 图库按 imgpos 筛）。限量请求因此
可以直接切全量缓存，不必重建。
"""

import csv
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


def read_rows(csv_path):
    """读标注 CSV，返回每行一个 dict。"""
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def gallery_filenames(rows, limit=0):
    """按出现顺序去重得到图库图片清单；limit=0 表示全量。"""
    names = list(dict.fromkeys(r["filename"] for r in rows))
    return names[:limit] if limit else names


def sample_query_rows(rows, n, filenames, seed=0):
    """从图库内的行里抽样 n 条 caption 作查询，保证每条都有正确答案可对。

    Args:
        rows: read_rows 的返回值。
        n: 抽样条数；0 表示全部。
        filenames: 图库图片名，用于筛掉不在图库里的行。
        seed: 抽样种子。
    """
    keep = set(filenames)
    cand = [r for r in rows if r["filename"] in keep]
    if 0 < n < len(cand):
        return random.Random(seed).sample(cand, n)
    return cand


def cache_signature(ckpt_path, max_len, embed_dim, limit, n_files):
    """缓存签名：checkpoint 或任一关键参数变化都要重建。"""
    p = Path(ckpt_path)
    try:
        st = p.stat()
        head = f"{p.name}:{st.st_size}:{int(st.st_mtime)}"
    except OSError:
        head = f"{p}:missing"
    raw = f"{head}|len={max_len}|dim={embed_dim}|limit={limit}|n={n_files}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def _read_meta(stem):
    js = Path(str(stem) + ".json")
    return json.loads(js.read_text(encoding="utf-8")) if js.is_file() else None


def find_reusable(cache_dir, prefix, n_needed, sig_for):
    """找一份行数不少于 n_needed 的同类缓存，用来切片而不是重建。

    Args:
        cache_dir: 缓存目录。
        prefix: 文件名前缀，形如 "gallery_flickr_train"。
        n_needed: 本次请求的图库行数。
        sig_for: 由 (limit, n) 生成签名，用来校验候选缓存是否仍然有效。
    Returns:
        (stem, sig) 或 None。返回最小的那个可用候选，避免切太多。
    """
    best = None
    for js in Path(cache_dir).glob(f"{prefix}_*.json"):
        try:
            count = int(js.stem.rsplit("_", 1)[1])
        except (IndexError, ValueError):
            continue
        if count < n_needed:
            continue
        stem = js.with_suffix("")
        meta = _read_meta(stem) or {}
        # 全量缓存（limit=0）与限量缓存（limit=n）约定不同，两种都试
        for limit in (0, count):
            sig = sig_for(limit, count)
            if meta.get("signature") == sig:
                if best is None or count < best[0]:
                    best = (count, stem, sig)
                break
    return None if best is None else (best[1], best[2])


def _load_prefix(stem, sig, n):
    """图片图库缓存命中时取前 n 行；清单是前缀关系，切片精确。"""
    npy = Path(str(stem) + ".npy")
    meta = _read_meta(stem)
    if meta is None or not npy.is_file():
        return None
    if meta.get("signature") != sig or int(meta.get("n", 0)) < n:
        return None
    emb = np.array(np.load(str(npy), mmap_mode="r")[:n])
    sliced = int(meta["n"]) > n
    meta.update(cached=True, source="切片" if sliced else "命中缓存")
    return torch.from_numpy(emb), meta


def _load_caption_prefix(stem, sig, n_img):
    """caption 图库缓存命中时筛出属于前 n_img 张图的 caption（按 imgpos 判，不依赖 CSV 顺序）。"""
    npy = Path(str(stem) + ".npy")
    pos_npy = Path(str(stem) + "_imgpos.npy")
    meta = _read_meta(stem)
    if meta is None or not npy.is_file() or not pos_npy.is_file():
        return None
    if meta.get("signature") != sig:
        return None
    img_pos = np.load(str(pos_npy))
    keep = np.flatnonzero(img_pos < n_img)
    emb = np.array(np.load(str(npy), mmap_mode="r")[keep])
    sliced = len(keep) < len(img_pos)
    meta.update(cached=True, n=int(len(keep)), source="切片" if sliced else "命中缓存")
    return torch.from_numpy(emb), torch.from_numpy(img_pos[keep]), meta


@torch.no_grad()
def build_gallery(model, filenames, images_path, stem, batch_size=128,
                  device=None, amp_dtype=None, workers=0):
    """编码图库图片并落盘 <stem>.npy / <stem>.json。

    Args:
        model: DualTowerModel，需已在 device 上。
        filenames: 图库图片名列表。
        images_path: 图片目录。
        stem: 输出路径前缀（无扩展名）。
        batch_size: 图库批大小，离线阶段不影响线上延迟。
        device: 计算设备。
        amp_dtype: autocast dtype，None 关闭。
        workers: DataLoader 进程数，Windows 建议 0。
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


def ensure_gallery(model, filenames, images_path, stem, sig, rebuild=False,
                   batch_size=128, device=None, amp_dtype=None, workers=0, full=None):
    """命中签名就加载缓存，否则重建。返回 (Tensor [N, d], meta)。

    Args:
        full: 可选的 (全量 stem, 全量签名)。限量缓存不存在时优先切它，避免重建。
    """
    n = len(filenames)
    if not rebuild:
        hit = _load_prefix(stem, sig, n)
        if hit is None and full is not None:
            hit = _load_prefix(full[0], full[1], n)
        if hit is not None:
            return hit

    emb, meta = build_gallery(model, filenames, images_path, stem, batch_size,
                              device, amp_dtype, workers)
    meta.update(signature=sig, cached=False, source="新建")
    Path(str(stem) + ".json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return torch.from_numpy(emb), meta


@torch.no_grad()
def build_caption_gallery(model, rows, filenames, stem, tokenizer, max_len=32,
                          batch_size=256, device=None, amp_dtype=None):
    """编码 caption 图库并落盘 <stem>.npy / <stem>_imgpos.npy / <stem>.json。

    Args:
        model: DualTowerModel，需已在 device 上。
        rows: 图库内图片的 caption 行。
        filenames: 图库图片清单，用来把每条 caption 映射回图片行号。
        stem: 输出路径前缀（无扩展名）。
        tokenizer: BertTokenizer。
        max_len: 截断长度，需与训练一致。
        batch_size: 编码批大小。
        device: 计算设备。
        amp_dtype: autocast dtype，None 关闭。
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


def ensure_caption_gallery(model, rows, filenames, stem, sig, tokenizer, max_len=32,
                           batch_size=256, rebuild=False, device=None, amp_dtype=None,
                           full=None):
    """命中签名就加载缓存，否则重建。返回 (Tensor [N,d], Tensor [N] img_pos, meta)。

    Args:
        full: 可选的 (全量 stem, 全量签名)。限量缓存不存在时优先按 imgpos 切它。
    """
    n = len(filenames)
    if not rebuild:
        hit = _load_caption_prefix(stem, sig, n)
        if hit is None and full is not None:
            hit = _load_caption_prefix(full[0], full[1], n)
        if hit is not None:
            return hit

    emb, img_pos, meta = build_caption_gallery(model, rows, filenames, stem, tokenizer,
                                               max_len, batch_size, device, amp_dtype)
    meta.update(signature=sig, cached=False, source="新建")
    Path(str(stem) + ".json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return torch.from_numpy(emb), torch.from_numpy(img_pos), meta


def _ckpt_embed_dim(ckpt_path):
    """从 checkpoint 读出 embed_dim，不构造模型。"""
    try:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
    except Exception:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ck["model"] if "model" in ck else ck
    key = "proj_img.3.weight" if "proj_img.3.weight" in state else "proj_img.weight"
    return int(state[key].shape[0])


def adopt(npy_path, data, split, ckpt, max_len=32, out_dir=None, limit=0):
    """把一个已有的 .npy 图库收纳成命名规范、带签名边车的合法缓存。

    行顺序必须与 gallery_filenames(rows, 0) 一致（图片在 CSV 里首次出现的顺序），
    否则召回会因为 gt 指错向量而崩掉。

    Args:
        npy_path: 已有的图库 embedding [N, d]。
        data: coco / flickr，决定缓存名里的数据集段。
        split: train / val，对应 --gallery-split。
        ckpt: 生成该 npy 时用的 checkpoint，用来算签名。
        max_len: 训练时的文本截断长度。
        out_dir: 缓存目录的上级（与 eval.py 的 --out-dir 同义，实际落在 <out_dir>/gallery_cache）；
            留空则表示 npy 已经在该缓存目录里。
        limit: 该 npy 是用多大的 --gallery-limit 建的，0 表示全量。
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
        raise ValueError(f"{npy_path} 维度 {dim} 与 checkpoint 的 embed_dim {expect} 不一致")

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
    p.add_argument("--limit", type=int, default=0, help="建库时的 --gallery-limit，0=全量")
    p.add_argument("--out-dir", default="", help="缓存目录，默认与 npy 同目录")
    a = p.parse_args(argv)
    stem, meta = adopt(a.npy, a.data, a.split, a.ckpt, a.max_len,
                       a.out_dir or None, a.limit)
    print(f"[ok] {stem}.npy")
    print(f"[ok] {stem}.json  {json.dumps(meta, ensure_ascii=False)}")


if __name__ == "__main__":
    _main()
