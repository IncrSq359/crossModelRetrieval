"""图库清单与 embedding 磁盘缓存。

线上只编码查询，图库 embedding 属于离线产物。每次评估都重算一遍既慢又没意义，
所以这里把图库 embedding 落成 .npy + .json；签名不匹配时自动重建。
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
                   batch_size=128, device=None, amp_dtype=None, workers=0):
    """命中签名就加载缓存，否则重建。返回 (Tensor [N, d], meta)。"""
    npy, js = Path(str(stem) + ".npy"), Path(str(stem) + ".json")
    if not rebuild and npy.is_file() and js.is_file():
        meta = json.loads(js.read_text(encoding="utf-8"))
        if meta.get("signature") == sig:
            meta["cached"] = True
            return torch.from_numpy(np.load(str(npy))), meta

    emb, meta = build_gallery(model, filenames, images_path, stem, batch_size,
                              device, amp_dtype, workers)
    meta.update(signature=sig, cached=False)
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
                           batch_size=256, rebuild=False, device=None, amp_dtype=None):
    """命中签名就加载缓存，否则重建。返回 (Tensor [N,d], Tensor [N] img_pos, meta)。"""
    npy, js = Path(str(stem) + ".npy"), Path(str(stem) + ".json")
    pos_npy = Path(str(stem) + "_imgpos.npy")
    if not rebuild and npy.is_file() and js.is_file() and pos_npy.is_file():
        meta = json.loads(js.read_text(encoding="utf-8"))
        if meta.get("signature") == sig:
            meta["cached"] = True
            return (torch.from_numpy(np.load(str(npy))),
                    torch.from_numpy(np.load(str(pos_npy))), meta)

    emb, img_pos, meta = build_caption_gallery(model, rows, filenames, stem, tokenizer,
                                               max_len, batch_size, device, amp_dtype)
    meta.update(signature=sig, cached=False)
    Path(str(stem) + ".json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return torch.from_numpy(emb), torch.from_numpy(img_pos), meta
