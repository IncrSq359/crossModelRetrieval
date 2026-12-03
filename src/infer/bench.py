"""线上口径基准：小批量查询 对 全量图库。

src/evaluate.py 把整个划分一次算完求召回；这里按线上节奏逐批计时，
报告批耗时、每请求成本与吞吐，图库保持全量以还原真实检索开销。
"""

import time
from pathlib import Path

import numpy as np
import torch

from torch.utils.data import DataLoader

from ..data.dataset import ImageListDataset, load_Image_List, val_transform
from ..utils.env_check import autocast_ctx

RECALL_KEYS = ("T2I@1", "T2I@5", "T2I@10", "I2T@1", "I2T@5", "I2T@10")


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def _one_pass(model, gallery, ids, mask, bs, device, amp_dtype, k):
    """跑完整个查询集，返回 ([批耗时 ms], topk 索引 [Q,k])。"""
    times, tops = [], []
    for s in range(0, ids.shape[0], bs):
        ci = ids[s:s + bs].to(device, non_blocking=True)
        cm = mask[s:s + bs].to(device, non_blocking=True)
        _sync(device)
        t0 = time.perf_counter()
        with autocast_ctx(device, amp_dtype):
            q = model.encode_text(ci, cm).float()
        top = (q @ gallery.T).topk(k, dim=1).indices
        _sync(device)
        times.append((time.perf_counter() - t0) * 1000.0)
        tops.append(top.cpu())
    return times, torch.cat(tops, 0)


@torch.no_grad()
def bench_queries(model, gallery, ids, mask, gt=None, batch_sizes=(1, 8, 32), k=10,
                  device=None, amp_dtype=None, warmup=1, repeats=1):
    """文本查询：逐批编码并在全量图库上检索。

    Args:
        model: DualTowerModel，已加速且在 device 上。
        gallery: 图库 embedding [N, d]，已在 device 上。
        ids: 查询 input_ids [Q, L]，留在 CPU 逐批搬。
        mask: 查询 attention_mask [Q, L]。
        gt: 每条查询的正确图库行号 [Q]；None 则不报召回。
        batch_sizes: 要扫描的查询批大小，线上通常一次 1~32 条。
        k: 检索返回条数。
        device: 计算设备。
        amp_dtype: autocast dtype。
        warmup: 每种批大小先空跑几轮，摊掉 kernel 首次编译。
        repeats: 完整查询集重复轮数，用于累积样本。
    Returns:
        [{'batch_size','n_queries','qps','us_per_req','batch_p50_ms',
          'batch_p99_ms','T2I@k'...}, ...]
    """
    n = ids.shape[0]
    rows = []
    for bs in batch_sizes:
        head = min(bs, n)
        for _ in range(warmup):
            _one_pass(model, gallery, ids[:head],
                      mask[:head], head, device, amp_dtype, k)

        samples, total_ms, top = [], 0.0, None
        for _ in range(repeats):
            times, top = _one_pass(model, gallery, ids,
                                   mask, bs, device, amp_dtype, k)
            samples.extend(times)
            total_ms += sum(times)

        samples = np.asarray(samples, dtype=np.float64)
        row = {
            "batch_size": bs,
            "n_queries": repeats * n,
            "qps": round(repeats * n / (total_ms / 1000.0), 1),
            "us_per_req": round(total_ms * 1000.0 / (repeats * n), 1),
            "batch_p50_ms": round(float(np.percentile(samples, 50)), 2),
            "batch_p99_ms": round(float(np.percentile(samples, 99)), 2),
        }
        if gt is not None and top is not None:
            for kk in (1, 5, 10):
                if kk <= k:
                    hit = (top[:, :kk] == gt[:, None]).any(dim=1)
                    row[f"T2I@{kk}"] = round(float(hit.float().mean()), 4)
        rows.append(row)
    return rows


@torch.no_grad()
def _image_pass(model, gallery, filenames, image_path, transform, ds, bs, limit,
                device, amp_dtype, k, decode="gpu", threads=4, workers=0):
    """跑完查询集，返回 ([总耗时 ms], [取数据 ms], [GPU ms], topk 索引)。

    decode="gpu": 主进程里 nvJPEG 批量解码，threads 路并发。
    decode="cpu": workers>0 时用 DataLoader 子进程并行解码，与 GPU 编码重叠；
        workers=0 时退回主进程串行解码。子进程里必须只用 CPU 解码。
    """
    n = len(ds) if not limit else min(limit, len(ds))
    totals, decs, gpus, tops = [], [], [], []

    loader = src = None
    if decode == "cpu" and workers > 0 and n > 0:
        sub = ImageListDataset(filenames[:n], image_path, transform)
        loader = DataLoader(sub, batch_size=bs, shuffle=False, num_workers=workers,
                            pin_memory=True, persistent_workers=True,
                            prefetch_factor=4)
        for _ in loader:      # 预热：拉起 worker 并填满预取队列，不计入统计
            pass
        src = iter(loader)

    s = 0
    while s < n:
        e = min(s + bs, n)
        _sync(device)
        t0 = time.perf_counter()
        if loader is not None:
            batch = next(src)          # 已预取，等待时间通常接近 0
        elif decode == "gpu":
            batch = load_Image_List(Path(image_path), filenames[s:e], transform,
                                    device, threads)
        else:
            batch = torch.stack([ds[i] for i in range(s, e)])
        _sync(device)
        t1 = time.perf_counter()
        batch = batch.to(device, non_blocking=True)
        with autocast_ctx(device, amp_dtype):
            q = model.encode_image(batch).float()
        top = (q @ gallery.T).topk(k, dim=1).indices
        _sync(device)
        t2 = time.perf_counter()
        totals.append((t2 - t0) * 1000.0)
        decs.append((t1 - t0) * 1000.0)
        gpus.append((t2 - t1) * 1000.0)
        tops.append(top.cpu())
        s = e
    return totals, decs, gpus, torch.cat(tops, 0)


@torch.no_grad()
def bench_image_queries(model, gallery, filenames, images_path, cap_img, q_img,
                        batch_sizes=(1, 8, 32), k=10, device=None, amp_dtype=None,
                        warmup=1, repeats=1, decode="gpu", threads=4, workers=0):
    """图像查询：解码 → 编码 → 在 caption 图库上检索。

    Args:
        model: DualTowerModel，已加速且在 device 上。
        gallery: caption 图库 embedding [N, d]，已在 device 上。
        filenames: 查询图片清单（须都在图库图片集合内）。
        images_path: 图片目录。
        cap_img: 每条 caption 所属图片的图库行号 [N]。
        q_img: 每张查询图片的图库行号 [Q]。
        batch_sizes: 要扫描的查询批大小。
        k: 检索返回条数。
        device: 计算设备。
        amp_dtype: autocast dtype。
        warmup: 每种批大小先空跑几轮；走多进程解码时跳过（它自带预热）。
        repeats: 查询集重复轮数。
        decode: gpu=nvJPEG 批量解码；cpu=CPU 解码。
        threads: GPU 解码时的并发线程数。
        workers: CPU 解码的子进程数，>0 时与 GPU 编码重叠。
    Returns:
        [{'batch_size','n_queries','qps','us_per_req','batch_p50_ms','batch_p99_ms',
          'decode_p50_ms','gpu_p50_ms','I2T@k'...}, ...]
    """
    ds = ImageListDataset(filenames, images_path, val_transform())
    n = len(ds)
    rows = []
    for bs in batch_sizes:
        head = min(bs, n)
        if not (decode == "cpu" and workers > 0):
            for _ in range(warmup):
                _image_pass(model, gallery, filenames, images_path, val_transform(),
                            ds, head, head, device, amp_dtype, k, decode, threads, workers)

        # CPU 多进程路径下，每轮的头两批用于填充预取队列，不计入稳态统计
        skip = 2 if (decode == "cpu" and workers > 0) else 0
        totals, decs, gpus, top = [], [], [], None
        n_used = 0
        for _ in range(repeats):
            t, d, g, top = _image_pass(
                model, gallery, filenames, images_path, val_transform(), ds, bs, 0,
                device, amp_dtype, k, decode, threads, workers)
            if skip and len(t) > skip + 2:
                t, d, g = t[skip:], d[skip:], g[skip:]
                n_used += n - skip * bs
            else:
                n_used += n
            totals += t
            decs += d
            gpus += g

        totals = np.asarray(totals, dtype=np.float64)
        slow = int(totals.argmax())
        if len(totals) > 4 and totals[slow] > 10 * np.median(totals):
            print(f"  [warn] 第 {slow} 个批 {totals[slow]:.0f} ms = 中位数的 "
                  f"{totals[slow] / np.median(totals):.0f}x，请确认是否为管线填充")
        row = {
            "batch_size": bs,
            "n_queries": n_used,
            "qps": round(n_used / (totals.sum() / 1000.0), 1),
            "us_per_req": round(totals.sum() * 1000.0 / n_used, 1),
            "batch_p50_ms": round(float(np.percentile(totals, 50)), 2),
            "batch_p99_ms": round(float(np.percentile(totals, 99)), 2),
            "decode_p50_ms": round(float(np.percentile(decs, 50)), 2),
            "gpu_p50_ms": round(float(np.percentile(gpus, 50)), 2),
        }
        if top is not None:
            for kk in (1, 5, 10):
                if kk <= k:
                    pred = cap_img[top[:, :kk]]  # [Q, kk] 每条结果的所属图片
                    hit = (pred == q_img[:, None]).any(dim=1)
                    row[f"I2T@{kk}"] = round(float(hit.float().mean()), 4)
        rows.append(row)
    return rows


def print_report(rows, note=""):
    """打印基准结果表。"""
    if note:
        print(f"[note] {note}")
    rec = [k for k in RECALL_KEYS if k in rows[0]]
    split = ["解码P50", "GPU_P50"] if "decode_p50_ms" in rows[0] else []
    head = (f"{'batch':>6}{'queries':>9}{'QPS':>10}{'us/req':>9}"
            f"{'批P50(ms)':>12}{'批P99(ms)':>12}"
            + "".join(f"{c:>10}" for c in split)
            + "".join(f"{k:>9}" for k in rec))
    print(head)
    print("-" * len(head))
    for r in rows:
        line = (f"{r['batch_size']:>6}{r['n_queries']:>9}{r['qps']:>10.1f}"
                f"{r['us_per_req']:>9.0f}{r['batch_p50_ms']:>12.2f}"
                f"{r['batch_p99_ms']:>12.2f}")
        if split:
            line += (f"{r['decode_p50_ms']:>10.2f}{r['gpu_p50_ms']:>10.2f}")
        line += "".join(f"{r[k]:>9.4f}" for k in rec)
        print(line)


def print_quant_delta(base_rows, quant_rows):
    """打印量化前后的每请求耗时与吞吐对比。"""
    print("\n[对比] 每请求耗时 us/req，越大越慢")
    for a, b in zip(base_rows, quant_rows):
        speed = a["us_per_req"] / b["us_per_req"] if b["us_per_req"] else 0.0
        print(f"  batch={a['batch_size']:>3}  {a['us_per_req']:>7.0f} → "
              f"{b['us_per_req']:>7.0f} us  {speed:.2f}x   "
              f"QPS {a['qps']:>7.1f} → {b['qps']:>7.1f}")
    print("  (同一进程内两份模型同时驻留，计时可能偏慢；"
          "精确对比请用 --quantize 与默认参数各单独跑一次)")
