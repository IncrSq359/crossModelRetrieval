"""线上口径基准：小批量查询 对 全量图库。

src/evaluate.py 把整个划分一次算完求召回；这里按线上节奏逐批计时，
报告一批的耗时、每请求成本与吞吐，图库保持全量以还原真实检索开销。
"""

import time

import numpy as np
import torch

from ..utils.env_check import autocast_ctx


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
    """逐批编码查询并在全量图库上检索，统计批耗时、每请求成本与吞吐。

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
            _one_pass(model, gallery, ids[:head], mask[:head], head, device, amp_dtype, k)

        samples, total_ms, top = [], 0.0, None
        for _ in range(repeats):
            times, top = _one_pass(model, gallery, ids, mask, bs, device, amp_dtype, k)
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


def print_report(rows, note=""):
    """打印基准结果表。"""
    if note:
        print(f"[note] {note}")
    keys = [k for k in ("T2I@1", "T2I@5", "T2I@10") if k in rows[0]]
    head = (f"{'batch':>6}{'queries':>9}{'QPS':>10}{'us/req':>9}"
            f"{'批P50(ms)':>12}{'批P99(ms)':>12}" + "".join(f"{k:>9}" for k in keys))
    print(head)
    print("-" * len(head))
    for r in rows:
        print(f"{r['batch_size']:>6}{r['n_queries']:>9}{r['qps']:>10.1f}"
              f"{r['us_per_req']:>9.0f}{r['batch_p50_ms']:>12.2f}"
              f"{r['batch_p99_ms']:>12.2f}"
              + "".join(f"{r[k]:>9.4f}" for k in keys))
