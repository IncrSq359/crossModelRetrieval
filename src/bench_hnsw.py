"""HNSW 近似检索 对 暴力检索：建索引耗时、查询耗时、重合率、Recall@K。

图库是全部图片投影后的向量，查询是验证集图片的全部 caption 投影；
标准答案是每条 caption 所属图片在图库中的行号。

运行（仓库根目录）：

    python -m src.bench_hnsw
    python -m src.bench_hnsw --m 32 --ef-search 32 128 512
    python -m src.bench_hnsw --device cpu
"""

import argparse
import time

import numpy as np
import torch

try:
    from .ANN import Index
except ImportError as exc:  # faiss 缺失时 hnsw_cpp 之外没有可用实现
    raise SystemExit(f"需要 faiss 才能建索引：pip install faiss-cpu\n{exc}")

from .data.features import load_data, load_projection
from .data.process import build_eval_set


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def calc_overlap(found, reference, top_k):
    """计算近似检索结果与暴力检索结果的平均重合率。

    Args:
        found: 近似检索返回的行号，形状 [Q, top_k]。
        reference: 暴力检索返回的行号，形状 [Q, top_k]。
        top_k: 每条查询返回的结果数。

    Returns:
        所有查询的平均重合率，范围 0 到 1。
    """
    found, reference = np.asarray(found), np.asarray(reference)
    return float(np.mean([len(set(found[i]) & set(reference[i])) / top_k
                          for i in range(len(found))]))


def calc_recall(found, gt_rows):
    """计算 Recall@K：返回的 top-K 里是否包含正确图片。

    Args:
        found: 检索返回的行号，形状 [Q, top_k]。
        gt_rows: 每条查询对应的正确图库行号，形状 [Q]。

    Returns:
        命中查询所占比例。
    """
    found = np.asarray(found)
    return float((found == np.asarray(gt_rows)[:, None]).any(axis=1).mean())


@torch.no_grad()
def run_brute(queries, gallery, top_k, device, chunk=1024):
    """对全图库做暴力余弦检索并计时。

    Args:
        queries: 查询向量 [Q, d]。
        gallery: 图库向量 [N, d]。
        top_k: 每条查询返回的结果数。
        device: 计算设备；GPU 上分块做，避免一次性分配 [Q, N] 的大矩阵。
        chunk: 每块查询数。

    Returns:
        (top 行号 [Q, top_k] 的 numpy 数组, 查询耗时秒)。
    """
    q, g = queries.to(device), gallery.to(device)
    (q[:1] @ g.T).topk(top_k, dim=1)  # 预热，避免首次 kernel 启动计入耗时
    _sync(device)

    out = []
    t0 = time.perf_counter()
    for s in range(0, q.shape[0], chunk):
        out.append((q[s:s + chunk] @ g.T).topk(top_k, dim=1).indices)
    _sync(device)
    search_time = time.perf_counter() - t0
    return torch.cat(out, 0).cpu().numpy(), search_time


def build_hnsw(gallery_np, m, ef_construction, ef_search):
    """建 HNSW 索引并计时。

    这里只用 4 个参数构造 Index：HNSW.Index 的 c 默认 0（faiss），
    HNSW_faiss.Index 也只收这 4 个，两种后端都兼容。

    Args:
        gallery_np: 图库向量 [N, d]，float32 且内存连续。
        m: 每个点的邻居数。
        ef_construction: 建图时的候选数。
        ef_search: 初始搜索候选数，查询时会被逐个覆盖。

    Returns:
        (index, build_time) 二元组。
    """
    index = Index(gallery_np.shape[1], m, ef_construction, ef_search)

    t0 = time.perf_counter()
    index.add(gallery_np)  # HNSW 在 add 时建图
    build_time = time.perf_counter() - t0
    return index, build_time


def query_hnsw(index, queries_np, top_k, ef_search, brute_np, gt_np):
    """在已建好的索引上，用指定 efSearch 查询并计算指标。

    Args:
        index: build_hnsw 返回的索引。
        queries_np: 查询向量 [Q, d]，float32。
        top_k: 每条查询返回的结果数。
        ef_search: 本次查询的候选数。
        brute_np: 暴力检索结果，作为重合率基准。
        gt_np: 每条查询对应的正确图库行号。

    Returns:
        字典，含 name/search_time/overlap/recall。
    """
    t0 = time.perf_counter()
    _, found = index.search(queries_np, top_k, efSearch=ef_search)
    search_time = time.perf_counter() - t0

    return {
        "search_time": search_time,
        "overlap": calc_overlap(found, brute_np, top_k),
        "recall": calc_recall(found, gt_np),
        "top_k": top_k,
    }


def show(r, n_queries, name_width=24):
    """打印一行结果。

    Args:
        r: run_brute 或 query_hnsw 返回的字典。
        n_queries: 查询条数，用来换算单条耗时。
        name_width: 名称列宽。
    """
    per_query_ms = r["search_time"] / n_queries * 1000
    build = "建索引 -" if r.get("build_time") is None else f"建索引 {r['build_time']:.2f}s"
    print(f"{r['name']:<{name_width}} {build} | "
          f"查询 {r['search_time']:.3f}s ({per_query_ms:.4f} ms/条) | "
          f"重合率 {r['overlap']:.4f} | Recall@{r['top_k']} {r['recall']:.4f}")


def main(argv=None):
    p = argparse.ArgumentParser(description="HNSW 近似检索 对 暴力检索")
    p.add_argument("--m", type=int, default=16, help="每个点的邻居数")
    p.add_argument("--ef-construction", type=int, default=200, help="建图候选数")
    p.add_argument("--ef-search", type=int, nargs="+",
                   default=[10, 16, 32, 64, 128, 256], help="要扫描的 efSearch 列表")
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--device", default="auto", help="auto | cpu | cuda，只影响暴力检索")
    args = p.parse_args(argv)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    data = load_data()
    proj_img, proj_txt = load_projection()
    gallery, queries, gt = build_eval_set(
        data, proj_img, proj_txt, data["val_img_rows"])
    gt_np = gt.cpu().numpy()
    print(f"[data] 图库 {gallery.shape[0]} 张 | 查询 {queries.shape[0]} 条 | "
          f"维度 {gallery.shape[1]} | device={device}")

    # 暴力检索只跑一次，结果同时用于计时和重合率基准
    brute_np, brute_time = run_brute(queries, gallery, args.top_k, device)
    show({"name": "brute", "build_time": None, "search_time": brute_time,
          "overlap": 1.0, "recall": calc_recall(brute_np, gt_np),
          "top_k": args.top_k}, len(gt_np))

    gallery_np = np.ascontiguousarray(gallery.numpy().astype(np.float32))
    queries_np = np.ascontiguousarray(queries.numpy().astype(np.float32))

    # 索引只建一次，之后只换 efSearch
    index, build_time = build_hnsw(gallery_np, args.m, args.ef_construction,
                                   args.ef_search[0] if args.ef_search else 64)
    for ef in args.ef_search:
        r = query_hnsw(index, queries_np, args.top_k, ef, brute_np, gt_np)
        r["build_time"] = build_time
        r["name"] = f"hnsw m={args.m} efC={args.ef_construction} efS={ef}"
        show(r, len(gt_np), name_width=40)


if __name__ == "__main__":
    main()
