"""任务装配：把 T2I / I2T 各自需要的图库、查询、召回答案准备好。

返回一个 run(model) 闭包，eval.py 只负责编排与打印，避免把两种任务的
准备逻辑都堆在入口文件里。
"""

import random

import torch

from ..data import (cache_signature, ensure_caption_gallery, ensure_gallery,
                    find_reusable, sample_query_rows)
from .bench import bench_end_to_end, bench_image_queries, bench_queries

T2I_NOTE = ("召回是图库自身的自检索；批P* 是一整批的端到端耗时，"
            "线上单请求 P99 ≈ 批P99 + 攒批等待(批大小/QPS)")
I2T_NOTE = ("查询图片取自图库，召回为自检索；批P* 含 CPU 单线程解码，"
            "解码P50 是其中不可并行的部分")


def _paths(ctx, prefix, n_imgs, limit):
    """返回该规模图库的 (缓存路径前缀, 签名)。"""
    a = ctx["args"]
    stem = ctx["cache_dir"] / f"{prefix}_{a.data}_{a.gallery_split}_{n_imgs}"
    return stem, cache_signature(ctx["ckpt"], a.max_len, ctx["dim"], limit, n_imgs)


def _reuse(ctx, prefix):
    """限量请求优先切更大的同类缓存，避免重建。返回 (stem, sig) 或 None。"""
    a = ctx["args"]

    def sig_for(limit, n):
        return cache_signature(ctx["ckpt"], a.max_len, ctx["dim"], limit, n)

    return find_reusable(ctx["cache_dir"], f"{prefix}_{a.data}_{a.gallery_split}",
                         len(ctx["filenames"]), sig_for)


def t2i_spec(ctx, model):
    """文本查图：图库是图片 embedding，查询是一小批 caption。"""
    a, rows, filenames = ctx["args"], ctx["rows"], ctx["filenames"]
    n = len(filenames)
    full = _reuse(ctx, "gallery")
    gallery, gmeta = ensure_gallery(model, filenames, ctx["images_path"],
                                    *_paths(ctx, "gallery", n,
                                            a.gallery_limit),
                                    rebuild=a.rebuild_cache, batch_size=a.gallery_batch,
                                    device=ctx["device"], amp_dtype=ctx["amp"],
                                    workers=ctx["workers"], full=full)
    print(f"[图库] {tuple(gallery.shape)} {gmeta['source']}")

    pos = {fn: i for i, fn in enumerate(filenames)}
    if ctx["same_split"]:
        qrows = sample_query_rows(rows, a.query_size, filenames)
        gt = torch.tensor([pos[r["filename"]]
                          for r in qrows], dtype=torch.long)
        print(f"[查询] {len(qrows)} 条 caption（取自图库自身）")
    else:
        qrows = ctx["query_rows"][: a.query_size]
        gt = None
        print(f"[查询] {len(qrows)} 条 caption（来自 {ctx['query_name']}；"
              f"图库是 {a.gallery_split}，两个划分图片互不相交，故只报延迟）")
    enc = ctx["tokenizer"]([r["caption"] for r in qrows], padding="max_length",
                           truncation=True, max_length=a.max_len, return_tensors="pt")
    gallery_dev = gallery.to(ctx["device"])

    def run(mdl):
        return bench_queries(mdl, gallery_dev, enc["input_ids"], enc["attention_mask"],
                             gt=gt, batch_sizes=ctx["sizes"], device=ctx["device"],
                             amp_dtype=ctx["amp"], repeats=a.repeats)

    return {"title": "T2I 文本查图", "note": T2I_NOTE, "run": run}


def i2t_spec(ctx, model):
    """图查文本：图库是 caption embedding，查询是一小批图片（含解码开销）。"""
    a, rows, filenames = ctx["args"], ctx["rows"], ctx["filenames"]
    n = len(filenames)
    full = _reuse(ctx, "caps")
    grows = sample_query_rows(rows, 0, filenames)  # 图库内图片的全部 caption
    gallery, cap_img, gmeta = ensure_caption_gallery(
        model, grows, filenames, *_paths(ctx, "caps", n, a.gallery_limit),
        tokenizer=ctx["tokenizer"], max_len=a.max_len,
        batch_size=a.gallery_batch, rebuild=a.rebuild_cache, device=ctx["device"],
        amp_dtype=ctx["amp"], full=full)
    print(f"[图库] {tuple(gallery.shape)} captions {gmeta['source']}")

    pos = {fn: i for i, fn in enumerate(filenames)}
    n_q = min(a.query_size, len(filenames))
    qfiles = random.Random(0).sample(filenames, n_q)
    q_img = torch.tensor([pos[fn] for fn in qfiles], dtype=torch.long)
    print(f"[查询] {n_q} 张图片（取自图库）")
    gallery_dev = gallery.to(ctx["device"])

    def run(mdl):
        if a.qps_target > 0:      # 端到端到达模拟：输出单请求延迟
            return bench_end_to_end(mdl, gallery_dev, qfiles, ctx["images_path"],
                                    cap_img, q_img, qps=a.qps_target,
                                    duration_s=a.duration,
                                    max_batch=max(ctx["sizes"]),
                                    max_wait_ms=a.max_wait_ms,
                                    device=ctx["device"], amp_dtype=ctx["amp"],
                                    threads=ctx["decode_threads"],
                                    workers=ctx["decode_workers"],
                                    pad_to=ctx["pad_batch"])
        return bench_image_queries(mdl, gallery_dev, qfiles, ctx["images_path"],
                                   cap_img, q_img, batch_sizes=ctx["sizes"],
                                   device=ctx["device"], amp_dtype=ctx["amp"],
                                   repeats=a.repeats, decode=ctx["decode"],
                                   threads=ctx["decode_threads"],
                                   workers=ctx["decode_workers"])

    note = (f"端到端模拟：泊松到达 {a.qps_target:.0f} QPS，"
            f"攒批上限 {max(ctx['sizes'])} / {a.max_wait_ms:.0f}ms；"
            f"P99 是单请求延迟（到达→结果）" if a.qps_target > 0 else I2T_NOTE)
    return {"title": "I2T 图查文本", "note": note, "run": run}
