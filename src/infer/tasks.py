"""任务装配：把 T2I / I2T 各自需要的图库、查询、召回答案准备好。

返回一个 run(model) 闭包，eval.py 只负责编排与打印，避免把两种任务的
准备逻辑都堆在入口文件里。
"""

import random
import time

import torch

from ..data import (cache_signature, ensure_caption_gallery, ensure_gallery,
                    sample_query_rows)
from .bench import bench_image_queries, bench_queries

T2I_NOTE = ("查询取自图库自身 caption，召回为自检索（偏乐观）；"
            "批P* 是一整批的端到端耗时，线上单请求 P99 ≈ 批P99 + 攒批等待(批大小/QPS)")
I2T_NOTE = ("查询图片取自图库，召回为自检索；批P* 含 CPU 单线程解码，"
            "解码P50 是其中不可并行的部分")


def _sig(ctx, filenames):
    a = ctx["args"]
    return cache_signature(ctx["ckpt"], a.max_len, ctx["dim"], a.gallery_limit,
                           len(filenames))


def t2i_spec(ctx, model):
    """文本查图：图库是图片 embedding，查询是一小批 caption。"""
    a, rows, filenames = ctx["args"], ctx["rows"], ctx["filenames"]
    stem = ctx["cache_dir"] / f"gallery_{a.data}_{a.gallery_split}_{len(filenames)}"
    t0 = time.perf_counter()
    gallery, gmeta = ensure_gallery(model, filenames, ctx["images_path"], stem,
                                    _sig(ctx, filenames), rebuild=a.rebuild_cache,
                                    batch_size=a.gallery_batch, device=ctx["device"],
                                    amp_dtype=ctx["amp"])
    print(f"[图库] {tuple(gallery.shape)} "
          f"{'命中缓存' if gmeta['cached'] else '新建'} {time.perf_counter() - t0:.1f}s")

    pos = {fn: i for i, fn in enumerate(filenames)}
    if ctx["same_split"]:
        qrows = sample_query_rows(rows, a.query_size, filenames)
        gt = torch.tensor([pos[r["filename"]] for r in qrows], dtype=torch.long)
    else:
        qrows = ctx["query_rows"][: a.query_size]
        gt = None
    enc = ctx["tokenizer"]([r["caption"] for r in qrows], padding="max_length",
                           truncation=True, max_length=a.max_len, return_tensors="pt")
    print(f"[查询] {len(qrows)} 条 caption"
          f"{'' if gt is not None else '（图库中无对应图片，只报延迟）'}")
    gallery_dev = gallery.to(ctx["device"])

    def run(mdl):
        return bench_queries(mdl, gallery_dev, enc["input_ids"], enc["attention_mask"],
                             gt=gt, batch_sizes=ctx["sizes"], device=ctx["device"],
                             amp_dtype=ctx["amp"], repeats=a.repeats)

    return {"title": "T2I 文本查图", "note": T2I_NOTE, "run": run}


def i2t_spec(ctx, model):
    """图查文本：图库是 caption embedding，查询是一小批图片（含解码开销）。"""
    a, rows, filenames = ctx["args"], ctx["rows"], ctx["filenames"]
    stem = ctx["cache_dir"] / f"caps_{a.data}_{a.gallery_split}_{len(filenames)}"
    grows = sample_query_rows(rows, 0, filenames)  # 图库内图片的全部 caption
    t0 = time.perf_counter()
    gallery, cap_img, gmeta = ensure_caption_gallery(
        model, grows, filenames, stem, _sig(ctx, filenames), ctx["tokenizer"],
        max_len=a.max_len, batch_size=a.gallery_batch, rebuild=a.rebuild_cache,
        device=ctx["device"], amp_dtype=ctx["amp"])
    print(f"[图库] {tuple(gallery.shape)} captions "
          f"{'命中缓存' if gmeta['cached'] else '新建'} {time.perf_counter() - t0:.1f}s")

    pos = {fn: i for i, fn in enumerate(filenames)}
    n_q = min(a.query_size, len(filenames))
    qfiles = random.Random(0).sample(filenames, n_q)
    q_img = torch.tensor([pos[fn] for fn in qfiles], dtype=torch.long)
    print(f"[查询] {n_q} 张图片")
    gallery_dev = gallery.to(ctx["device"])

    def run(mdl):
        return bench_image_queries(mdl, gallery_dev, qfiles, ctx["images_path"],
                                   cap_img, q_img, batch_sizes=ctx["sizes"],
                                   device=ctx["device"], amp_dtype=ctx["amp"],
                                   repeats=a.repeats)

    return {"title": "I2T 图查文本", "note": I2T_NOTE, "run": run}
