"""任务装配：把 T2I / I2T 各自需要的图库、查询、召回答案准备好。

返回一个 run(model) 闭包，eval.py 只负责编排与打印，避免把两种任务的
准备逻辑都堆在入口文件里。
"""

import random

import torch

from ..data import ensure_gallery, sample_query_rows
from .bench import bench_end_to_end, bench_image_queries, bench_text_queries

T2I_NOTE = ("召回是图库自身的自检索；批P* 是一整批的端到端耗时，"
            "线上单请求 P99 ≈ 批P99 + 攒批等待(批大小/QPS)")
I2T_NOTE = ("查询图片取自图库，召回为自检索；批P* 含 CPU 单线程解码，"
            "解码P50 是其中不可并行的部分")

def t2i_spec(ctx, model):
    """文本查图"""
    args, rows, filenames = ctx["args"], ctx["rows"], ctx["filenames"]
    gallery, gmeta = ensure_gallery(model, ctx, "gallery")
    print(f"[图库] {tuple(gallery.shape)} {gmeta['source']}")

    pos = {fn: i for i, fn in enumerate(filenames)}
    qrows = sample_query_rows(rows, args.query_size, filenames)
    gt = torch.tensor([pos[r["filename"]]for r in qrows], dtype=torch.long)
    print(f"[查询] {len(qrows)} 条 caption（取自图库自身）")

    tokenizer = ctx["tokenizer"]
    enc = tokenizer([r["caption"] for r in qrows], padding="max_length",
                    truncation=True, max_length=args.max_len, return_tensors="pt")

    def run(mdl):
        return bench_text_queries(mdl, gallery.to(ctx["device"]), enc["input_ids"], enc["attention_mask"],
                             gt=gt, batch_sizes=ctx["sizes"], device=ctx["device"],
                             amp_dtype=ctx["amp"], repeats=args.repeats)

    return {"title": "T2I 文本查图", "note": T2I_NOTE, "run": run}


def i2t_spec(ctx, model):
    """图查文本：图库是 caption embedding，查询是一小批图片（含解码开销）。"""
    a, rows, filenames = ctx["args"], ctx["rows"], ctx["filenames"]
    n = len(filenames)
    grows = sample_query_rows(rows, 0, filenames)  # 图库内图片的全部 caption
    gallery, cap_img, gmeta = ensure_gallery(model, ctx, "caps", grows)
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
