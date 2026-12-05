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


def mixed_spec(ctx, model):
    """图文混合端到端模拟：同一批里随机混入文本查询与图像查询。

    文本查询查图像图库（T2I），图像查询查 caption 图库（I2T）；
    两侧的查询都取自同一批图片，保证各自的答案都在对应图库里。
    """
    a, rows, filenames = ctx["args"], ctx["rows"], ctx["filenames"]
    n = len(filenames)

    grows = sample_query_rows(rows, 0, filenames)   # 图库内图片的全部 caption
    cap_gal, cap_img, cmeta = ensure_gallery(model, ctx, "caps", grows)
    print(f"[图库] caption {tuple(cap_gal.shape)} {cmeta['source']}")
    # 纯图像查询不必建图像图库（train 集要编码 11.8 万张，没必要）
    img_dev = None
    if a.text_ratio > 0:
        img_gal, imeta = ensure_gallery(model, ctx, "gallery")
        print(f"[图库] 图像 {tuple(img_gal.shape)} {imeta['source']}")
        img_dev = img_gal.to(ctx["device"])

    pos = {fn: i for i, fn in enumerate(filenames)}
    n_q = min(a.query_size, n)
    qfiles = random.Random(0).sample(filenames, n_q)
    q_img = torch.tensor([pos[fn] for fn in qfiles], dtype=torch.long)

    cap_dev = cap_gal.to(ctx["device"])
    keep = set(qfiles)
    text_ids = text_mask = text_gt = None
    if a.text_ratio > 0:
        qrows = [r for r in rows if r["filename"] in keep]
        enc = ctx["tokenizer"]([r["caption"] for r in qrows], padding="max_length",
                               truncation=True, max_length=a.max_len,
                               return_tensors="pt")
        text_ids, text_mask = enc["input_ids"], enc["attention_mask"]
        text_gt = torch.tensor([pos[r["filename"]] for r in qrows], dtype=torch.long)
        print(f"[查询] {n_q} 张图片 + {len(qrows)} 条 caption，"
              f"文本查询目标占比 {a.text_ratio:.0%}")
    else:
        print(f"[查询] {n_q} 张图片（纯图像查询）")

    def run(mdl):
        return bench_end_to_end(
            mdl, cap_dev, qfiles, ctx["images_path"], cap_img, q_img,
            qps=a.qps_target, duration_s=a.duration, max_batch=max(ctx["sizes"]),
            max_wait_ms=a.max_wait_ms, device=ctx["device"], amp_dtype=ctx["amp"],
            threads=ctx["decode_threads"], workers=ctx["decode_workers"],
            pad_to=ctx["pad_batch"], img_gallery=img_dev,
            text_ids=text_ids, text_mask=text_mask,
            text_gt=text_gt, text_ratio=a.text_ratio)

    note = (f"图文混合端到端：泊松到达 {a.qps_target:.0f} QPS，"
            f"文本占比 {a.text_ratio:.0%}，攒批上限 {max(ctx['sizes'])} / "
            f"{a.max_wait_ms:.0f}ms；P99 是单请求延迟（到达→结果）")
    return {"title": "T2I+I2T 混合查询", "note": note, "run": run}
