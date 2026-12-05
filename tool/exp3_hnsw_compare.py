"""实验三：自实现 HNSW（C++ 扩展）与 faiss HNSW 的性能对比。

大纲要求给出「自实现与调用的 HNSW 的性能对比图」。仓库里的 hnsw_cpp 是
Windows 预编译扩展，本机可用，因此直接实测，不引用任何估算值。

图库与查询沿用实验三的口径：Flickr30k 全量 31,014 张图经 ConvNeXt + 投影层
得到 256 维单位向量；查询是验证集图片的真实 caption 投影。

用法（仓库根目录）：
    python tool/exp3_hnsw_compare.py
产出：
    report/build/exp3_hnsw.json
    report/figures/fig_exp3_backend.png
"""

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.features import load_data, load_projection
from src.data.process import build_eval_set
from src.ANN.HNSW import Index as CppIndex
from src.ANN.HNSW_faiss import Index as FaissIndex

OUT_JSON = ROOT / "report" / "build" / "exp3_hnsw.json"
OUT_FIG = ROOT / "report" / "figures" / "fig_exp3_backend.png"

EFS = [10, 16, 32, 64, 128, 256]
M, EFC, K = 16, 200, 10

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False, "figure.dpi": 160, "savefig.dpi": 160,
    "savefig.bbox": "tight", "font.size": 10,
})
BLUE, ORANGE, GREEN, GRAY = "#2F6FBA", "#E08A3C", "#3E9B6B", "#8C8C8C"


def main():
    data = load_data()
    proj_img, proj_txt = load_projection()
    gallery, queries, gt = build_eval_set(data, proj_img, proj_txt, data["val_img_rows"])
    gt_np = gt.numpy()
    g = np.ascontiguousarray(gallery.numpy().astype(np.float32))
    q = np.ascontiguousarray(queries.numpy().astype(np.float32))
    print(f"图库 {g.shape} 查询 {q.shape}")

    # 暴力检索作为重合率基准，同时给出参考延迟
    t0 = time.perf_counter()
    brute = (torch.from_numpy(q) @ torch.from_numpy(g).T).topk(K, dim=1).indices.numpy()
    t_brute = (time.perf_counter() - t0) / len(q) * 1000
    print(f"暴力检索 {t_brute:.4f} ms/条")

    result = {"brute_ms_per_query": t_brute, "n_gallery": int(g.shape[0]),
              "n_query": int(q.shape[0]), "m": M, "efConstruction": EFC, "k": K,
              "backends": {}}

    for name, ctor in (("faiss", FaissIndex), ("cpp", CppIndex)):
        idx = ctor(g.shape[1], M, EFC, 64) if name == "faiss" \
            else ctor(g.shape[1], M, EFC, 64, 1, 0)
        t0 = time.perf_counter()
        idx.add(g)
        build = time.perf_counter() - t0

        rows = []
        for ef in EFS:
            t0 = time.perf_counter()
            _, found = idx.search(q, K, efSearch=ef)
            dt = (time.perf_counter() - t0) / len(q) * 1000
            found = np.asarray(found)
            overlap = float(np.mean([len(set(found[i]) & set(brute[i])) / K
                                     for i in range(len(found))]))
            recall = float((found == gt_np[:, None]).any(1).mean())
            rows.append({"efSearch": ef, "ms_per_query": dt,
                         "overlap": overlap, "recall": recall})
            print(f"  {name:5s} efS={ef:3d} {dt:.4f} ms/条 重合率 {overlap:.4f} "
                  f"Recall@10 {recall:.4f}")
        result["backends"][name] = {"build_s": build, "rows": rows}
        print(f"  {name}: 建索引 {build:.2f}s")

    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=1),
                        encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    ax = axes[0]
    for name, color, marker in (("faiss", BLUE, "o"), ("cpp", ORANGE, "s")):
        rows = result["backends"][name]["rows"]
        ax.plot([r["efSearch"] for r in rows], [r["ms_per_query"] for r in rows],
                marker=marker, color=color, lw=1.5, ms=5,
                label=f"HNSW（{name}）")
    ax.axhline(t_brute, color="#C0504D", ls="--", lw=1.2,
               label=f"暴力检索 {t_brute:.2f} ms")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("efSearch"); ax.set_ylabel("单查询延迟 (ms)")
    ax.set_title("两种 HNSW 实现的检索延迟", fontsize=10.5, color=BLUE)
    ax.legend(fontsize=8, frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#E8E8E8", lw=0.8)
    ax.set_axisbelow(True)

    ax = axes[1]
    for name, color, marker in (("faiss", BLUE, "o"), ("cpp", ORANGE, "s")):
        rows = result["backends"][name]["rows"]
        ax.plot([r["efSearch"] for r in rows], [r["overlap"] * 100 for r in rows],
                marker=marker, color=color, lw=1.5, ms=5, label=f"HNSW（{name}）")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("efSearch"); ax.set_ylabel("与暴力 top-10 重合率 (%)")
    ax.set_title("两种 HNSW 实现的召回重合率", fontsize=10.5, color=BLUE)
    ax.legend(fontsize=8, frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#E8E8E8", lw=0.8)
    ax.set_axisbelow(True)
    fig.savefig(OUT_FIG, facecolor="white")
    print(f"写入 {OUT_JSON.name} 与 {OUT_FIG.name}")


if __name__ == "__main__":
    main()
