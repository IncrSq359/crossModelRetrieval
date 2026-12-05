#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从双塔检索训练日志中解析每个 epoch 的评估指标并绘制折线图。

图的横轴为 epoch，纵轴为 accuracy（召回率 / NDCG，按百分比显示）。
COCO / Flickr30k 各占一排；同一日志里同时有验证集和训练集指标时，
合并成一排，排内画 4 条曲线（T2I / I2T × 验证 / 训练）便于比对。
每条曲线的最高点都标出数值。
图下方标注：峰值显存、epoch 平均用时、batch size、训练参数量、
训练图片量、caption 量（以及每 epoch 的 caption 遍历遍数）。

默认批量模式：扫描 tool/logs/*.log，逐张输出到 scratch/<日志同名>.png。

用法::

    python tool/plot_train_curves.py
        # 默认批量读取 tool/logs/*.log，逐张输出到 scratch/<日志同名>.png

    python tool/plot_train_curves.py --log-dir tool/logs --out-dir scratch
    python tool/plot_train_curves.py data/records/train_xxx.log -o out.png   # 只画单个
    python tool/plot_train_curves.py --lang en

日志格式（train_*.log）::

    [args] {... "batch_size": 768 ...}
    [data] train 118287 图 / 591753 条 caption
    [model] 可训练 1.18M / 总计 137.89M
    [unfreeze] convnext 25.11M + bert 28.35M，可训练 54.64M
    [epoch 3/20] stage2 loss 2.9255 342.8s peak 24.87GB
      [coco]  n_images 5000 ... T2I@1 0.2272 I2T@1 0.3014 ... T2I-NDCG@10 0.4088 ...
      [val]   T2I@1 ... / [train] T2I@1 ...（前 1014 张图）
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------- #
# 日志解析
# --------------------------------------------------------------------------- #

RE_EPOCH = re.compile(
    r"\[epoch\s+(\d+)\s*/\s*(\d+)\]\s+(stage\d+)\s+loss\s+([\d.]+)\s+"
    r"([\d.]+)\s*s\s+peak\s+([\d.]+)\s*GB",
    re.IGNORECASE,
)
RE_DATASET = re.compile(r"^\s*\[(coco|flickr[^\]]*|val|train)\]\s+(.*)$", re.IGNORECASE)
# T2I@1 0.23 / I2T@10 0.85 / T2I-NDCG@10 0.54
RE_METRIC = re.compile(r"\b(T2I|I2T)(?:-(NDCG)@(\d+)|@(\d+))\s+([0-9.]+)", re.IGNORECASE)
# 旧日志里没有 [coco]/[flickr] 前缀、只有一行指标的评估块
RE_BARE_METRIC = re.compile(r"^\s*(T2I|I2T)(?:-(NDCG)@(\d+)|@(\d+))\s+([0-9.]+)", re.IGNORECASE)
RE_ARGS = re.compile(r"^\[args\]\s+(\{.*\})\s*$")
RE_TRAIN_DATA = re.compile(
    r"\[data\]\s+train\s+([\d,]+)\s*(?:图|images?)\s*/\s*([\d,]+)\s*(?:条\s*)?captions?",
    re.IGNORECASE,
)
RE_PARAMS = re.compile(
    r"\[model\]\s*可训练\s*([\d.]+\s*[KMB]?)\s*/\s*总计\s*([\d.]+\s*[KMB]?)",
    re.IGNORECASE,
)
RE_UNFREEZE = re.compile(r"\[unfreeze\].*?可训练\s*([\d.]+\s*[KMB])", re.IGNORECASE)
# [data] train caption 145000 条 / val caption 5070 条
RE_TRAIN_CAPTION = re.compile(r"\[data\]\s+train caption\s+([\d,]+)\s*条", re.IGNORECASE)
# [train] 指标行尾部的（前 1014 张图）
RE_TRAIN_SUBSET = re.compile(r"前\s*([\d,]+)\s*张图")

DATASET_LABELS = {"coco": "COCO", "flickr": "Flickr30k", "val": "Val", "train": "Train", "eval": "Eval"}
# 每个面板取什么指标: (metric, k)
PANELS = [("recall", 1), ("recall", 10), ("ndcg", 10)]

TOOL_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOL_DIR.parent
DEFAULT_LOG_DIR = TOOL_DIR / "logs"
DEFAULT_OUT_DIR = REPO_ROOT / "scratch"


@dataclass
class Epoch:
    """一个 epoch 的训练信息与评估指标。"""

    idx: int
    total: int = 0
    stage: str = ""
    loss: float | None = None
    seconds: float | None = None
    peak_gb: float | None = None
    # dataset -> {"t2i_recall@1": 0.12, "i2t_ndcg@10": 0.16, ...}
    metrics: dict[str, dict[str, float]] = field(default_factory=dict)

    def get(self, dataset: str, direction: str, metric: str, k: int) -> float | None:
        return self.metrics.get(dataset, {}).get(f"{direction}_{metric}@{k}")


@dataclass
class RunInfo:
    batch_size: int | None = None
    epochs: int | None = None
    caption_passes: int | None = None
    train_images: int | None = None
    train_captions: int | None = None
    trainable: str | None = None
    total_params: str | None = None
    trainable_stage2: str | None = None
    train_eval_images: int | None = None
    tag: str = ""
    best_score: float | None = None


def read_text(path: Path) -> str:
    """按 utf-8 / gbk 依次尝试解码。"""
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def store_metrics(bucket: dict[str, float], text: str) -> None:
    """把一行里的 T2I@1 / I2T-NDCG@10 等指标写进 bucket。"""
    for mt in RE_METRIC.finditer(text):
        direction = mt.group(1).lower()
        if mt.group(2):  # NDCG@k
            name = f"{direction}_ndcg@{mt.group(3)}"
            bucket[name] = float(mt.group(5))
        else:  # Recall@k
            name = f"{direction}_recall@{mt.group(4)}"
            bucket[name] = float(mt.group(5))


def parse_log(path: Path) -> tuple[list[Epoch], RunInfo]:
    text = read_text(path)
    info = RunInfo(tag=path.stem)
    epochs: list[Epoch] = []

    for line in text.splitlines():
        line = line.replace("\r", "")

        m = RE_EPOCH.search(line)
        if m:
            epochs.append(
                Epoch(
                    idx=int(m.group(1)),
                    total=int(m.group(2)),
                    stage=m.group(3),
                    loss=float(m.group(4)),
                    seconds=float(m.group(5)),
                    peak_gb=float(m.group(6)),
                )
            )
            continue

        # 指标行挂在最近一个 epoch 上
        m = RE_DATASET.match(line)
        if m and epochs:
            name = m.group(1).lower()
            if name.startswith("coco"):
                key = "coco"
            elif name.startswith("flickr"):
                key = "flickr"
            else:
                key = "train" if name.startswith("train") else "val"
            store_metrics(epochs[-1].metrics.setdefault(key, {}), m.group(2))
            if key == "train":
                m_sub = RE_TRAIN_SUBSET.search(line)
                if m_sub:
                    info.train_eval_images = int(m_sub.group(1).replace(",", ""))
            continue

        # 旧日志没有数据集前缀，只有一行 T2I/I2T 指标：记为 eval
        if epochs and RE_BARE_METRIC.match(line) and "I2T" in line.upper():
            store_metrics(epochs[-1].metrics.setdefault("eval", {}), line)
            continue

        m = RE_ARGS.match(line)
        if m:
            try:
                cfg = json.loads(m.group(1))
            except json.JSONDecodeError:
                cfg = {}
            info.batch_size = cfg.get("batch_size", info.batch_size)
            info.epochs = cfg.get("epochs", info.epochs)
            info.caption_passes = cfg.get("caption_passes", info.caption_passes)
            info.tag = cfg.get("run_name") or info.tag
            continue

        m = RE_TRAIN_DATA.search(line)
        if m:
            info.train_images = int(m.group(1).replace(",", ""))
            info.train_captions = int(m.group(2).replace(",", ""))
            continue

        m = RE_TRAIN_CAPTION.search(line)
        if m and info.train_captions is None:
            info.train_captions = int(m.group(1).replace(",", ""))
            continue

        m = RE_PARAMS.search(line)
        if m:
            info.trainable = m.group(1).replace(" ", "")
            info.total_params = m.group(2).replace(" ", "")
            continue

        m = RE_UNFREEZE.search(line)
        if m:
            info.trainable_stage2 = m.group(1).replace(" ", "")
            continue

        m = re.search(r"\[done\]\s+best=([\d.]+)", line)
        if m:
            info.best_score = float(m.group(1))

    # 只保留至少有一个数据集指标的 epoch 用于画图，但统计仍用全部 epoch
    epochs.sort(key=lambda e: e.idx)
    return epochs, info


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize(epochs: list[Epoch]) -> dict[str, float | None]:
    peaks = [e.peak_gb for e in epochs if e.peak_gb is not None]
    times = [e.seconds for e in epochs if e.seconds is not None]
    stage1_peaks = [e.peak_gb for e in epochs if e.peak_gb is not None and e.stage == "stage1"]
    return {
        "peak": max(peaks) if peaks else None,
        "stage1_peak": max(stage1_peaks) if stage1_peaks else None,
        "avg_time": mean(times),
        "n_epochs": len(epochs),
    }


# --------------------------------------------------------------------------- #
# 绘图
# --------------------------------------------------------------------------- #

TEXT = {
    "zh": {
        "xlabel": "Epoch",
        "ylabel": "准确率 (%)",
        "title": "双塔图文检索训练曲线 · {tag}",
        "peak": "峰值显存",
        "avg_epoch": "Epoch 平均用时",
        "batch": "batch size",
        "params": "训练参数量",
        "images": "训练图片量",
        "captions": "caption 量",
        "stage1": "阶段一",
        "total": "总计",
        "passes": "（每 epoch 遍历 {n} 遍）",
        "best": "最佳 score",
        "val": "验证集",
        "train": "训练集",
        "val_train": "验证集 vs 训练集",
        "split_short": {"val": "验证", "train": "训练"},
        "dir": {"t2i": "T2I（文本→图）", "i2t": "I2T（图→文本）"},
        "recall": "Recall@{k}",
        "ndcg": "NDCG@{k}",
    },
    "en": {
        "xlabel": "Epoch",
        "ylabel": "Accuracy (%)",
        "title": "Dual-tower retrieval training · {tag}",
        "peak": "Peak VRAM",
        "avg_epoch": "Avg epoch time",
        "batch": "Batch size",
        "params": "Trainable params",
        "images": "Train images",
        "captions": "Captions",
        "stage1": "stage-1",
        "total": "total",
        "passes": " ({n} passes/epoch)",
        "best": "best score",
        "val": "Val",
        "train": "Train",
        "val_train": "Val vs Train",
        "split_short": {"val": "val", "train": "train"},
        "dir": {"t2i": "T2I (text→image)", "i2t": "I2T (image→text)"},
        "recall": "Recall@{k}",
        "ndcg": "NDCG@{k}",
    },
}

CJK_CANDIDATES = [
    "Microsoft YaHei",
    "Microsoft YaHei UI",
    "SimHei",
    "Noto Sans CJK SC",
    "Noto Sans SC",
    "Source Han Sans SC",
    "WenQuanYi Zen Hei",
    "PingFang SC",
    "Hiragino Sans GB",
    "Arial Unicode MS",
]


def pick_cjk_font() -> str | None:
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in CJK_CANDIDATES:
        if name in available:
            return name
    return None


def fmt_duration(seconds: float, lang: str) -> str:
    minutes = seconds / 60.0
    if lang == "zh":
        return f"{seconds:.1f} s（{minutes:.2f} min）"
    return f"{seconds:.1f} s ({minutes:.2f} min)"


def build_stat_lines(epochs: list[Epoch], info: RunInfo, lang: str) -> str:
    t = TEXT[lang]
    stats = summarize(epochs)
    sep = "     |     "
    arrow = " → " if lang == "zh" else " -> "

    peak = stats["peak"]
    peak_txt = f"{peak:.2f} GB" if peak is not None else "n/a"
    if stats["stage1_peak"] is not None and peak is not None and stats["stage1_peak"] < peak - 1e-9:
        peak_txt += f"（{t['stage1']} {stats['stage1_peak']:.2f} GB）" if lang == "zh" else (
            f" ({t['stage1']} {stats['stage1_peak']:.2f} GB)"
        )

    avg_t = stats["avg_time"]
    line1 = [
        f"{t['peak']}：{peak_txt}" if lang == "zh" else f"{t['peak']}: {peak_txt}",
        (
            f"{t['avg_epoch']}：{fmt_duration(avg_t, lang)}" if lang == "zh"
            else f"{t['avg_epoch']}: {fmt_duration(avg_t, lang)}"
        ) if avg_t is not None else f"{t['avg_epoch']}: n/a",
        f"{t['batch']}：{info.batch_size}" if lang == "zh" else f"{t['batch']}: {info.batch_size}",
    ]

    if info.trainable and info.trainable_stage2:
        params_txt = f"{info.trainable}{arrow}{info.trainable_stage2}"
    else:
        params_txt = info.trainable or "n/a"
    if info.total_params:
        params_txt += (
            f"（{t['total']} {info.total_params}）" if lang == "zh"
            else f" ({t['total']} {info.total_params})"
        )

    imgs = f"{info.train_images:,}" if info.train_images else "n/a"
    caps = f"{info.train_captions:,}" if info.train_captions else "n/a"
    if info.train_captions and info.caption_passes:
        caps += t["passes"].format(n=info.caption_passes)

    line2 = [
        f"{t['params']}：{params_txt}" if lang == "zh" else f"{t['params']}: {params_txt}",
        f"{t['images']}：{imgs}" if lang == "zh" else f"{t['images']}: {imgs}",
        f"{t['captions']}：{caps}" if lang == "zh" else f"{t['captions']}: {caps}",
    ]
    return "\n".join([sep.join(line1), sep.join(line2)])


@dataclass
class Series:
    """图中一条曲线：某个数据集 / 划分的某个方向。"""

    dataset: str
    direction: str
    split: str | None  # "val" / "train"；None 表示不区分划分
    label: str
    color: str
    linestyle: str
    marker: str
    linewidth: float = 1.8
    alpha: float = 1.0


@dataclass
class Row:
    """图里的一排：标题 + 若干条曲线 + 参与绘制的 epoch。"""

    label: str
    series: list[Series]
    epochs: list[Epoch]


def build_rows(epochs: list[Epoch], info: RunInfo, t: dict, lang: str) -> list[Row]:
    """把解析到的数据集组织成“排”。

    val 与 train 同时存在时合并成一排，一排 4 条曲线（T2I/I2T × 验证/训练）。
    """
    present = {d for e in epochs for d in e.metrics}

    color = {"t2i": "#1f77b4", "i2t": "#d95f02"}
    train_color = {"t2i": "#6baed6", "i2t": "#f4a261"}
    marker = {"t2i": "o", "i2t": "s"}
    train_marker = {"t2i": "^", "i2t": "v"}
    linestyle = {"t2i": "-", "i2t": "--"}

    def epochs_of(datasets: tuple[str, ...]) -> list[Epoch]:
        return [e for e in epochs if any(d in e.metrics for d in datasets)]

    def mk(
        dataset: str,
        direction: str,
        split: str | None,
        legend: str | None = None,
    ) -> Series:
        is_train = split == "train"
        return Series(
            dataset=dataset,
            direction=direction,
            split=split,
            label=legend if legend is not None else t["dir"][direction],
            color=(train_color if is_train else color)[direction],
            linestyle=linestyle[direction],
            marker=(train_marker if is_train else marker)[direction],
            linewidth=1.5 if is_train else 1.8,
            alpha=1.0,
        )

    rows: list[Row] = []

    for ds in ("coco", "flickr"):
        if ds in present:
            rows.append(
                Row(
                    label=DATASET_LABELS[ds],
                    series=[mk(ds, "t2i", None), mk(ds, "i2t", None)],
                    epochs=epochs_of((ds,)),
                )
            )

    has_val = "val" in present
    has_train = "train" in present
    if has_val or has_train:
        combined = has_val and has_train
        series: list[Series] = []
        for split in ("val", "train"):
            if split not in present:
                continue
            suffix = ""
            if combined:
                suffix = " " + t["split_short"][split]
                if split == "train" and info.train_eval_images:
                    n_txt = f"（{info.train_eval_images}）" if lang == "zh" else f" ({info.train_eval_images})"
                    suffix += n_txt
            for direction in ("t2i", "i2t"):
                legend = f"{direction.upper()}{suffix}" if combined else None
                series.append(mk(split, direction, split, legend))
        rows.append(
            Row(
                label=t["val_train"] if combined else (t["val"] if has_val else t["train"]),
                series=series,
                epochs=epochs_of(("val", "train")),
            )
        )

    if "eval" in present:
        rows.append(
            Row(
                label=DATASET_LABELS["eval"],
                series=[mk("eval", "t2i", None), mk("eval", "i2t", None)],
                epochs=epochs_of(("eval",)),
            )
        )

    return [row for row in rows if row.epochs]


def plot(epochs: list[Epoch], info: RunInfo, out_path: Path, lang: str, dpi: int, show: bool = False) -> Path:
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    t = TEXT[lang]
    cjk = pick_cjk_font()
    if lang == "zh" and cjk is None:
        lang = "en"
        t = TEXT[lang]
    if cjk:
        plt.rcParams["font.sans-serif"] = [cjk, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.edgecolor"] = "#bbbbbb"
    plt.rcParams["axes.labelcolor"] = "#333333"
    plt.rcParams["text.color"] = "#333333"
    plt.rcParams["xtick.color"] = "#555555"
    plt.rcParams["ytick.color"] = "#555555"

    # 只保留真正有指标的数据集与 epoch
    rows = build_rows(epochs, info, t, lang)
    if not rows:
        raise ValueError("日志里没有解析到任何 [coco]/[flickr]/[val]/[train] 评估指标。")

    nrows, ncols = len(rows), len(PANELS)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.9 * ncols, 3.9 * nrows + 1.9),
        sharex=True,
        squeeze=False,
    )
    fig.patch.set_facecolor("white")

    for r, row in enumerate(rows):
        xs = [e.idx for e in row.epochs]
        n = max(xs) if xs else 1
        for c, (metric, k) in enumerate(PANELS):
            ax = axes[r][c]
            ymax = 0.0
            # (x, y%, color) —— 每条曲线各自的最高点
            bests: list[tuple[int, float, str]] = []
            for s in row.series:
                ys = [e.get(s.dataset, s.direction, metric, k) for e in row.epochs]
                points = [(x, y) for x, y in zip(xs, ys) if y is not None]
                if not points:
                    continue
                px, py = zip(*points)
                y_pct = [v * 100 for v in py]
                ax.plot(
                    px,
                    y_pct,
                    color=s.color,
                    linestyle=s.linestyle,
                    marker=s.marker,
                    markersize=3.6 if s.split == "train" else 4.0,
                    linewidth=s.linewidth,
                    alpha=s.alpha,
                    label=s.label,
                    zorder=3,
                )
                i_best = max(range(len(y_pct)), key=lambda i: y_pct[i])
                ymax = max(ymax, y_pct[i_best])
                bests.append((px[i_best], y_pct[i_best], s.color))

            title = (t["recall"] if metric == "recall" else t["ndcg"]).format(k=k)
            ax.set_title(f"{row.label} · {title}", fontsize=11, pad=6)
            ax.grid(True, color="#e6e6e6", linewidth=0.8, zorder=0)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if ymax > 0:
                ax.set_ylim(0, ymax * 1.18)
            if r == nrows - 1:
                ax.set_xlabel(t["xlabel"], fontsize=10)
            if c == 0:
                ax.set_ylabel(t["ylabel"], fontsize=10)
            step = 1 if n <= 12 else (2 if n <= 24 else 5)
            ax.set_xticks(list(range(1, n + 1, step)))
            ax.set_xlim(0.5, n + 0.5)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
            # 共享 x 轴时也让每一排都显示刻度数字
            ax.tick_params(labelsize=9, labelbottom=True)
            ax.legend(
                loc="lower right",
                fontsize=7.5 if len(row.series) > 2 else 8,
                frameon=False,
                handlelength=2.2,
            )

            # 每条曲线各自的最高点都标数值；两点挨得太近时把较低的那条标到点下方
            below: set[int] = set()
            for i, (xi, yi, _) in enumerate(bests):
                for j, (xj, yj, _) in enumerate(bests):
                    if i != j and yi < yj and abs(xi - xj) <= 1 and (yj - yi) <= 0.07 * ymax:
                        below.add(i)
            for i, (bx, by, bcolor) in enumerate(bests):
                is_below = i in below
                ha = "right" if bx >= n - 0.5 else ("left" if bx <= 1.5 else "center")
                ax.scatter(
                    [bx],
                    [by],
                    s=52,
                    facecolor="none",
                    edgecolor=bcolor,
                    linewidth=1.6,
                    zorder=5,
                )
                ax.annotate(
                    f"{by:.1f}%",
                    xy=(bx, by),
                    xytext=(0, -12 if is_below else 8),
                    textcoords="offset points",
                    ha=ha,
                    va="top" if is_below else "bottom",
                    fontsize=8.5,
                    fontweight="bold",
                    color=bcolor,
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.85),
                    zorder=6,
                )

    title = t["title"].format(tag=info.tag)
    if info.best_score is not None:
        title += f"   ({t['best']} {info.best_score:.4f})"
    fig.suptitle(title, fontsize=13.5, y=0.985)

    bottom = 0.155 if nrows >= 2 else 0.235
    fig.subplots_adjust(left=0.06, right=0.985, top=0.93 if nrows >= 2 else 0.88, bottom=bottom, hspace=0.28, wspace=0.22)

    stats_text = build_stat_lines(epochs, info, lang)
    fig.text(
        0.5,
        0.018,
        stats_text,
        ha="center",
        va="bottom",
        fontsize=10.0,
        linespacing=1.9,
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#fbfbfb", edgecolor="#d5d5d5", linewidth=0.9),
    )

    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=dpi, facecolor="white")
    except OSError:
        # 某些环境不允许直接覆盖已有文件：先删掉再写一次
        try:
            out_path.unlink(missing_ok=True)
            fig.savefig(out_path, dpi=dpi, facecolor="white")
        except OSError:
            # 仍然失败（如目录只读）：退回到当前目录，避免整个脚本失败
            fallback = Path.cwd() / out_path.name
            print(f"[warn] 无法写入 {out_path}，改存到 {fallback}")
            fig.savefig(fallback, dpi=dpi, facecolor="white")
            out_path = fallback
    plt.close(fig)
    print(f"[ok] 已保存图像: {out_path}")
    return out_path


# --------------------------------------------------------------------------- #
# 命令行
# --------------------------------------------------------------------------- #

def collect_logs(log_dir: Path) -> list[Path]:
    """列出目录下所有 .log 文件（按文件名排序）。"""
    if not log_dir.exists():
        return []
    return sorted(p for p in log_dir.glob("*.log") if p.is_file())


def report(epochs: list[Epoch], info: RunInfo, log_path: Path, prefix: str = "") -> None:
    """打印单个日志的解析摘要。"""
    stats = summarize(epochs)
    datasets = sorted({d for e in epochs for d in e.metrics})
    peak = f"{stats['peak']:.2f}GB" if stats["peak"] is not None else "n/a"
    avg = f"{stats['avg_time']:.1f}s" if stats["avg_time"] is not None else "n/a"
    print(
        f"{prefix}{log_path.name}: tag={info.tag} epochs={len(epochs)} "
        f"datasets={datasets or 'n/a'} peak={peak} avg_epoch={avg} bs={info.batch_size}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="批量解析 tool/logs 下的训练日志，绘制 recall / NDCG 折线图到 scratch/"
    )
    parser.add_argument("log", nargs="?", type=Path, help="只画单个日志（省略则批量处理 --log-dir）")
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR, help="批量模式的日志目录")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="批量模式的输出目录")
    parser.add_argument("-o", "--out", type=Path, help="单日志模式下的输出 PNG 路径")
    parser.add_argument("--lang", choices=["auto", "zh", "en"], default="auto", help="图内文字语言")
    parser.add_argument("--dpi", type=int, default=200, help="输出图像 DPI")
    parser.add_argument("--show", action="store_true", help="单日志模式下保存后弹窗显示")
    args = parser.parse_args(argv)

    single = args.log is not None
    if args.out and not single:
        print("[warn] -o/--out 只在单日志模式下生效，批量模式请用 --out-dir")
    if single:
        targets = [args.log]
        if not args.log.exists():
            raise SystemExit(f"日志不存在: {args.log}")
    else:
        targets = collect_logs(args.log_dir)
        if not args.log_dir.exists():
            raise SystemExit(f"日志目录不存在: {args.log_dir}")
        if not targets:
            raise SystemExit(f"{args.log_dir} 下没有 .log 文件")

    lang = args.lang
    if lang == "auto":
        lang = "zh" if pick_cjk_font() else "en"

    total = len(targets)
    ok = 0
    skipped: list[str] = []
    for idx, log_path in enumerate(targets, 1):
        prefix = "" if single else f"[{idx}/{total}] "
        epochs, info = parse_log(log_path)
        if not epochs or not any(e.metrics for e in epochs):
            print(f"{prefix}[skip] {log_path.name}: 没有解析到评估指标")
            skipped.append(log_path.name)
            continue

        report(epochs, info, log_path, prefix)

        if single and args.out:
            out = args.out
        else:
            out = args.out_dir / f"{log_path.stem}.png"
        try:
            plot(epochs, info, out, lang, args.dpi, show=bool(single and args.show))
        except Exception as exc:  # 单个日志失败不影响其余日志
            print(f"{prefix}[fail] {log_path.name}: {exc}")
            skipped.append(log_path.name)
            continue
        ok += 1

    out_dir = args.out.parent if (single and args.out) else args.out_dir
    print(f"\n[done] {ok}/{total} 张图已输出到 {out_dir}")
    if skipped:
        print(f"[skip] 未出图 {len(skipped)} 个: {', '.join(skipped)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())


if __name__ == "__main__":
    sys.exit(main())
