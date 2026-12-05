"""生成实验报告与答辩 PPT 所需的全部插图。

数据来源全部可追溯：
  - 结构图 / 概念图：按代码（src/model/Convnext.py、bert_model/BERT.py、ANN/HNSW.py）绘制
  - 数据图：report/build/logs.json（由 tool/parse_logs.py 从 data/records 解析）
  - 实验一热力图：data/data_store/convnext_image_features.pth 的真实特征
用法（仓库根目录）：
    python tool/make_figures.py            # 全量生成
    python tool/make_figures.py exp1 exp6  # 只生成指定前缀
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
LOGS = json.loads((ROOT / "report" / "build" / "logs.json").read_text(encoding="utf-8"))

# 统一视觉风格
BLUE, ORANGE, GREEN, RED, GRAY = "#2F6FBA", "#E08A3C", "#3E9B6B", "#C0504D", "#8C8C8C"
LIGHT = "#DCE6F2"
plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "axes.unicode_minus": False,
    "figure.dpi": 160,
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
    "axes.edgecolor": "#9A9A9A",
    "axes.linewidth": 0.8,
    "font.size": 10,
})


def _clean(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color="#E8E8E8", linewidth=0.8)
        ax.set_axisbelow(True)


def box(ax, x, y, w, h, text, fc=LIGHT, ec=BLUE, fs=9, tc="#1A1A1A", bold=False, r=0.02):
    ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec,
                               linewidth=1.1, zorder=2,
                               joinstyle="round"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=tc, zorder=3, fontweight="bold" if bold else "normal",
            linespacing=1.4)


def arrow(ax, x1, y1, x2, y2, color=GRAY, lw=1.1, style="-|>", ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw,
                                linestyle=ls, shrinkA=0, shrinkB=0))


def save(fig, name):
    path = FIG / name
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"  -> {path.name}")


# ---------------------------------------------------------------- exp1 结构图
def fig_convnext():
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.set_xlim(0, 11); ax.set_ylim(0, 3.4); ax.axis("off")

    xs = [0.15, 1.55, 3.05, 4.75, 6.45, 8.15, 9.55]
    labels = ["输入\n3×224×224", "Stem\n4×4/4 Conv\n+ LayerNorm",
              "Stage 1\n3× Block\n96 通道", "Stage 2\n3× Block\n192 通道",
              "Stage 3\n9× Block\n384 通道", "Stage 4\n3× Block\n768 通道",
              "LayerNorm\n+ 全局平均池化\n→ 768 维"]
    w, h, y = 1.25, 1.35, 1.0
    for i, (x, lab) in enumerate(zip(xs, labels)):
        fc = "#F2F2F2" if i in (0, 6) else LIGHT
        ec = GRAY if i in (0, 6) else BLUE
        box(ax, x, y, w, h, lab, fc=fc, ec=ec, fs=8)
        if i:
            arrow(ax, xs[i - 1] + w, y + h / 2, x, y + h / 2)

    for i in range(1, 5):
        ax.text(xs[i] + w / 2, y - 0.28, "↓ /4" if i < 5 else "", ha="center",
                fontsize=8, color=GRAY)
    ax.text(5.5, 3.05, "ConvNeXt-Tiny：把原分类头替换为恒等映射，取 768 维全局特征",
            ha="center", fontsize=10, color=BLUE, fontweight="bold")
    ax.text(5.5, 0.28, "本项目中该塔在实验一/二全程冻结；实验五第二阶段起解冻最后 3 个 stage",
            ha="center", fontsize=8.5, color=GRAY)
    save(fig, "fig_exp1_convnext.png")


def fig_bert():
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(0, 11); ax.set_ylim(0, 4.6); ax.axis("off")

    box(ax, 0.2, 1.95, 1.5, 0.8, "输入 token\n（≤32）", fc="#F2F2F2", ec=GRAY, fs=8)
    box(ax, 2.0, 1.75, 1.7, 1.2, "Token 嵌入\n+ 位置嵌入\n+ 类型嵌入", fs=8)
    box(ax, 4.0, 1.55, 1.9, 1.6, "Transformer\n编码器 × 12\n（768 维 / 12 头）", fs=8.5, bold=True)
    box(ax, 6.2, 1.95, 1.5, 0.8, "[CLS] 位置\n768 维", fs=8)
    box(ax, 8.0, 1.75, 1.3, 1.2, "文本特征\n768 维", fc="#FDF0E3", ec=ORANGE, fs=8)

    for a, b in ((1.7, 2.0), (3.7, 4.0), (5.9, 6.2), (7.7, 8.0)):
        arrow(ax, a, 2.35, b, 2.35)

    # 单层编码器展开
    ax.add_patch(plt.Rectangle((3.7, 0.15), 2.5, 1.25, facecolor="#FAFAFA",
                               edgecolor=GRAY, linewidth=1.0, linestyle="--"))
    box(ax, 3.85, 0.85, 1.05, 0.42, "多头注意力", fs=7.5)
    box(ax, 5.0, 0.85, 1.05, 0.42, "加 + LN", fs=7.5, fc="#F2F2F2", ec=GRAY)
    box(ax, 3.85, 0.3, 1.05, 0.42, "前馈网络", fs=7.5)
    box(ax, 5.0, 0.3, 1.05, 0.42, "加 + LN", fs=7.5, fc="#F2F2F2", ec=GRAY)
    ax.annotate("单层展开", xy=(4.95, 1.5), xytext=(4.95, 3.5), ha="center",
                fontsize=8, color=GRAY,
                arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.7, ls=":"))
    ax.text(5.5, 4.25, "BERT-base：12 层 / 768 隐层 / 12 头，取 [CLS] 作为句向量",
            ha="center", fontsize=10, color=BLUE, fontweight="bold")
    save(fig, "fig_exp1_bert.png")


def fig_attn_ln():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax in axes:
        ax.set_xlim(0, 5); ax.set_ylim(0, 3.6); ax.axis("off")

    ax = axes[0]
    ax.text(2.5, 3.4, "多头自注意力", ha="center", fontsize=10.5,
            color=BLUE, fontweight="bold")
    for i, (lab, y) in enumerate((("Q", 2.6), ("K", 1.95), ("V", 1.3))):
        box(ax, 0.1, y, 0.55, 0.45, lab, fs=9, bold=True)
        arrow(ax, 0.65, y + 0.22, 1.3, y + 0.22)
    box(ax, 1.3, 1.15, 1.0, 1.7, "线性投影\n拆成 12 头", fs=8)
    arrow(ax, 2.3, 2.0, 2.85, 2.0)
    box(ax, 2.85, 1.55, 1.1, 0.9, "缩放点积\n注意力", fs=8)
    arrow(ax, 3.95, 2.0, 4.3, 2.0)
    box(ax, 4.25, 1.5, 0.65, 1.0, "拼接\n+ W$^O$", fs=7.5)
    ax.text(2.5, 0.45, r"$\mathrm{Attn}(Q,K,V)=\mathrm{softmax}(QK^\top/\sqrt{d_k})V$",
            ha="center", fontsize=10.5)
    ax.text(2.5, 0.08, "每个头独立计算，再拼接投影；$d_k=d/h=64$",
            ha="center", fontsize=8, color=GRAY)

    ax = axes[1]
    ax.text(2.5, 3.4, "层归一化", ha="center", fontsize=10.5,
            color=BLUE, fontweight="bold")
    box(ax, 0.5, 2.2, 1.2, 0.5, "输入 x", fc="#F2F2F2", ec=GRAY, fs=8.5)
    arrow(ax, 1.1, 2.2, 1.1, 1.85)
    box(ax, 0.3, 1.3, 1.6, 0.55, "减均值 / 除标准差", fs=8)
    arrow(ax, 1.1, 1.3, 1.1, 1.0)
    box(ax, 0.3, 0.45, 1.6, 0.55, "仿射 γ·x̂ + β", fs=8)
    ax.text(3.6, 1.15,
            r"$\mathrm{LN}(x)=\gamma\odot\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta$"
            "\n\n对每个样本、每一层单独归一化；\n与 batch 无关，训练/推理一致。\n\n"
            "本实验用它稳定深层梯度，\n也是后续换 BatchNorm 的对照基线。",
            ha="center", va="center", fontsize=9, linespacing=1.6)
    save(fig, "fig_exp1_mha_ln.png")


def fig_convnext_block():
    """ConvNeXt Block 的内部结构：深度可分离大卷积核 + 倒瓶颈 + 残差。"""
    fig, ax = plt.subplots(figsize=(11, 3.9))
    ax.set_xlim(0, 11); ax.set_ylim(0, 3.9); ax.axis("off")

    xs = [0.15, 1.45, 2.75, 4.05, 5.35, 6.65, 7.95, 9.25]
    labels = ["输入 x\n[B, C, H, W]",
              "深度卷积\n7×7\n(groups=C)",
              "LayerNorm\n(逐通道)",
              "逐点卷积\n1×1\nC → 4C",
              "GELU",
              "逐点卷积\n1×1\n4C → C",
              "缩放\nLayer Scale",
              "输出\n[B, C, H, W]"]
    w, h, y = 1.2, 1.5, 1.05
    for i, (x, lab) in enumerate(zip(xs, labels)):
        fc = "#F2F2F2" if i in (0, 7) else LIGHT
        ec = GRAY if i in (0, 7) else BLUE
        box(ax, x, y, w, h, lab, fc=fc, ec=ec, fs=7.5)
        if i:
            arrow(ax, xs[i - 1] + w, y + h / 2, x, y + h / 2)

    # 残差连接：输入直连到相加处
    ax.plot([xs[0] + w / 2, xs[0] + w / 2], [y + h, 3.05], color=ORANGE, lw=1.4)
    ax.plot([xs[0] + w / 2, xs[6] + w / 2], [3.05, 3.05], color=ORANGE, lw=1.4)
    ax.annotate("", xy=(xs[6] + w / 2, y + h), xytext=(xs[6] + w / 2, 3.05),
                arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.4))
    ax.text(4.0, 3.18, "残差连接（输出 = 输入 + 变换）", ha="center",
            fontsize=8.5, color=ORANGE)

    # 倒瓶颈标注
    ax.annotate("", xy=(xs[3], y - 0.25), xytext=(xs[2] + w, y - 0.25),
                arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.1))
    ax.annotate("", xy=(xs[5], y - 0.25), xytext=(xs[4] + w, y - 0.25),
                arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.1))
    ax.plot([xs[3], xs[5] + w], [y - 0.25, y - 0.25], color=GREEN,
            lw=1.0, ls=":")
    ax.text(4.6, y - 0.55, "倒瓶颈：先扩 4 倍再压回，中间高维只在大卷积核之后",
            ha="center", fontsize=8, color=GREEN)

    ax.text(5.5, 3.7, "ConvNeXt Block：大卷积核深度卷积 + 倒瓶颈（扩展比 4）",
            ha="center", fontsize=11, color=BLUE, fontweight="bold")
    ax.text(5.5, 0.22,
            "每个 Stage 由若干个这样的 Block 串联；与 Transformer 的 Block 结构一一对应，"
            "但用 7×7 深度卷积替代自注意力",
            ha="center", fontsize=8, color=GRAY)
    save(fig, "fig_exp1_convnext_block.png")


def fig_exp1_heatmap():
    d = torch.load(ROOT / "data" / "data_store" / "convnext_image_features.pth",
                   map_location="cpu", weights_only=False)
    feats, labels = d["features"], d["labels"]
    order = sorted(range(len(labels)), key=lambda i: labels[i])
    x = F.normalize(feats, dim=-1)
    sim = (x @ x.T)[order][:, order].numpy()

    same, diff = [], []
    n = len(labels)
    for i in range(n):
        for j in range(i + 1, n):
            (same if labels[i] == labels[j] else diff).append(float(sim[i, j]))

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4),
                             gridspec_kw={"width_ratios": [1, 1.05], "wspace": 0.42})
    im = axes[0].imshow(sim, cmap="RdBu_r", vmin=-1, vmax=1)
    axes[0].set_title("图像特征余弦相似度矩阵（按类别排序）", fontsize=10.5, color=BLUE)
    axes[0].set_xlabel("样本序号"); axes[0].set_ylabel("样本序号")
    ticks = [5 + 10 * i for i in range(10)]
    names = [labels[i] for i in range(0, 100, 10)]
    axes[0].set_xticks(ticks); axes[0].set_xticklabels(names, rotation=90, fontsize=7)
    axes[0].set_yticks(ticks); axes[0].set_yticklabels(names, fontsize=7)
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.03, label="余弦相似度")

    axes[1].hist(diff, bins=50, color=BLUE, alpha=0.75, label=f"不同类（4500 对）均值 {np.mean(diff):.4f}")
    axes[1].hist(same, bins=50, color=ORANGE, alpha=0.85, label=f"同类（450 对）均值 {np.mean(same):.4f}")
    axes[1].set_title("同类 vs 不同类 相似度分布", fontsize=10.5, color=BLUE)
    axes[1].set_xlabel("余弦相似度"); axes[1].set_ylabel("对数")
    axes[1].legend(fontsize=8, frameon=False)
    _clean(axes[1])
    save(fig, "fig_exp1_heatmap.png")


# ---------------------------------------------------------------- exp2
def fig_dual_tower():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    titles = ["阶段一：仅训练投影层", "阶段二：解冻最后若干层 + 投影层"]
    for ax, title, unfreeze in zip(axes, titles, (False, True)):
        ax.set_xlim(0, 5.4); ax.set_ylim(0, 4.6); ax.axis("off")
        ax.text(2.7, 4.4, title, ha="center", fontsize=10.5, color=BLUE, fontweight="bold")

        # 图像塔
        c_img = "#F6C9A8" if unfreeze else "#EFEFEF"
        c_txt = "#F6C9A8" if unfreeze else "#EFEFEF"
        box(ax, 0.3, 2.55, 1.35, 1.3, ("ConvNeXt\n末 3 个 stage\n（解冻）" if unfreeze
                                      else "ConvNeXt\n（冻结）"), fc=c_img,
            ec=ORANGE if unfreeze else GRAY, fs=7.5)
        box(ax, 0.3, 1.35, 1.35, 1.0, "768 维", fc="#F2F2F2", ec=GRAY, fs=8)
        box(ax, 0.3, 0.35, 1.35, 0.8, "图像投影\n768→{embed}", fc="#FDE7CE", ec=ORANGE, fs=7.5)

        # 文本塔
        box(ax, 3.75, 2.55, 1.35, 1.3, ("BERT\n末 2 层\n（解冻）" if unfreeze
                                       else "BERT\n（冻结）"), fc=c_txt,
            ec=ORANGE if unfreeze else GRAY, fs=7.5)
        box(ax, 3.75, 1.35, 1.35, 1.0, "768×2 维", fc="#F2F2F2", ec=GRAY, fs=8)
        box(ax, 3.75, 0.35, 1.35, 0.8, "文本投影\n1536→{embed}", fc="#FDE7CE", ec=ORANGE, fs=7.5)

        # 共享空间
        box(ax, 2.15, 0.55, 1.1, 0.55, "共享空间", fc="#E4F0E8", ec=GREEN, fs=8, bold=True)
        arrow(ax, 1.65, 0.75, 2.15, 0.8, color=ORANGE)
        arrow(ax, 3.75, 0.75, 3.25, 0.8, color=ORANGE)
        arrow(ax, 0.97, 2.55, 0.97, 2.35)
        arrow(ax, 0.97, 1.35, 0.97, 1.15)
        arrow(ax, 4.42, 2.55, 4.42, 2.35)
        arrow(ax, 4.42, 1.35, 4.42, 1.15)
        ax.text(2.7, 0.2, "余弦相似度 / InfoNCE", ha="center", fontsize=8, color=GRAY)

    fig.text(0.5, 0.02, "橙色＝可训练，灰色＝冻结。阶段一只有投影层参与优化；阶段二把颜色扩展到两塔的末尾层",
             ha="center", fontsize=8.5, color=GRAY)
    save(fig, "fig_exp2_dual_tower.png")


def fig_infonce():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0),
                             gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axes[0]
    B = 10
    mat = np.zeros((B, B))
    for i in range(B):
        for j in range(B):
            mat[i, j] = 1.0 if i == j else 0.0
    ax.imshow(mat, cmap="Blues", vmin=-0.15, vmax=1)
    for i in range(B):
        for j in range(B):
            ax.text(j, i, "正" if i == j else "负", ha="center", va="center",
                    fontsize=7.5, color="white" if i == j else "#666666")
    ax.set_title("批内相似度矩阵（B=10）", fontsize=10.5, color=BLUE)
    ax.set_xlabel("文本（负样本候选）"); ax.set_ylabel("图像")
    ax.set_xticks([]); ax.set_yticks([])

    ax = axes[1]
    ax.axis("off")
    ax.text(0.5, 0.92, "InfoNCE 损失", ha="center", fontsize=10.5,
            color=BLUE, fontweight="bold", transform=ax.transAxes)
    ax.text(0.5, 0.74,
            r"$\mathcal{L}_{i}=-\log\dfrac{\exp(s_{ii}/\tau)}"
            r"{\sum_{j=1}^{B}\exp(s_{ij}/\tau)}$",
            ha="center", fontsize=15, transform=ax.transAxes)
    ax.text(0.5, 0.52,
            r"$\mathcal{L}=\frac{1}{2}\left(\mathcal{L}_{i\to t}+\mathcal{L}_{t\to i}\right)$",
            ha="center", fontsize=13, transform=ax.transAxes)
    ax.text(0.5, 0.34,
            "· $s_{ij}$ 为第 i 张图与第 j 条文本的余弦相似度\n"
            "· 对角线为正样本，其余 B−1 个为批内负样本\n"
            "· 温度 τ=0.07 放大分数差异\n"
            "· 双向各算一次再平均（CLIP 做法）\n"
            "· 随机基线 $\\ln B$",
            ha="center", va="top", fontsize=9.5, linespacing=1.7,
            transform=ax.transAxes)
    save(fig, "fig_exp2_infonce.png")


def fig_exp2_loss_recall():
    p = LOGS["projection"]["train_20261122_153703_final"]
    eps = [e["epoch"] for e in p["epochs"]]
    loss = [e["loss"] for e in p["epochs"]]
    r = p["recall"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    bs = int(float(p["hyper"].get("batch_size", 128)))
    base = float(np.log(bs))
    ax.plot(eps, loss, color=BLUE, lw=1.3)
    ax.axhline(base, color=GRAY, ls="--", lw=1,
               label=f"随机基线 ln({bs})={base:.3f}")
    ax.set_ylim(min(loss) - 0.15, base + 0.35)
    ax.set_xlabel("epoch"); ax.set_ylabel("InfoNCE 损失")
    ax.set_title(f"损失曲线（Flickr30k，{len(eps)} epoch，batch={bs}）",
                 fontsize=10.5, color=BLUE)
    ax.annotate(f"末轮 {loss[-1]:.4f}", xy=(eps[-1], loss[-1]),
                xytext=(eps[-1] * 0.62, loss[-1] + 0.35), fontsize=8.5, color=RED,
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=1))
    ax.legend(fontsize=8, frameon=False)
    _clean(ax)

    ax = axes[1]
    width = 0.36
    idx = np.arange(2)
    t2i = [r["val_T2I@1"], r["val_T2I@5"]]
    i2t = [r["val_I2T@1"], r["val_I2T@5"]]
    ax.bar(idx - width / 2, t2i, width, color=BLUE, label="T2I 文本查图")
    ax.bar(idx + width / 2, i2t, width, color=ORANGE, label="I2T 图查文本")
    for x, v in zip(idx - width / 2, t2i):
        ax.text(x, v + 0.015, f"{v:.3f}", ha="center", fontsize=8)
    for x, v in zip(idx + width / 2, i2t):
        ax.text(x, v + 0.015, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(idx); ax.set_xticklabels(["Recall@1", "Recall@5"])
    ax.set_ylim(0, 0.9)
    ax.set_title("双向检索召回（验证集）", fontsize=10.5, color=BLUE)
    ax.legend(fontsize=8, frameon=False)
    _clean(ax)
    save(fig, "fig_exp2_loss_recall.png")


# ---------------------------------------------------------------- exp3
def fig_hnsw_layers():
    fig, ax = plt.subplots(figsize=(7.8, 5.6))
    ax.set_xlim(0, 10); ax.set_ylim(-0.75, 6.3); ax.axis("off")

    layers = [(5.05, 6, 0.80, 0.34, "第 2 层（稀疏，跨度大）"),
              (3.15, 12, 1.35, 0.52, "第 1 层"),
              (1.00, 20, 1.95, 0.72, "第 0 层（稠密，承载全部向量）")]
    pts = []
    for k, (cy, cnt, rx, ry, name) in enumerate(layers):
        ang = np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, cnt, endpoint=False)
        xs = 5.05 + rx * np.cos(ang)
        ys = cy + ry * np.sin(ang)
        pts.append((xs, ys))
        ax.text(0.05, cy, name, fontsize=8.5, color=GRAY, va="center")
        for i in range(cnt):          # 同层环形连边
            ax.plot([xs[i], xs[(i + 1) % cnt]], [ys[i], ys[(i + 1) % cnt]],
                    color="#C9D7E8", lw=0.9, zorder=1)
        ax.scatter(xs, ys, s=40 if k == 0 else 30, color=BLUE,
                   edgecolor="white", linewidth=0.6, zorder=3)

    # 入口点：顶层节点 0（正上方）
    ex, ey = pts[0][0][0], pts[0][1][0]
    ax.scatter([ex], [ey], s=170, facecolor="none", edgecolor=GREEN,
               linewidth=2.0, zorder=4)
    ax.text(ex, ey + 0.42, "入口点（顶层）", ha="center", fontsize=8.5, color=GREEN)

    # 逐层下沉：每层选正上方的节点
    path = [(ex, ey)]
    for k in range(1, 3):
        nx, ny = pts[k][0][0], pts[k][1][0]
        path.append((nx, ny))
        arrow(ax, path[-2][0], path[-2][1] - 0.1, nx, ny + 0.16, color=GREEN, lw=1.4)
    ax.scatter([path[1][0]], [path[1][1]], s=90, color=GREEN, zorder=5)
    ax.scatter([path[2][0]], [path[2][1]], s=90, color=GREEN, zorder=5)

    # 底层沿边贪心移动到目标（右侧节点）
    tx, ty = pts[2][0][9], pts[2][1][9]
    seq = list(range(10))
    for a, b in zip(seq[:-1], seq[1:]):
        ax.plot([pts[2][0][a], pts[2][0][b]], [pts[2][1][a], pts[2][1][b]],
                color=ORANGE, lw=2.2, zorder=2)
    ax.scatter([tx], [ty], s=170, facecolor="none", edgecolor=RED,
               linewidth=2.0, zorder=4)
    ax.text(tx + 0.15, ty + 0.30, "目标向量", ha="center", fontsize=8.5, color=RED)

    ax.text(5.05, 6.15, "HNSW：分层可导航小世界图", ha="center",
            fontsize=12, color=BLUE, fontweight="bold")
    ax.text(5.05, -0.62,
            "查询从顶层入口贪心向更近的邻居移动，逐层下沉，"
            "在第 0 层取 top-K；\nm 控制邻居数，efConstruction / efSearch 控制候选池大小",
            ha="center", fontsize=8.3, color=GRAY, linespacing=1.6)
    save(fig, "fig_exp3_hnsw.png")


def fig_exp3_efsearch():
    ef = [10, 16, 32, 64, 128, 256]
    lat = [0.092, 0.109, 0.157, 0.238, 0.421, 0.785]
    ov = [80.5, 87.9, 95.7, 98.9, 99.8, 100.0]
    brute = 3.48

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    ax = axes[0]
    ax.plot(ef, lat, "o-", color=BLUE, lw=1.6, ms=5, label="HNSW")
    ax.axhline(brute, color=RED, ls="--", lw=1.2, label=f"暴力检索 {brute} ms")
    ax.set_xscale("log", base=2); ax.set_xlabel("efSearch"); ax.set_ylabel("单查询延迟 (ms)")
    ax.set_title("efSearch 对延迟的影响", fontsize=10.5, color=BLUE)
    ax.annotate(f"提速 {brute/lat[3]:.1f} 倍", xy=(64, lat[3]), xytext=(90, 1.6),
                fontsize=8.5, color=GREEN,
                arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1))
    ax.legend(fontsize=8, frameon=False)
    _clean(ax)

    ax = axes[1]
    ax.plot(ef, ov, "s-", color=ORANGE, lw=1.6, ms=5)
    ax.axhline(98.9, color=GRAY, ls=":", lw=1)
    ax.set_xscale("log", base=2); ax.set_xlabel("efSearch")
    ax.set_ylabel("与暴力 top-10 重合率 (%)")
    ax.set_title("efSearch 对重合率的影响", fontsize=10.5, color=BLUE)
    ax.annotate("选 64：98.9%\n延迟仅 0.24 ms", xy=(64, 98.9), xytext=(12, 92),
                fontsize=8.5, color=GREEN,
                arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1))
    _clean(ax)
    save(fig, "fig_exp3_efsearch.png")


# ---------------------------------------------------------------- exp4
def fig_exp4_arch():
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.set_xlim(0, 11); ax.set_ylim(0, 4.4); ax.axis("off")

    box(ax, 0.2, 1.5, 1.9, 1.5, "浏览器\n原生 HTML/CSS/JS\n搜索框 + 结果网格",
        fc="#F2F2F2", ec=GRAY, fs=8)
    box(ax, 2.7, 1.4, 2.5, 1.7, "FastAPI 后端\n/api/search/text\n/api/search/image\n/images/<文件名>",
        fs=8)
    box(ax, 5.8, 2.55, 2.3, 1.0, "编码器（常驻显存/内存）\nConvNeXt + BERT\n+ 投影层", fs=8,
        fc="#FDF0E3", ec=ORANGE)
    box(ax, 5.8, 1.35, 2.3, 0.95, "图库向量\nN × 256", fs=8,
        fc="#E4F0E8", ec=GREEN)
    box(ax, 5.8, 0.25, 2.3, 0.85, "HNSW 索引\nfaiss / 自实现", fs=8,
        fc="#E4F0E8", ec=GREEN)
    box(ax, 8.9, 1.35, 1.9, 1.2, "caption 表\n文件名 → 文本", fs=8,
        fc="#F2F2F2", ec=GRAY)

    arrow(ax, 2.1, 2.4, 2.7, 2.3); arrow(ax, 2.7, 2.1, 2.1, 2.2)
    arrow(ax, 5.2, 2.7, 5.8, 3.0); arrow(ax, 5.8, 2.8, 5.2, 2.9)
    arrow(ax, 6.95, 2.55, 6.95, 2.32)
    arrow(ax, 6.95, 1.35, 6.95, 1.12, style="<|-|>")
    arrow(ax, 8.1, 1.8, 8.9, 1.9, style="<|-|>")

    ax.text(5.5, 4.15, "端到端系统：模型与索引只在启动时加载一次，所有请求共享",
            ha="center", fontsize=10.5, color=BLUE, fontweight="bold")
    ax.text(5.5, 0.05, "冷启动约 5.3 s（模型加载 + 图库投影 + 建索引 + 预热一次前向）",
            ha="center", fontsize=8.3, color=GRAY)
    save(fig, "fig_exp4_arch.png")


# ---------------------------------------------------------------- exp5
def _val_series(name, tag=None):
    """取某次训练的验证集曲线；tag 为 None 时自动识别（coco / val / metrics）。"""
    t = LOGS["train"][name]
    if tag is None:
        tags = {k for e in t["epochs"] for k in e["evals"]}
        tag = "coco" if "coco" in tags else ("val" if "val" in tags else "metrics")
    eps, t2i10, i2t10, t2i1, i2t1 = [], [], [], [], []
    for e in t["epochs"]:
        blk = e["evals"].get(tag, {})
        if "T2I@10" not in blk:
            continue
        eps.append(e["epoch"])
        t2i10.append(blk["T2I@10"]); i2t10.append(blk["I2T@10"])
        t2i1.append(blk["T2I@1"]); i2t1.append(blk["I2T@1"])
    return eps, t2i1, i2t1, t2i10, i2t10


def fig_exp5_flickr():
    runs = [("train_20261128_042707", "① 解冻+AdamW+两阶段"),
            ("train_20261128_054409", "② 加大训练量"),
            ("train_20261128_062840", "③ 加入训练集评估"),
            ("train_20261128_072709", "④ 减 epoch、加 batch"),
            ("train_20261128_081639", "⑤ 扩解冻+降 lr+embed512")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    ax = axes[0]
    best = []
    for name, lab in runs:
        _, _, _, t2i10, i2t10 = _val_series(name)
        best.append(max(t2i10[-1], i2t10[-1]))
        ax.plot(range(1, len(t2i10) + 1), t2i10, lw=1.4, label=lab)
    ax.axhline(0.85, color=RED, ls="--", lw=1)
    ax.text(1.2, 0.855, "目标 T2I@10 ≥ 0.85", fontsize=8, color=RED)
    ax.set_xlabel("epoch"); ax.set_ylabel("验证集 T2I@10")
    ax.set_title("文本查图 Recall@10 的逐轮演进", fontsize=10.5, color=BLUE)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    _clean(ax)

    ax = axes[1]
    labels = [lab for _, lab in runs]
    t2i = [_val_series(n)[3][-1] for n, _ in runs]
    i2t = [_val_series(n)[4][-1] for n, _ in runs]
    x = np.arange(len(runs)); w = 0.36
    ax.bar(x - w / 2, t2i, w, color=BLUE, label="T2I@10")
    ax.bar(x + w / 2, i2t, w, color=ORANGE, label="I2T@10")
    for xi, v in zip(x - w / 2, t2i):
        ax.text(xi, v + 0.008, f"{v:.3f}", ha="center", fontsize=7.5)
    for xi, v in zip(x + w / 2, i2t):
        ax.text(xi, v + 0.008, f"{v:.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{i+1}" for i in range(len(runs))])
    ax.set_ylim(0.7, 1.0)
    ax.set_xlabel("改进阶段"); ax.set_ylabel("末轮验证集 Recall@10")
    ax.set_title("各阶段收敛结果", fontsize=10.5, color=BLUE)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    _clean(ax)
    save(fig, "fig_exp5_flickr.png")


def fig_exp5_coco():
    runs = [("train_20261130_061637_coco01", "baseline"),
            ("train_20261130_175035_testCLS", "① 去掉 CLS"),
            ("train_20261201_023114_coco4", "② LLRD+MoCo"),
            ("train_20261201_064349_coco5", "③ MLP 投影"),
            ("train_20261205_073700_coco7", "④ 仅 MLP"),
            ("train_20261205_092423_coco8", "⑤ embed 回 256")]
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    x = np.arange(len(runs)); w = 0.38
    t2i = [_val_series(n, "coco")[3][-1] for n, _ in runs]
    i2t = [_val_series(n, "coco")[4][-1] for n, _ in runs]
    ax.bar(x - w / 2, t2i, w, color=BLUE, label="T2I@10")
    ax.bar(x + w / 2, i2t, w, color=ORANGE, label="I2T@10")
    base_t, base_i = t2i[0], i2t[0]
    ax.axhline(base_t, color=BLUE, ls=":", lw=1)
    ax.axhline(base_i, color=ORANGE, ls=":", lw=1)
    for xi, v in zip(x - w / 2, t2i):
        d = (v - base_t) * 100
        ax.text(xi, v + 0.006, f"{v:.3f}\n({d:+.2f})", ha="center", fontsize=7.2)
    for xi, v in zip(x + w / 2, i2t):
        d = (v - base_i) * 100
        ax.text(xi, v + 0.006, f"{v:.3f}\n({d:+.2f})", ha="center", fontsize=7.2)
    ax.set_xticks(x); ax.set_xticklabels([lab for _, lab in runs], fontsize=8.5)
    ax.set_ylim(0.6, 0.95)
    ax.set_ylabel("COCO val 图库（5,000 图）Recall@10")
    ax.set_title("MS-COCO 上的各轮改进（末轮；括号为相对 baseline 的百分点变化）",
                 fontsize=10.5, color=BLUE)
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    _clean(ax)
    save(fig, "fig_exp5_coco.png")


def fig_exp5_gap():
    eps, t2i1, i2t1, t2i10, i2t10 = _val_series("train_20261128_062840", "val")
    t = LOGS["train"]["train_20261128_062840"]
    tr_t2i10, tr_i2t10 = [], []
    for e in t["epochs"]:
        blk = e["evals"].get("train", {})
        tr_t2i10.append(blk.get("T2I@10"))
        tr_i2t10.append(blk.get("I2T@10"))

    fig, ax = plt.subplots(figsize=(9, 3.9))
    ax.plot(eps, tr_t2i10, "o-", color="#B0B0B0", ms=3, lw=1.2, label="训练集 T2I@10")
    ax.plot(eps, t2i10, "o-", color=BLUE, ms=3, lw=1.5, label="验证集 T2I@10")
    ax.fill_between(eps, tr_t2i10, t2i10, color=BLUE, alpha=0.10)
    ax.set_xlabel("epoch"); ax.set_ylabel("T2I@10")
    ax.set_title("训练集与验证集的差距随 epoch 扩大（实验 5.1 第 3 步）",
                 fontsize=10.5, color=BLUE)
    ax.annotate("第 10 轮后验证集基本走平，\n训练集继续上升 → 过拟合",
                xy=(20, t2i10[-1]), xytext=(13.2, 0.86), fontsize=8.5, color=RED,
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=1))
    ax.legend(fontsize=8.5, frameon=False, loc="lower right")
    _clean(ax)
    save(fig, "fig_exp5_gap.png")


# ---------------------------------------------------------------- exp6
def fig_exp6_chain():
    labels = ["CPU 串行解码\n(eager)", "+ GPU 批量解码",
              "+ TensorRT", "+ 多线程解码",
              "+ CPU 多进程+TRT", "+ 预热与多次平均"]
    vals = [15661, 2388, 2236, 1339, 1086, 298]
    logs = ["030654", "030033", "022004", "040719", "041111", "041942"]

    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    colors = [GRAY, BLUE, BLUE, ORANGE, ORANGE, GREEN]
    bars = ax.bar(range(len(vals)), vals, color=colors, width=0.62)
    for i, (b, v) in enumerate(zip(bars, vals)):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.08, f"{v:,}",
                ha="center", fontsize=9, fontweight="bold")
        if i:
            ax.text(b.get_x() + b.get_width() / 2, v * 1.35,
                    f"−{(1 - v / vals[i-1]) * 100:.0f}%", ha="center",
                    fontsize=8, color=RED)
    ax.set_yscale("log")
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels([f"{l}\n{lg}" for l, lg in zip(labels, logs)], fontsize=8)
    ax.set_ylabel("每请求耗时 us/req（对数轴）")
    ax.set_title("图查文本链路的逐步优化（batch=64，COCO val 5,000 图图库）",
                 fontsize=10.5, color=BLUE)
    ax.set_ylim(150, 30000)
    _clean(ax)
    save(fig, "fig_exp6_chain.png")


def fig_exp6_breakdown():
    e = LOGS["eval"]["eval_20261204_203325"]
    med = [0.1, 2.0, 1.8, 0.1, 0.7, 10.9]
    p90 = [0.2, 8.9, 3.4, 0.1, 0.8, 17.4]
    names = ["取数", "拼接", "H2D", "补齐", "编码", "检索"]

    fig, ax = plt.subplots(figsize=(10, 3.8))
    x = np.arange(len(names)); w = 0.38
    ax.bar(x - w / 2, med, w, color=BLUE, label=f"中位数（合计 {sum(med):.1f} ms）")
    ax.bar(x + w / 2, p90, w, color=ORANGE, label="P90")
    for xi, v in zip(x - w / 2, med):
        ax.text(xi, v + 0.35, f"{v:.1f}", ha="center", fontsize=8)
    for xi, v in zip(x + w / 2, p90):
        ax.text(xi, v + 0.35, f"{v:.1f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylabel("每批耗时 (ms)")
    ax.set_title("端到端最终版本的逐段耗时分解（INT8 TensorRT + 7 个解码进程 + 固定批）",
                 fontsize=10.5, color=BLUE)
    ax.legend(fontsize=8.5, frameon=False)
    _clean(ax)
    save(fig, "fig_exp6_breakdown.png")


def fig_exp6_e2e():
    runs = [("eval_20261204_043521", "① 8 进程解码"),
            ("eval_20261204_054830", "② 固定批"),
            ("eval_20261204_080637", "③ FP8 量化"),
            ("eval_20261204_082104", "④ 主线程单核"),
            ("eval_20261204_203325", "⑤ INT8 量化")]
    p50, p99, qps = [], [], []
    for name, _ in runs:
        r = LOGS["eval"][name]["e2e_table"][0]
        p50.append(r["p50"]); p99.append(r["p99"]); qps.append(r["achieved_qps"])

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    ax = axes[0]
    x = np.arange(len(runs)); w = 0.36
    ax.bar(x - w / 2, p50, w, color=BLUE, label="P50")
    ax.bar(x + w / 2, p99, w, color=RED, label="P99")
    ax.axhline(500, color=GREEN, ls="--", lw=1.2)
    ax.text(2.55, 522, "SLA：P99 < 500 ms", fontsize=8, color=GREEN)
    for xi, v in zip(x + w / 2, p99):
        ax.text(xi, v + 18, f"{v:.0f}", ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels([lab for _, lab in runs], fontsize=8)
    ax.set_ylabel("单请求延迟 (ms)")
    ax.set_title("端到端延迟的演进（1,000 QPS 泊松到达）", fontsize=10.5, color=BLUE)
    ax.legend(fontsize=8.5, frameon=False)
    _clean(ax)

    ax = axes[1]
    ax.bar(x, qps, 0.55, color="#C9A227")
    ax.axhline(1000, color=RED, ls="--", lw=1.2)
    ax.text(0.05, 1010, "目标 1,000 QPS", fontsize=8, color=RED)
    for xi, v in zip(x, qps):
        ax.text(xi, v + 12, f"{v:.0f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([lab for _, lab in runs], fontsize=8)
    ax.set_ylim(0, 1150)
    ax.set_ylabel("实际 QPS")
    ax.set_title("实际吞吐（目标 1,000 QPS）", fontsize=10.5, color=BLUE)
    _clean(ax)
    save(fig, "fig_exp6_e2e.png")


def fig_exp6_ann_argument():
    """说明为什么在 5 万量级不需要 ANN：搜索只占一次查询总计算量的一小部分。"""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    labels = ["编码（ConvNeXt）", "检索（GPU 暴力 top-k）"]
    vals = [85.1 + 116.7, 0.53]  # 实验四实测：T2I 85.1 / I2T 116.7，检索 0.53
    ax.barh(labels, vals, color=[BLUE, ORANGE], height=0.45)
    for i, v in enumerate(vals):
        ax.text(v + 2, i, f"{v:.2f} ms", va="center", fontsize=9)
    ax.set_xlim(0, 240)
    ax.set_xlabel("单次查询耗时 (ms)")
    ax.set_title("实验四：检索仅占端到端耗时的 0.3%", fontsize=10.5, color=BLUE)
    ax.text(30, 0.55, "此时再做 ANN 索引，收益上限不到 1%",
            fontsize=8.5, color=RED)
    _clean(ax, grid_axis="x")

    ax = axes[1]
    n = np.array([5e3, 2.5e4, 1e5, 5e5, 1e6, 5e6])
    # 用最终版实测点（N=25014 时检索 10.9 ms）做线性外推，仅作量级示意
    t_search = 10.9 * n / 25014
    t_encode = np.full_like(n, 0.7)
    ax.loglog(n, t_search, "o-", color=ORANGE, label="检索（GPU 暴力，按实测线性外推）")
    ax.loglog(n, t_encode, "s--", color=BLUE, label="编码（INT8 TensorRT 实测 0.7 ms）")
    ax.axvline(25014, color=GRAY, ls=":", lw=1)
    ax.text(2.6e4, 0.05, "本实验图库\n25,014", fontsize=7.5, color=GRAY)
    ax.set_xlabel("图库规模 N"); ax.set_ylabel("单次查询耗时 (ms)")
    ax.set_title("检索与编码的成本交叉（量级示意）", fontsize=10.5, color=BLUE)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    _clean(ax, grid_axis="both")
    save(fig, "fig_exp6_ann_argument.png")


def fig_exp5_flickr_loss():
    """Flickr 各阶段的训练损失曲线。损失除以 ln(batch) 归一化，便于跨 batch 比较。"""
    runs = [("train_20261128_042707", "① 解冻+AdamW+两阶段", BLUE),
            ("train_20261128_054409", "② 加大训练量", "#5B93D0"),
            ("train_20261128_062840", "③ 加入训练集评估", ORANGE),
            ("train_20261128_072709", "④ 减 epoch、加 batch", "#D9A05B"),
            ("train_20261128_081639", "⑤ 扩解冻+降 lr+embed512", GREEN)]

    fig, ax = plt.subplots(figsize=(9.6, 4.0))
    for name, lab, color in runs:
        t = LOGS["train"][name]
        eps = [e["epoch"] for e in t["epochs"]]
        loss = [e["loss"] for e in t["epochs"]]
        bs = int((t.get("args") or {}).get("batch_size", 256))
        ax.plot(eps, [x / np.log(bs) for x in loss], lw=1.4, color=color,
                label=f"{lab}（batch {bs}）")

    ax.axhline(1.0, color=RED, ls="--", lw=1)
    ax.text(1.2, 1.02, "随机基线 loss = ln(batch)", fontsize=8, color=RED)
    ax.set_xlabel("epoch"); ax.set_ylabel("归一化损失  loss / ln(batch)")
    ax.set_title("Flickr30k：各阶段的训练损失曲线（归一化后可跨 batch 比较）",
                 fontsize=10.5, color=BLUE)
    ax.set_ylim(0.06, 1.08)
    ax.legend(fontsize=8, frameon=False, loc="center right")
    _clean(ax)
    save(fig, "fig_exp5_flickr_loss.png")


def fig_exp5_coco_curves():
    """MS-COCO 各轮改进的逐 epoch 召回曲线。"""
    runs = [("train_20261130_061637_coco01", "baseline", "#9A9A9A"),
            ("train_20261130_175035_testCLS", "① 去掉 CLS", BLUE),
            ("train_20261201_023114_coco4", "② LLRD+MoCo", "#5B93D0"),
            ("train_20261201_064349_coco5", "③ MLP 投影", ORANGE),
            ("train_20261205_073700_coco7", "④ 仅 MLP", "#D9A05B"),
            ("train_20261205_092423_coco8", "⑤ embed 回 256", GREEN)]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), sharey=False)
    for ax, key, title in ((axes[0], "T2I@10", "文本查图 T2I@10"),
                           (axes[1], "I2T@10", "图查文本 I2T@10")):
        for name, lab, color in runs:
            t = LOGS["train"][name]
            eps, vals = [], []
            for e in t["epochs"]:
                blk = e["evals"].get("coco", {})
                if key in blk:
                    eps.append(e["epoch"])
                    vals.append(blk[key])
            if eps:
                ax.plot(eps, vals, "o-", ms=2.6, lw=1.4, color=color, label=lab)
        ax.set_xlabel("epoch"); ax.set_ylabel(key)
        ax.set_title(title, fontsize=10.5, color=BLUE)
        _clean(ax)
    axes[0].legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.suptitle("MS-COCO：各轮改进的逐 epoch 召回曲线（图库 5,000 图）",
                 fontsize=11, color=BLUE, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "fig_exp5_coco_curves.png")


def fig_slide_overfit():
    """答辩用：阶段③ 训练集 vs 验证集的 T2I@1，突出过拟合的剪刀差。"""
    t = LOGS["train"]["train_20261128_062840"]
    eps = [e["epoch"] for e in t["epochs"]]
    val = [e["evals"]["val"]["T2I@1"] for e in t["epochs"]]
    tr = [e["evals"]["train"]["T2I@1"] for e in t["epochs"]]

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.plot(eps, tr, "o-", color=ORANGE, lw=2.2, ms=4.5, label="训练集（前 1014 张）")
    ax.plot(eps, val, "o-", color=BLUE, lw=2.2, ms=4.5, label="验证集（1,014 张）")
    ax.fill_between(eps, val, tr, color=ORANGE, alpha=0.10)

    peak = max(range(len(val)), key=lambda i: val[i])
    ax.scatter([eps[peak]], [val[peak]], s=110, facecolor="none",
               edgecolor=BLUE, linewidth=2.2, zorder=5)
    ax.annotate(f"第 {eps[peak]} 轮见顶 {val[peak]:.3f}\n之后不升反降",
                xy=(eps[peak], val[peak]), xytext=(eps[peak] + 1.2, val[peak] + 0.12),
                fontsize=11, color=BLUE,
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.3))

    last = len(eps) - 1
    ax.annotate("", xy=(eps[last], tr[last]), xytext=(eps[last], val[last]),
                arrowprops=dict(arrowstyle="<|-|>", color=RED, lw=2))
    ax.text(eps[last] - 0.4, (tr[last] + val[last]) / 2, f"差 {tr[last]-val[last]:.3f}",
            ha="right", va="center", fontsize=13, color=RED, fontweight="bold")

    ax.set_xlabel("epoch", fontsize=12)
    ax.set_ylabel("T2I@1", fontsize=12)
    ax.tick_params(labelsize=11)
    ax.set_title("阶段③：加入训练集评估后，过拟合一目了然", fontsize=13, color=BLUE)
    ax.legend(fontsize=11, frameon=False, loc="upper left")
    ax.set_ylim(0.15, 0.95)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#E8E8E8", lw=0.9)
    ax.set_axisbelow(True)
    save(fig, "fig_slide_overfit.png")


def fig_hnsw_search():
    """HNSW 的两个启发式：查询时的逐层贪心、建图时的邻居分散选择。"""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2),
                             gridspec_kw={"width_ratios": [1.3, 1]})

    # ---------- 左：逐层贪心 + 第 0 层候选池 ----------
    ax = axes[0]
    ax.set_xlim(0, 10.4); ax.set_ylim(0, 6.2); ax.axis("off")
    QX, QY = 9.45, 1.35

    rows = [(5.15, "第 2 层（稀疏）", [1.0, 2.6, 4.2, 6.0, 7.6, 9.0]),
            (3.25, "第 1 层",        [0.8, 2.2, 3.6, 5.0, 6.4, 7.8, 8.9]),
            (1.35, "第 0 层（稠密）", [0.6, 1.7, 2.9, 4.1, 5.3, 6.3, 7.2, 7.9, 8.5, 9.15])]
    paths = [[4.2, 6.0, 7.6, 9.0], [8.9], [7.9, 8.5, 9.15]]

    for li, (y, name, xs) in enumerate(rows):
        ax.scatter(xs, [y] * len(xs), s=26, color="#A8BCD6", zorder=3)
        ax.text(0.1, y + 0.45, name, fontsize=9, color=GRAY, ha="left")
        ps = paths[li]
        for node in ps:
            ax.scatter([node], [y], s=62, color=BLUE, zorder=5)
        for u, v in zip(ps[:-1], ps[1:]):
            ax.annotate("", xy=(v - 0.12, y), xytext=(u + 0.12, y),
                        arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.6))
        if li < 2:
            ax.annotate("", xy=(ps[-1], rows[li + 1][0] + 0.28), xytext=(ps[-1], y - 0.22),
                        arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.5, ls="--"))

    # 候选池
    pool = Ellipse((8.85, 1.35), 1.55, 0.72, fill=False, ls="--",
                   edgecolor=ORANGE, lw=1.4, zorder=4)
    ax.add_patch(pool)
    ax.text(8.35, 2.02, "候选池（efSearch 个）", fontsize=8.5, color=ORANGE, ha="center")

    ax.scatter([QX], [QY], marker="*", s=300, color=RED, zorder=7)
    ax.text(QX + 0.05, QY - 0.55, "查询 q", fontsize=9.5, color=RED, ha="center")

    ax.text(5.2, 6.0, "查询：逐层贪心 + 第 0 层候选池", fontsize=11,
            color=BLUE, ha="center", fontweight="bold")
    ax.text(5.2, 0.08, "上层只往更近的邻居走（不做穷举）；第 0 层用堆逐个扩展，取最近 K 个",
            fontsize=8.5, color=GRAY, ha="center")

    # ---------- 右：启发式邻居选择 ----------
    ax = axes[1]
    ax.set_xlim(-1.3, 5.3); ax.set_ylim(-1.4, 5.3); ax.set_aspect("equal"); ax.axis("off")
    q = np.array([0.0, 0.0])
    cands = np.array([[1.45, 0.45], [1.85, 1.55], [3.5, 0.65], [0.55, 2.5], [3.0, 3.0]])
    names = ["c1", "c2", "c3", "c4", "c5"]
    picked = {0, 2, 3, 4}
    ax.scatter(*q, marker="*", s=300, color=RED, zorder=7)
    ax.text(0, -0.62, "查询 q", fontsize=9.5, color=RED, ha="center")
    for i, (x, y) in enumerate(cands):
        ok = i in picked
        ax.plot([0, x], [0, y], ls=":", color="#CFCFCF", lw=0.9, zorder=1)
        ax.scatter(x, y, s=64, color=GREEN if ok else "#BDBDBD", zorder=5)
        ax.text(x + 0.12, y + 0.12, names[i], fontsize=9.5,
                color=GREEN if ok else "#999999")
        if not ok:
            ax.scatter(x, y, marker="x", s=140, color=RED, lw=2, zorder=6)
    ax.annotate("", xy=tuple(cands[1]), xytext=tuple(cands[0]),
                arrowprops=dict(arrowstyle="<|-|>", color=RED, lw=1.4))
    ax.text(2.05, 0.92, "与 c1 太近\n→ 跳过", fontsize=8.5, color=RED)

    ax.text(2.0, 5.05, "建图：启发式邻居选择", fontsize=11, color=BLUE,
            ha="center", fontweight="bold")
    ax.text(2.0, -1.2, "判据：若候选与已选邻居的距离 < 它与查询的距离，就跳过\n"
                       "→ 邻居方向分散，图不会被一个局部簇堵死",
            fontsize=8.5, color=GRAY, ha="center")

    fig.tight_layout()
    save(fig, "fig_exp3_search.png")


def main(argv):
    picks = argv[1:] or ["exp1", "exp2", "exp3", "exp4", "exp5", "exp6"]
    table = {
        "exp1": [fig_convnext, fig_convnext_block, fig_bert, fig_attn_ln,
                 fig_exp1_heatmap],
        "exp2": [fig_dual_tower, fig_infonce, fig_exp2_loss_recall],
        "exp3": [fig_hnsw_layers, fig_hnsw_search, fig_exp3_efsearch],
        "exp4": [fig_exp4_arch],
        "exp5": [fig_exp5_flickr, fig_exp5_flickr_loss, fig_exp5_coco,
                 fig_exp5_coco_curves, fig_exp5_gap],
        "exp6": [fig_exp6_chain, fig_exp6_breakdown, fig_exp6_e2e,
                 fig_exp6_ann_argument],
        "slide": [fig_slide_overfit],
    }
    for key in picks:
        print(f"[{key}]")
        for fn in table[key]:
            fn()


if __name__ == "__main__":
    main(sys.argv)
