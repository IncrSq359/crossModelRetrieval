"""生成答辩 PPT（16:9，43 页，完整可视化版）。

本版相对上一版的改动：
  · 第 9 页把"余弦 + 相似度矩阵 + 验证"合并成一页
  · 起点、为什么只做 I2T、解码、量化收益、混合+大图库等页改为**数据表 + 要点**，
    以真实实验数字替代占位感很强的大卡片
  · 新增"按请求看解码占比"一页，用表 7-1 的数据推出解码是瓶颈
  · 优化链全景移到实验六末尾作为总结
  · 实验五的阶段页统一为 做了什么 / 为什么这么做 / 结果 / 分析，并标注参考论文

用法（仓库根目录）：
    python tool/build_pptx.py
产出：
    report/答辩PPT_跨模态检索.pptx
"""

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
EQ = ROOT / "report" / "equations"
BUILD = ROOT / "report" / "build"
OUT = ROOT / "report" / "答辩PPT_跨模态检索.pptx"

W, H = Inches(13.333), Inches(7.5)
ACCENT = RGBColor(0x2F, 0x6F, 0xBA)
ACCENT_L = RGBColor(0xE8, 0xF0, 0xFA)
DARK = RGBColor(0x1A, 0x1A, 0x1A)
GRAY = RGBColor(0x6E, 0x6E, 0x6E)
RED = RGBColor(0xC0, 0x50, 0x4D)
GREEN = RGBColor(0x3E, 0x9B, 0x6B)
ORANGE = RGBColor(0xE0, 0x8A, 0x3C)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT_EN = "Times New Roman"
FONT_CN = "微软雅黑"

TOPBAR = Inches(1.86)
BOTTOM = Inches(6.92)


# ----------------------------------------------------------------- 基础设施
def set_font(run, size, bold=False, color=DARK, cn=FONT_CN, en=FONT_EN):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = en
    rpr = run.font._rPr
    for tag in ("a:ea", "a:cs"):
        el = rpr.find(qn(tag))
        if el is None:
            el = rpr.makeelement(qn(tag), {})
            rpr.append(el)
        el.set("typeface", cn)
    latin = rpr.find(qn("a:latin"))
    if latin is not None:
        latin.set("typeface", en)


def textbox(slide, left, top, width, height):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = 0
    tf.margin_top = tf.margin_bottom = 0
    return tf


def add_title(slide, title, kicker=None):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.62), Inches(0.55),
                                 Inches(0.09), Inches(0.58))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()
    tf = textbox(slide, Inches(0.88), Inches(0.46), Inches(11.9), Inches(0.8))
    r = tf.paragraphs[0].add_run()
    r.text = title
    set_font(r, 24, bold=True, color=DARK)
    if kicker:
        tf2 = textbox(slide, Inches(0.9), Inches(1.16), Inches(11.9), Inches(0.4))
        r2 = tf2.paragraphs[0].add_run()
        r2.text = kicker
        set_font(r2, 12, color=GRAY)
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.62), Inches(1.66),
                                  Inches(12.1), Pt(1.1))
    line.fill.solid()
    line.fill.fore_color.rgb = RGBColor(0xDC, 0xE2, 0xEA)
    line.line.fill.background()


def add_footer(slide, page, total):
    tf = textbox(slide, Inches(0.62), Inches(7.02), Inches(8), Inches(0.3))
    r = tf.paragraphs[0].add_run()
    r.text = "跨模态检索：从特征对齐到高并发服务"
    set_font(r, 9, color=RGBColor(0x9A, 0x9A, 0x9A))
    tf2 = textbox(slide, Inches(11.4), Inches(7.02), Inches(1.3), Inches(0.3))
    p2 = tf2.paragraphs[0]
    p2.alignment = PP_ALIGN.RIGHT
    r2 = p2.add_run()
    r2.text = f"{page} / {total}"
    set_font(r2, 9, color=RGBColor(0x9A, 0x9A, 0x9A))


def picture_wh(path, max_w, max_h):
    iw, ih = Image.open(path).size
    scale = min(max_w / iw, max_h / ih)
    return int(iw * scale), int(ih * scale)


def place_picture(slide, path, left, top, max_w, max_h):
    w, h = picture_wh(path, max_w, max_h)
    slide.shapes.add_picture(str(path), left + (max_w - w) // 2,
                             top + (max_h - h) // 2, width=w, height=h)
    return h


def bullet_block(slide, items, left, top, width, height, size=13, gap=8):
    tf = textbox(slide, left, top, width, height)
    first = True
    for item in items:
        text, kind = item if isinstance(item, tuple) else (item, "bullet")
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(gap)
        p.line_spacing = 1.18
        if kind == "bullet":
            r0 = p.add_run()
            r0.text = "▪  "
            set_font(r0, size - 1, color=ACCENT, bold=True)
            head, _, rest = text.partition("：")
            r = p.add_run()
            r.text = head + ("：" if rest else "")
            set_font(r, size, bold=True, color=DARK)
            if rest:
                r2 = p.add_run()
                r2.text = rest
                set_font(r2, size, color=RGBColor(0x33, 0x33, 0x33))
        else:
            r = p.add_run()
            r.text = text
            set_font(r, size if kind == "plain" else size - 1.5,
                     color=RGBColor(0x33, 0x33, 0x33) if kind == "plain" else GRAY)
    return tf


def data_table(slide, headers, rows, left, top, width, col_w=None,
               fs=9.5, header_fs=9.5, row_h=Inches(0.34), header_h=Inches(0.36)):
    """带表头的紧凑数据表：表头深蓝、隔行浅底，无边框（靠底色区分）。"""
    n_row, n_col = len(rows) + 1, len(headers)
    shape = slide.shapes.add_table(n_row, n_col, left, top, width,
                                   header_h + row_h * len(rows))
    table = shape.table
    table.first_row = True

    if col_w:
        total = sum(col_w)
        for i, w_ratio in enumerate(col_w):
            table.columns[i].width = int(width * w_ratio / total)
    table.rows[0].height = header_h
    for i in range(1, n_row):
        table.rows[i].height = row_h

    def fill_cell(cell, text, size, bold, color, fill, align=PP_ALIGN.CENTER):
        cell.fill.solid()
        cell.fill.fore_color.rgb = fill
        cell.margin_left = Inches(0.06)
        cell.margin_right = Inches(0.06)
        cell.margin_top = Inches(0.02)
        cell.margin_bottom = Inches(0.02)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf = cell.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = align
        r = p.add_run()
        r.text = text
        set_font(r, size, bold=bold, color=color)

    for j, head in enumerate(headers):
        fill_cell(table.cell(0, j), head, header_fs, True, WHITE, ACCENT)
    for i, row in enumerate(rows, start=1):
        bg = WHITE if i % 2 else RGBColor(0xF4, 0xF7, 0xFB)
        for j, val in enumerate(row):
            fill_cell(table.cell(i, j), str(val), fs, False,
                      DARK, bg, PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER)
    return shape


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def new_slide(prs, title, kicker=None):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(s, title, kicker)
    return s


def cite(slide, text):
    """右下角参考来源。"""
    tf = textbox(slide, Inches(3.6), Inches(6.48), Inches(9.2), Inches(0.45))
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    p.line_spacing = 1.1
    r = p.add_run()
    r.text = "参考：" + text
    set_font(r, 7.5, color=RGBColor(0x9A, 0x9A, 0x9A))


# ----------------------------------------------------------------- 复合版式
def slide_figure(prs, title, kicker, img, bullets=(), note="",
                 mode="top", img_w=Inches(11.9), size=12, cap_h=Inches(3.92)):
    s = new_slide(prs, title, kicker)
    if mode in ("top", "only"):
        max_h = cap_h if bullets else (BOTTOM - TOPBAR - Inches(0.1))
        w, h = picture_wh(img, img_w, max_h)
        s.shapes.add_picture(str(img), int((W - w) / 2), TOPBAR, width=w, height=h)
        if bullets:
            bullet_block(s, bullets, Inches(0.85), TOPBAR + h + Inches(0.12),
                         Inches(11.7), BOTTOM - TOPBAR - h - Inches(0.12), size=size, gap=6)
    elif mode == "left":
        max_h = BOTTOM - TOPBAR
        place_picture(s, img, Inches(0.5), TOPBAR, Inches(7.2), max_h)
        bullet_block(s, bullets, Inches(8.0), TOPBAR + Inches(0.05),
                     Inches(4.85), max_h, size=size, gap=9)
    else:
        max_h = BOTTOM - TOPBAR
        place_picture(s, img, Inches(5.45), TOPBAR, Inches(7.2), max_h)
        bullet_block(s, bullets, Inches(0.85), TOPBAR + Inches(0.05),
                     Inches(4.5), max_h, size=size, gap=9)
    if note:
        notes(s, note)
    return s


def slide_two_figures(prs, title, kicker, img1, lab1, img2, lab2, bullets=(),
                      note="", size=11.5):
    s = new_slide(prs, title, kicker)
    half = Inches(6.0)
    for img, lab, left in ((img1, lab1, Inches(0.55)), (img2, lab2, Inches(6.85))):
        w, h = picture_wh(img, half, Inches(3.3))
        s.shapes.add_picture(str(img), left, TOPBAR, width=w, height=h)
        tf = textbox(s, left, TOPBAR + h + Inches(0.05), half, Inches(0.3))
        r = tf.paragraphs[0].add_run()
        r.text = lab
        set_font(r, 9.5, color=GRAY)
    if bullets:
        bullet_block(s, bullets, Inches(0.85), Inches(5.35), Inches(11.7),
                     Inches(1.4), size=size, gap=6)
    if note:
        notes(s, note)
    return s


def slide_formulas(prs, title, kicker, formulas, bullets=(), note=""):
    s = new_slide(prs, title, kicker)
    y = TOPBAR + Inches(0.06)
    for name, w_in, cap in formulas:
        path = EQ / name
        max_w, max_h = Inches(w_in), Inches(1.05)
        w, h = picture_wh(path, max_w, max_h)
        s.shapes.add_picture(str(path), Inches(0.85), y, width=w, height=h)
        tf = textbox(s, Inches(0.85), y + h + Inches(0.06), max_w, Inches(0.34))
        r = tf.paragraphs[0].add_run()
        r.text = cap
        set_font(r, 9, color=GRAY)
        y = y + h + Inches(0.6)
    if bullets:
        bullet_block(s, bullets, Inches(6.5), TOPBAR + Inches(0.1),
                     Inches(6.3), Inches(4.7), size=11.5, gap=8)
    if note:
        notes(s, note)
    return s


def coco_crop(path):
    BUILD.mkdir(parents=True, exist_ok=True)
    out = BUILD / (Path(path).stem + "_coco.png")
    if not out.is_file():
        im = Image.open(path)
        w, h = im.size
        im.crop((0, 0, w, int(h * 0.46))).save(out)
    return out


# ----------------------------------------------------------------- 开篇
def slide_cover(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, H)
    bg.fill.solid()
    bg.fill.fore_color.rgb = RGBColor(0xF7, 0xF9, 0xFC)
    bg.line.fill.background()
    accent = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.9), Inches(2.1),
                                Inches(0.12), Inches(1.5))
    accent.fill.solid()
    accent.fill.fore_color.rgb = ACCENT
    accent.line.fill.background()
    tf = textbox(s, Inches(1.25), Inches(2.0), Inches(11), Inches(1.0))
    r = tf.paragraphs[0].add_run()
    r.text = "跨模态检索：从特征对齐到高并发服务"
    set_font(r, 34, bold=True, color=DARK)
    tf2 = textbox(s, Inches(1.28), Inches(2.92), Inches(11), Inches(0.5))
    r2 = tf2.paragraphs[0].add_run()
    r2.text = "数据结构与算法挑战实验 · 实验一至实验六"
    set_font(r2, 16, color=ACCENT)
    tf3 = textbox(s, Inches(1.28), Inches(3.62), Inches(11), Inches(0.5))
    r3 = tf3.paragraphs[0].add_run()
    r3.text = "答辩汇报　|　王麒瑞　2025080910020　|　2026 年 12 月"
    set_font(r3, 13.5, color=GRAY)
    tf4 = textbox(s, Inches(1.28), Inches(5.35), Inches(10.6), Inches(0.9))
    r4 = tf4.paragraphs[0].add_run()
    r4.text = "验收指标：吞吐 ≥ 1000 QPS　·　单请求 P99 < 500 ms　·　召回降幅 ≤ 1%"
    set_font(r4, 12.5, color=RGBColor(0x44, 0x44, 0x44))
    notes(s, "各位老师好，我是王麒瑞。汇报按报告的链路展开：先讲三个实验的原理，"
             "再逐页推进实验五和实验六的优化过程，最后补混合负载与大图库的验证。")


def slide_problem(prs):
    s = new_slide(prs, "要解决的问题", "为什么跨模态检索比单模态难一个量级")
    bullet_block(s, [
        "本质困难：两张图可以比像素统计，两句话可以比词分布，但图和文之间没有天然可比性",
        "技术选择：用双塔把两侧映射进同一向量空间，检索退化为一次矩阵乘法或近邻搜索",
        "工程约束：离线可预存、查询只过一座塔、批处理摊薄固定开销",
    ], Inches(0.9), Inches(2.1), Inches(11.6), Inches(2.3), size=14.5, gap=11)
    box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.9), Inches(4.3),
                             Inches(11.5), Inches(1.25))
    box.fill.solid()
    box.fill.fore_color.rgb = ACCENT_L
    box.line.color.rgb = RGBColor(0xC5, 0xD8, 0xEE)
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.3)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    r = tf.paragraphs[0].add_run()
    r.text = "六个实验的主线：先证明“特征即坐标”，再搭桥、解决规模、组装系统，最后把“准”和“快”做到位"
    set_font(r, 14, bold=True, color=ACCENT)
    notes(s, "跨模态检索的核心难点是模态鸿沟。我们的选择是双塔：两个塔独立编码，只在最后做点积。")


def slide_roadmap(prs):
    s = new_slide(prs, "技术路线", "六个实验，三个递进的问题")
    steps = [("实验一", "特征验证", "100 张图\n余弦相似度"),
             ("实验二", "跨模态对齐", "双塔 + InfoNCE"),
             ("实验三", "规模问题", "HNSW 索引"),
             ("实验四", "系统集成", "FastAPI 服务"),
             ("实验五", "做准", "Flickr → COCO"),
             ("实验六", "做快", "1000 QPS / P99")]
    x0, y0 = Inches(0.75), Inches(2.35)
    w, h, gap = Inches(1.78), Inches(1.45), Inches(0.23)
    for i, (tag, name, desc) in enumerate(steps):
        x = x0 + i * (w + gap)
        box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y0, w, h)
        box.fill.solid()
        box.fill.fore_color.rgb = ACCENT if i < 4 else ORANGE
        box.line.fill.background()
        tf = box.text_frame
        tf.word_wrap = True
        tf.margin_top = Inches(0.1)
        for j, (txt, size) in enumerate(((tag, 11.5), (name, 14), (desc, 9.5))):
            p = tf.paragraphs[0] if j == 0 else tf.add_paragraph()
            p.alignment = PP_ALIGN.CENTER
            rr = p.add_run()
            rr.text = txt
            set_font(rr, size, bold=j < 2, color=WHITE)
        if i < len(steps) - 1:
            ar = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, x + w + Inches(0.02),
                                    y0 + h / 2 - Inches(0.07),
                                    gap - Inches(0.04), Inches(0.14))
            ar.fill.solid()
            ar.fill.fore_color.rgb = RGBColor(0xB8, 0xC6, 0xD8)
            ar.line.fill.background()
    bullet_block(s, [
        "实验一~三：讲原理（编码器结构、三个核心算式、双塔与 InfoNCE、HNSW 的两种启发式）",
        "实验五、六：逐页推进优化过程，每一步给出训练曲线或耗时数据",
    ], Inches(0.9), Inches(4.35), Inches(11.5), Inches(1.1), size=13, gap=7)
    notes(s, "整体路线六个实验：先验证特征，再用双塔对齐，然后解决规模、组装系统，"
             "最后在 Flickr 和 COCO 上做准、在真实并发下做快。")


# ----------------------------------------------------------------- 实验一
def slide_convnext(prs):
    s = slide_figure(prs, "实验一·图像塔：ConvNeXt-Tiny",
                 "去掉分类头取 768 维全局特征；四个 Stage 深度 3/3/9/3",
                 FIG / "fig_exp1_convnext.png",
                 bullets=["输入 224×224 经 Stem（4×4 卷积）进入四个 Stage",
                          "每个 Stage 之间用 2×2 卷积下采样，通道 96 → 192 → 384 → 768",
                          "末尾 LayerNorm + 全局平均池化，输出 768 维向量"],
                 mode="top", img_w=Inches(11.9), size=12,
                 note="图像塔用 ConvNeXt-Tiny，把分类头换成恒等映射，取全局平均池化后的 768 维。")


def slide_block(prs):
    s = new_slide(prs, "实验一·ConvNeXt Block：大卷积核 + 倒瓶颈",
                  "每个 Stage 由若干个 Block 串联；结构与 Transformer Block 一一对应")
    place_picture(s, FIG / "fig_exp1_convnext_block.png", Inches(0.45), TOPBAR,
                  Inches(8.2), Inches(3.3))
    bullet_block(s, [
        "7×7 深度卷积（groups = C）：扩大感受野，乘加极少",
        "1×1 卷积先扩 4 倍再压回：倒瓶颈，高维只在大卷积核之后",
        "Layer Scale + 残差：可学习的逐通道缩放，初值很小，稳定训练",
        "为什么这么设计：在相近感受野下比自注意力便宜，且利于 TensorRT 做算子融合",
    ], Inches(0.85), Inches(5.35), Inches(11.7), Inches(1.4), size=11, gap=4)
    notes(s, "Block 是 ConvNeXt 的核心：7×7 深度卷积扩大感受野，再用两个 1×1 卷积先扩 4 倍再压回。")


def slide_bert(prs):
    s = slide_figure(prs, "实验一·文本塔：BERT-base",
                 "12 层 Transformer / 768 隐层 / 12 头；取 [CLS] 作为句向量",
                 FIG / "fig_exp1_bert.png",
                 bullets=["三层嵌入相加：Token 嵌入 + 位置嵌入 + 类型嵌入",
                          "12 层编码器堆叠，每层是「多头注意力 → 加&LN → 前馈 → 加&LN」",
                          "位置编码原始方案为正弦函数，本项目改用可学习的位置嵌入"],
                 mode="top", img_w=Inches(11.9), size=12,
                 note="文本塔是手写的 BERT-base：12 层、768 维、12 个头。")


def slide_attn_ln(prs):
    s = slide_figure(prs, "实验一·注意力与层归一化",
                 "多头自注意力负责聚合，层归一化负责稳定深层训练",
                 FIG / "fig_exp1_mha_ln.png",
                 bullets=["多头：Q/K/V 拆成 12 个头并行（d_k = d/h = 64），各自算注意力后拼接再投影",
                          "层归一化：对每个样本、每一层单独归一化，与 batch 无关，训练与推理行为一致",
                          "两者共同决定 12 层 Transformer 能否稳定训练；下一页给出三个式子的完整形式"],
                 mode="top", img_w=Inches(11.8), size=11.5,
                 note="多头让不同子空间关注不同关系；层归一化和 batch 无关，训练推理一致。")


def slide_core_formulas(prs):
    s = slide_formulas(prs, "实验一·三个核心算式",
                       "缩放点积注意力、层归一化、正弦位置编码",
                       [("eq_01.png", 5.0, "缩放点积注意力 + 多头拼接：Q·Kᵀ 除以 √d_k 抑制内积过大"),
                        ("eq_02.png", 2.6, "层归一化：减均值除标准差后做仿射变换"),
                        ("eq_03.png", 3.6, "正弦位置编码（本实验改用可学习位置嵌入）")],
                       bullets=["√d_k 的作用：d_k = 64 时内积量级随维度增长，不缩放会让 softmax 饱和",
                                "LN 的 γ、β 是可学习参数，初始化为 1 和 0",
                                "位置编码提供顺序信息；句长固定截断到 32，可学习嵌入更直接",
                                "三条式子分别对应：注意力怎么算、怎么稳住、顺序怎么来"],
                       note="三个式子是 Transformer 的骨架。除以根号 d_k 是因为内积量级随维度增长。")


def slide_cos_verify(prs):
    """实验一：余弦相似度 + 相似度矩阵 + 验证，合并为一页。"""
    s = new_slide(prs, "实验一·余弦相似度与验证：两个模态是两套坐标系",
                  "先归一化再点积；100 张图两两比较 = 一次 100×768 @ 768×100 的矩阵乘")
    place_picture(s, EQ / "eq_04.png", Inches(0.7), Inches(1.92), Inches(3.0), Inches(0.8))
    tf = textbox(s, Inches(0.7), Inches(2.78), Inches(4.9), Inches(0.9))
    r = tf.paragraphs[0].add_run()
    r.text = "取值范围 [−1, 1]。先做 L2 归一化，点积直接等于余弦——\n" \
             "这一步是后续所有实验的基础，也是批量检索能写成矩阵乘的原因。"
    set_font(r, 9, color=GRAY)
    bullet_block(s, [
        "含义：衡量两个向量方向的接近程度，与长度无关",
        "读图：按类别排序后，对角线出现十个红色方块即同类聚集",
        "图像结果：同类 0.4797 / 异类 0.0390，差距 0.4407",
        "文本结果：同类 1.0000 / 异类 0.9275，差距仅 0.0725",
        "结论：两个空间数值范围完全不同，直接算余弦没有意义，必须搭桥",
    ], Inches(0.7), Inches(3.72), Inches(4.95), Inches(2.6), size=10, gap=5)
    place_picture(s, FIG / "fig_exp1_heatmap.png", Inches(5.7), Inches(1.9),
                  Inches(7.05), Inches(4.7))
    notes(s, "先讲余弦怎么算：先 L2 归一化，点积就等于余弦，两张图的相似度就是矩阵乘法。"
             "右图是 100 张图两两比较的矩阵：按类别排序后对角线出现十个红色方块，"
             "图像同类 0.4797、异类 0.0390，分得很开。但文本侧同类 1.0、异类也有 0.9275，"
             "几乎没区分度——这就证明了必须学一个投影。")


# ----------------------------------------------------------------- 实验二
def slide_dual_infonce(prs):
    s = new_slide(prs, "实验二·原理：双塔 + InfoNCE",
                  "晚期融合让图向量可离线预存；批内负例免费且稳定")
    place_picture(s, FIG / "fig_exp2_dual_tower.png", Inches(0.5), TOPBAR,
                  Inches(6.6), Inches(2.9))
    place_picture(s, EQ / "eq_05.png", Inches(7.45), Inches(2.0), Inches(3.3), Inches(1.7))
    bullet_block(s, [
        "对角线为正样本，其余 B−1 个为批内负样本；τ = 0.07",
        "双向各算一次再平均（CLIP 做法），随机基线 ln(B)",
        "按类均衡采样：每批来自不同类别，结构性消除假负例",
    ], Inches(7.2), Inches(3.95), Inches(5.6), Inches(2.6), size=11, gap=6)
    notes(s, "双塔的关键是晚期融合。训练用 InfoNCE，对角线是正样本、其余是批内负样本。")


def slide_infonce_curves(prs):
    s = slide_two_figures(prs, "实验二·批内负例与训练结果",
                          "左：批内相似度矩阵的结构；右：Flickr30k 上只训投影层的损失与召回",
                          FIG / "fig_exp2_infonce.png", "批内相似度矩阵：对角线正、其余负",
                          FIG / "fig_exp2_loss_recall.png", "损失曲线与双向召回（150 epoch）",
                          bullets=["损失从 2.87 降到 1.32，远低于随机基线 ln(128) = 4.85",
                                   "验证集 T2I@10 = 0.6434、I2T@10 = 0.7525——只训投影层只能到这个水平"],
                          note="左边是批内相似度矩阵，一个 batch 能免费产生 B×(B−1) 个负对。"
                               "右边损失降到 1.32，但 T2I@10 只有 0.6434。")


# ----------------------------------------------------------------- 实验三
def slide_hnsw_principle(prs):
    s = new_slide(prs, "实验三·原理：HNSW 的两种启发式",
                  "查询用逐层贪心 + 候选池，建图用“方向分散”的邻居选择")
    place_picture(s, FIG / "fig_exp3_hnsw.png", Inches(0.35), Inches(1.92),
                  Inches(4.35), Inches(3.2))
    place_picture(s, FIG / "fig_exp3_search.png", Inches(4.85), Inches(1.92),
                  Inches(8.1), Inches(3.2))
    bullet_block(s, [
        "结构代价：暴力检索 O(N·d)，HNSW 把查询降到 O(log N)（期望）",
        "查询：从顶层入口出发，每层只沿“更近”的方向移动，不再更近就下坠一层，全程不做穷举",
        "收尾：到第 0 层改用候选池，把附近 efSearch 个节点按距离入堆逐个扩展，取最近 K 个",
        "建图：邻居不取最近 m 个，而是跳过“与已选邻居太近”的候选，保证方向分散、图不被堵死",
        "代价：每条边两个整数 ID，额外内存 ∝ N·m；efSearch 是召回与延迟之间的旋钮",
    ], Inches(0.85), Inches(5.25), Inches(11.7), Inches(1.5), size=10.5, gap=4)
    notes(s, "HNSW 有两个启发式：查询逐层贪心 + 候选池；建图用方向分散的邻居选择。")


def slide_hnsw_build(prs):
    s = slide_figure(prs, "实验三·efSearch 的取舍与自实现对比",
                     "同一套 31,014 条向量；efSearch 决定召回与延迟",
                     FIG / "fig_exp3_efsearch.png",
                     bullets=["efSearch 从 10 到 256：重合率 80.5% → 100%，延迟 0.09 → 0.79 ms",
                              "取 64：3.48 → 0.238 ms，重合率 98.9%——工程上的折中",
                              "自实现 vs faiss：召回曲线几乎重合（算法对），但慢约 30 倍"],
                     mode="top", img_w=Inches(11.9), size=11,
                     note="efSearch 越大越接近暴力检索。取 64 时 0.238 毫秒、重合率 98.9%。")


def slide_hnsw_backend(prs):
    s = slide_figure(prs, "实验三·两种实现的延迟与召回",
                     "同一套向量、同一组参数（m=16、efC=200）",
                     FIG / "fig_exp3_backend.png",
                     bullets=["左：单查询延迟，faiss 0.0031~0.0322 ms，自实现 0.1335~1.0685 ms",
                              "右：与暴力 top-10 的重合率，两条曲线几乎完全重合",
                              "结论：算法实现正确，差距在工程优化——优先用成熟库"],
                     mode="top", img_w=Inches(11.9), size=11,
                     note="延迟差 30 倍，但召回曲线几乎重合，说明算法对、工程没做好。")


# ----------------------------------------------------------------- 实验四
def slide_exp4(prs):
    s = slide_figure(prs, "实验四·系统集成：把零件接成可用的服务",
                     "FastAPI + 常驻模型与索引，冷启动 5.3 s",
                     FIG / "fig_exp4_arch.png",
                     bullets=["单次查询 86 ms：编码 85.1 ms、检索 0.53 ms——检索只占 0.6%",
                              "模型与索引只在启动时加载一次，所有请求共享",
                              "当时据此判断：3 万量级不值得上 ANN，优化重心转向编码"],
                     mode="left", size=11.5,
                     note="最重要的产出是耗时分解：86 毫秒里检索只占 0.53 毫秒。")


# ----------------------------------------------------------------- 实验五
def slide_exp5_metrics(prs):
    s = slide_formulas(prs, "实验五·评价指标：Recall@K 与 NDCG@K",
                       "Recall 只看命中与否；NDCG 给靠前的命中更高权重",
                       [("eq_06.png", 3.6, "Recall@K：前 K 条里是否包含正确答案"),
                        ("eq_07.png", 3.0, "DCG@K / NDCG@K：按位置衰减，越靠前权重越高")],
                       bullets=["目标：Top-10 准确率 ≥ 85%，即 T2I@10 ≥ 0.85",
                                "两个指标一起报：Recall 看有没有找到，NDCG 看排得好不好",
                                "本实验以 Recall@10 为主指标，NDCG 作为辅证",
                                "两条数据链路：Flickr30k（验证图库 1,014 图）与 MS-COCO（5,000 图）"],
                       note="先统一评价口径。Recall@K 只看前 K 条里有没有正确答案；NDCG 按位置衰减。")


def slide_exp5_start(prs):
    s = new_slide(prs, "实验五·起点：只训投影层，句向量怎么取",
                  "Flickr30k，训练 29,000 图 / 验证 1,014 图；编码器全冻结，只训 393,728 参数")
    data_table(s,
               ["句向量方案", "T2I@10", "I2T@10", "综合分", "相对变化"],
               [["仅 [CLS]（预训练默认）", "0.6434", "0.7525", "0.4023", "—"],
                ["[CLS] ‖ 掩码平均池化", "0.7077", "0.7988", "0.4481", "+6.4 / +4.6 pt"]],
               Inches(0.9), Inches(1.95), Inches(11.5),
               col_w=[3.6, 1.4, 1.4, 1.4, 1.9], fs=11, header_fs=11,
               row_h=Inches(0.5), header_h=Inches(0.42))
    bullet_block(s, [
        "改进内容：把句向量从单独的 [CLS] 换成「掩码平均池化 ‖ [CLS]」拼接，投影输入 768 → 1536",
        "动机与依据：[CLS] 是预训练学出的聚合位，masked mean 保留全部 token 信息，两者互补；"
        "只改池化方式，不动模型结构、不增加训练成本",
        "结果：T2I@10 0.6434 → 0.7077（+6.4 pt），I2T@10 0.7525 → 0.7988（+4.6 pt）",
        "分析：这是整轮优化里最大的单步提升，而且不需要重训编码器——说明“取哪个向量”比“训练多久”更关键",
    ], Inches(0.9), Inches(3.55), Inches(11.6), Inches(3.0), size=11, gap=6)
    notes(s, "起点是编码器全冻结、只训投影层。第一个动作是换句向量：把掩码平均池化和 CLS 拼起来，"
             "T2I@10 从 0.6434 涨到 0.7077，涨了 6.4 个点，是整轮最大的单步提升。")


def stage_slide(prs, title, kicker, img, secs, note, crop=False, citation=None):
    """阶段页：图 + 四段式（做了什么 / 为什么这么做 / 结果 / 分析）。"""
    s = new_slide(prs, title, kicker)
    path = coco_crop(img) if crop else img
    w, h = picture_wh(path, Inches(8.6), Inches(3.2))
    s.shapes.add_picture(str(path), int((W - w) / 2), TOPBAR, width=w, height=h)
    bullet_block(s, secs, Inches(0.85), TOPBAR + h + Inches(0.12),
                 Inches(11.7), Inches(6.52) - (TOPBAR + h + Inches(0.12)),
                 size=10, gap=4)
    if citation:
        cite(s, citation)
    notes(s, note)


def slide_exp5_summary(prs):
    s = slide_figure(prs, "实验五·5.1 五阶段汇总",
                     "T2I@10 从 0.6434 到 0.8596，越过 0.85 目标线",
                     FIG / "fig_exp5_flickr.png",
                     bullets=["提升主要发生在第 1~15 轮，之后各阶段都在同一平台附近徘徊",
                              "阶段之间的差别更多在“收敛到多高”，而不是“收敛得多快”",
                              "过拟合被缓解但未根治：差距从 42.8 pt 收窄到 24.7 pt"],
                     mode="top", img_w=Inches(10.8), size=11,
                     note="五个阶段的汇总。")


def slide_switch(prs):
    s = new_slide(prs, "为什么要换到 MS-COCO", "5.1 的收益已经见底，需要一个更大的数据集检验结论")
    bullet_block(s, [
        "收益见底：第 8 步之后每轮提升不到 1 pt，继续挤同一套数据的性价比很低",
        "评估噪声：Flickr 验证集只有 1,014 图，0.5 pt 的差别可能落在抽样波动里",
        "结论待验：容量类改动（embed 512、MLP）在 29k 图上有效，在 20 倍数据上还成立吗",
        "数据规模：COCO 训练 118,287 图 / 591,753 条 caption，验证图库 5,000 图——是 Flickr 实验的约 5 倍",
    ], Inches(0.9), Inches(2.05), Inches(11.5), Inches(3.2), size=13.5, gap=11)
    box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.9), Inches(5.0),
                             Inches(11.5), Inches(1.1))
    box.fill.solid()
    box.fill.fore_color.rgb = ACCENT_L
    box.line.color.rgb = RGBColor(0xC5, 0xD8, 0xEE)
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.3)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    r = tf.paragraphs[0].add_run()
    r.text = "直接沿用 5.1 最终的参数作为 baseline，再逐轮做对照——不做大规模扫参，每轮只改一个变量"
    set_font(r, 13, bold=True, color=ACCENT)
    notes(s, "为什么换数据集？收益见底、评估噪声大、想验证结论能否迁移到 20 倍数据上。")


def slide_coco_summary(prs):
    s = slide_figure(prs, "实验五·5.2 五轮汇总：四条下降曲线的判读",
                 "末轮对比：括号内为相对 baseline 的百分点变化",
                 FIG / "fig_exp5_coco.png",
                 bullets=["四条下降曲线不是“收敛慢”，而是整条压在 baseline 之下——上限更低",
                          "唯一有效的调整是把结构压回最简：embed 256 + 单层线性，+0.28 pt",
                          "容量类改动的收益强烈依赖数据规模"],
                 mode="top", img_w=Inches(10.4), size=11,
                 note="五轮汇总。四条下降曲线不是收敛慢，而是上限更低。")


# ----------------------------------------------------------------- 实验六
def slide_exp6_goal(prs):
    s = slide_figure(prs, "实验六·先算清要不要上 ANN",
                 "目标 ≥1000 QPS、P99 < 500 ms、召回降幅 ≤ 1%",
                 FIG / "fig_exp6_ann_argument.png",
                 bullets=["当时成本结构：编码 85 ms、检索 0.53 ms，检索只占 0.6%",
                          "做 ANN 的收益上限不到 1%，却要额外承担建索引与一致性维护",
                          "结论：先放弃 ANN，直接 GPU 暴力检索，重心放到解码与编码"],
                 mode="top", img_w=Inches(11.4), size=11,
                 note="先算账：检索只占 0.6%，做 ANN 收益上限不到 1%，所以先放弃。")


def slide_exp6_why_i2t(prs):
    s = new_slide(prs, "实验六·为什么只死磕 I2T",
                  "表 7-1 的实测：批大小翻 8 倍，T2I 快 8 倍，I2T 几乎不动")
    data_table(s,
               ["批大小", "T2I 每请求 (µs)", "T2I 吞吐 (QPS)", "I2T 每请求 (µs)",
                "I2T 解码 (ms/批)", "I2T 编码 (ms/批)"],
               [["8", "974", "1,026", "24,216", "189.9", "7.0"],
                ["32", "239", "4,186", "23,725", "706.7", "9.0"],
                ["64", "121", "8,274", "24,322", "1,494.1", "18.8"]],
               Inches(0.9), Inches(1.95), Inches(11.6),
               col_w=[1.2, 1.7, 1.6, 1.7, 1.9, 1.7], fs=11, header_fs=10,
               row_h=Inches(0.44), header_h=Inches(0.5))
    bullet_block(s, [
        "数据怎么读：T2I 每请求 974 → 121 µs（随批线性变好）；I2T 24,216 → 24,322 µs（几乎不变）",
        "原因在分解列：I2T 的解码从 189.9 涨到 1,494.1 ms/批（逐张解码，批越大越堆），而编码只从 7.0 到 18.8 ms",
        "所以优化重心只能放在 I2T：它比 T2I 慢 200 倍，且批处理救不了它；T2I 没有解码，天然就快",
        "覆盖性：I2T 达标 ⇒ T2I 必然达标；把 I2T 修好等于同时覆盖两条链路",
    ], Inches(0.9), Inches(3.95), Inches(11.6), Inches(2.6), size=10.5, gap=6)
    notes(s, "这一页回答为什么只优化 I2T。批 64 时 T2I 每请求 121 微秒，I2T 要 24 毫秒，差 200 倍。"
             "看分解就明白：I2T 的解码从 189.9 涨到 1494 毫秒每批，批越大堆得越多，而编码只从 7 涨到 18.8。"
             "所以批处理救不了解码，优化重心只能放在 I2T。")


def slide_exp6_decode_share(prs):
    s = new_slide(prs, "实验六·按请求看：解码占了 96%",
                  "把每批耗时除以批大小，才看得出谁随批摊薄、谁不摊薄")
    data_table(s,
               ["批大小", "解码 / 请求 (ms)", "编码 / 请求 (ms)", "检索 / 请求 (ms)",
                "每请求合计 (ms)", "解码占比"],
               [["8", "23.74", "0.88", "≈0.06", "24.22", "98.0%"],
                ["32", "22.08", "0.28", "≈0.03", "23.73", "93.1%"],
                ["64", "23.35", "0.29", "≈0.02", "24.32", "96.0%"]],
               Inches(0.9), Inches(1.95), Inches(11.6),
               col_w=[1.2, 2.0, 1.9, 1.9, 1.9, 1.4], fs=11, header_fs=10,
               row_h=Inches(0.44), header_h=Inches(0.5))
    bullet_block(s, [
        "怎么算的：表 7-1 给的是每批耗时，除以批大小得到“每请求”，才能横向比较三项",
        "观察：编码 / 请求从 0.88 降到 0.29 ms（随批摊薄约 3 倍），解码 / 请求恒定在 22~24 ms",
        "结论：解码是逐张进行的，批处理对它完全无效——继续加批只会把同一份解码成本重复更多次",
        "所以第一步必须换解码的并行方式（GPU 批量 / 多进程），而不是继续调批大小",
    ], Inches(0.9), Inches(3.95), Inches(11.6), Inches(2.6), size=10.5, gap=6)
    notes(s, "这一页把每批耗时除以批大小，换算成每请求。编码从 0.88 降到 0.29 毫秒，随批摊薄；"
             "解码一直是 22 到 24 毫秒，纹丝不动。因为解码是逐张做的，批处理对它无效。"
             "所以第一步不是继续调批，而是换解码的并行方式。")


def slide_exp6_decode(prs):
    s = new_slide(prs, "实验六·解码方式的选择与优化",
                  "四条路径的实测对比：为什么最终不是用 GPU 解码")
    data_table(s,
               ["解码方案", "每请求 (µs)", "批 P50 (ms)", "解码耗时 (ms/批)", "说明"],
               [["CPU 串行（PIL 逐张）", "15,661", "—", "970.2", "基线，无并行"],
                ["GPU 批量（nvJPEG，8 线程）", "1,339", "85.5", "61.1", "GPU 解码，占显存"],
                ["CPU 8 线程", "1,339", "—", "61.1", "受 GIL 限制"],
                ["CPU 8 进程（最终）", "298", "12.4", "0.2", "解码被完全隐藏"]],
               Inches(0.9), Inches(1.95), Inches(11.6),
               col_w=[3.3, 1.5, 1.5, 1.8, 2.2], fs=10.5, header_fs=9.5,
               row_h=Inches(0.42), header_h=Inches(0.46))
    bullet_block(s, [
        "反直觉发现：nvJPEG 调用返回后 CPU 侧 157.0 ms ≈ 含同步总时间 157.1 ms——GPU 早算完，时间全在主机侧",
        "所以 GPU 解码没有真正并行：占显存、与编码抢 SM，批 P50 反而比 CPU 多进程差 7 倍（85.5 vs 12.4 ms）",
        "多线程受 GIL：串行 1,692 → 8 线程 1,339 µs，Amdahl 反推可并行部分只占 46%",
        "多进程才彻底隐藏：解码 0.2 ms 与编码完全重叠，瓶颈随即转移到编码（12.2 ms）",
    ], Inches(0.9), Inches(4.22), Inches(11.6), Inches(2.3), size=10, gap=5)
    notes(s, "解码试了四条路。PIL 逐张 970 毫秒一批；GPU 批量降到 128 毫秒，但剖析发现"
             "耗时全在主机侧，GPU 只是白占资源，批 P50 比 CPU 多进程差 7 倍。"
             "多线程受 GIL 限制；最终 CPU 8 进程，解码被完全隐藏。")


def slide_exp6_trt(prs):
    s = new_slide(prs, "实验六·把两个塔编译成 TensorRT 引擎",
                  "固定 shape + 算子融合：GPU 编码耗时砍掉近一半")
    data_table(s,
               ["口径", "PyTorch（eager）", "TensorRT 引擎", "变化"],
               [["GPU 编码（ms/批，批 64）", "21.3", "11.6", "−46%"],
                ["每请求耗时（µs）", "2,388", "2,236", "−6%"]],
               Inches(0.9), Inches(1.95), Inches(11.6),
               col_w=[3.4, 2.9, 2.4, 1.6], fs=12, header_fs=10.5,
               row_h=Inches(0.52), header_h=Inches(0.5))
    bullet_block(s, [
        "做法：把 ConvNeXt 与 BERT 两个塔的 forward 导出并编译成 TensorRT 引擎，按固定 shape profile 编译",
        "收益来源：层融合（Conv + BN + 激活合成一个 kernel）、减少 kernel launch 次数、预分配 IO 缓冲",
        "端到端的落差：此时解码还占每批 970 ms 的绝大部分，编码只有 21.3 ms——"
        "解码没解决之前，编码侧的优化在端到端上几乎看不见",
        "约束与代价：引擎按固定形状编译，动态批会触发重新分配 IO 与 workspace；后面第 9 步的“固定批”正是为它服务",
    ], Inches(0.9), Inches(3.6), Inches(11.6), Inches(2.9), size=11, gap=8)
    notes(s, "把两个塔编译成 TensorRT 引擎后，GPU 编码从 21.3 毫秒降到 11.6 毫秒，快了一半。"
             "但端到端每请求只从 2,388 降到 2,236 微秒，只快了 6%——因为那时候解码还占着一批 970 毫秒。"
             "这说明一个规律：优化要挑占比大的项，编码侧再快，在解码没解决之前也看不见。")


def slide_exp6_single_core(prs):
    s = new_slide(prs, "实验六·主线程单核：尾延迟的最后一块",
                  "表 7-6：五轮端到端口径的演进（目标 1,000 QPS，泊松到达）")
    data_table(s,
               ["轮次", "改动", "实际 QPS", "平均批", "P50 (ms)", "P99 (ms)"],
               [["①", "8 进程解码", "819", "58.8", "449.17", "1,061.70"],
                ["②", "改为固定批", "934", "43.9", "73.24", "399.89"],
                ["③", "FP8 量化", "924", "49.0", "147.52", "373.10"],
                ["④", "主线程单核", "978", "33.6", "31.35", "103.92"],
                ["⑤", "INT8 量化", "979", "37.3", "37.09", "95.95"]],
               Inches(0.9), Inches(1.95), Inches(11.6),
               col_w=[0.9, 2.4, 1.6, 1.4, 1.6, 1.6], fs=11, header_fs=10,
               row_h=Inches(0.38), header_h=Inches(0.44))
    bullet_block(s, [
        "现象：第③轮 P50 只有 147.52 ms、P99 却是 373.10 ms，长尾是典型的中位数 2.5 倍",
        "机制：9 个解码子进程 + PyTorch 默认开满的 intra-op 线程池，把负责发 CUDA kernel 的主线程挤出调度，"
        "造成几十到几百毫秒停顿；症状是分段计时的尖峰在“取数/拼接/H2D/编码/检索”之间跳跃",
        "做法：torch.set_num_threads(1) 把主线程限成单核，同时把解码进程从 8 降到 7，给主线程留出一个核",
        "结果：P99 从 373.10 降到 103.92 ms（−72%），QPS 反而从 924 升到 978——主线程不再被抢占后，流水线节拍更稳",
    ], Inches(0.9), Inches(4.35), Inches(11.6), Inches(2.2), size=10.5, gap=6)
    notes(s, "这一页是整轮优化里最“不像算法”的一步。第③轮时 P50 只有 147 毫秒，P99 却有 373 毫秒，"
             "长尾差了两倍半。原因是 9 个解码子进程加上 PyTorch 默认开满的线程池，"
             "把负责发 CUDA kernel 的主线程挤出了调度。把主线程限成单核、解码进程从 8 降到 7 之后，"
             "P99 掉到 103.92 毫秒，QPS 反而从 924 升到 978。")


def slide_exp6_quant_principle(prs):
    s = new_slide(prs, "实验六·量化的原理",
                  "把浮点权重映射到 int8 网格；关键是 PTQ 流程与算子融合")
    place_picture(s, EQ / "eq_09.png", Inches(0.8), Inches(1.95), Inches(4.3), Inches(0.8))
    tf = textbox(s, Inches(0.8), Inches(2.85), Inches(5.0), Inches(1.4))
    r = tf.paragraphs[0].add_run()
    r.text = "S 是缩放因子、Z 是零点、b 是位宽。反量化时 x ≈ S·(q − Z)。\n" \
             "权重 int8、激活 fp16 的方案称为 weight-only。"
    set_font(r, 9.5, color=GRAY)
    bullet_block(s, [
        "PTQ 流程：取 256 张校准图（8 个批）→ 统计各层激活范围 → 插入 174 个 Q/DQ 节点 → 交 TRT 编译融合",
        "为什么必须走 TRT：Q/DQ 只是声明，真正的加速来自编译器把反量化折进相邻算子、用 int8 kernel 替换 fp32",
        "为什么 torchao 是负收益：Conv2d 不在其动态量化白名单、嵌入表保持 fp32，计算在 int8 与 fp16 间反复插类型转换",
        "精度代价：权重只有 256 个量化级，靠校准范围压住溢出、靠 LayerNorm 吸收尺度偏差",
    ], Inches(0.8), Inches(3.5), Inches(11.9), Inches(2.9), size=11, gap=7)
    notes(s, "量化就是把浮点权重映射到 int8 网格。做法是 PTQ：256 张校准图、174 个 Q/DQ 节点、交 TRT 编译。"
             "关键：Q/DQ 只是声明，加速来自算子融合。")


def slide_exp6_quant_gain(prs):
    s = new_slide(prs, "实验六·量化的收益分析：为什么 int8 在 PyTorch 里是负收益",
                  "数据来源：eval/ 下 --compare-quant 的同进程 A/B（同配置，仅量化开关不同）")
    data_table(s,
               ["批大小", "FP16 µs/请求", "int8 µs/请求", "倍率", "FP16 QPS", "int8 QPS",
                "T2I@10（FP16 → int8）"],
               [["256", "52", "80", "0.66×", "19,127.6", "12,574.6", "0.8460 → 0.8450"],
                ["1,000", "62", "98", "0.63×", "16,247.4", "10,216.9", "0.8420 → 0.8420"],
                ["5,000", "66", "105", "0.63×", "15,121.8", "9,490.7", "0.6176 → 0.6192"]],
               Inches(0.9), Inches(1.95), Inches(11.6),
               col_w=[1.2, 1.8, 1.7, 1.1, 1.6, 1.6, 2.6], fs=10.5, header_fs=9,
               row_h=Inches(0.44), header_h=Inches(0.5))
    bullet_block(s, [
        "怎么测的：同一进程内同时驻留两份模型，除 int8 开关外配置完全一致；三个批大小下结论一致",
        "结果：int8 一致更慢（0.63~0.66×），而 T2I@10 只差 0~0.1 pt——慢不是因为精度，是类型转换开销",
        "原因：Conv2d 不在 torchao 的动态量化白名单、嵌入表保持 fp32，算子间反复插 int8↔fp16 转换",
        "对比：走 ModelOpt PTQ + TensorRT 编译后，最终配置的编码降到 0.7 ms、只占每批 15.6 ms 的 4.5%"
        "——此时量化对端到端的收益上限也只有 4.5%",
    ], Inches(0.9), Inches(3.95), Inches(11.6), Inches(2.6), size=10.5, gap=6)
    notes(s, "这一页用六次 A/B 实测说明：同样是 int8，在纯 PyTorch 里是负收益。"
             "三个批大小下 int8 都慢到 0.63 到 0.66 倍，而 T2I@10 几乎不变，"
             "说明慢不是精度换来的，是类型转换的开销。真正有效的是 ModelOpt PTQ 交给 TensorRT 编译，"
             "但即使那样，编码只占每批 15.6 毫秒里的 0.7，收益上限也只有 4.5%。")


def slide_exp6_breakdown(prs):
    s = slide_figure(prs, "实验六·最终版本的分段耗时",
                     "每批中位数与 P90；批大小约 37",
                     FIG / "fig_exp6_breakdown.png",
                     bullets=["中位数合计 15.6 ms：检索 10.9、拼接 2.0、H2D 1.8、编码 0.7、其余 0.2",
                              "检索（GPU 暴力 top-k）已占 70%——瓶颈再次迁移，ANN 的收益窗口此时才打开"],
                     mode="top", img_w=Inches(10.0), size=11,
                     note="分段耗时：合计 15.6 毫秒，检索 10.9 占 70%，编码只剩 0.7。")


def slide_exp6_e2e(prs):
    s = new_slide(prs, "实验六·端到端压测结果",
                  "泊松到达 1,000 QPS，持续 5 秒，攒批 64 / 20 ms")
    place_picture(s, FIG / "fig_exp6_e2e.png", Inches(0.55), Inches(1.95),
                  Inches(8.4), Inches(3.3))
    tf = textbox(s, Inches(9.35), Inches(2.1), Inches(3.4), Inches(3.2))
    for i, (v, lab, color) in enumerate([("979", "实际 QPS", ACCENT),
                                         ("95.95", "P99（ms）", GREEN),
                                         ("0.857", "I2T@10", ACCENT)]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(14)
        r = p.add_run()
        r.text = v
        set_font(r, 30, bold=True, color=color)
        r2 = p.add_run()
        r2.text = "  " + lab
        set_font(r2, 11, color=GRAY)
    bullet_block(s, [
        "P99 从 1,061.70 ms 降到 95.95 ms（约 1/11），P50 从 449.17 降到 37.09 ms",
        "召回 I2T@10 保持 0.857 不变（@1 仅 −0.1 pt），三项指标全部达标",
    ], Inches(0.9), Inches(5.4), Inches(11.6), Inches(1.2), size=11.5, gap=6)
    notes(s, "最终结果 979 QPS、P99 95.95 毫秒、召回 0.857，三项指标全部达成。")


def slide_exp6_workload(prs):
    s = new_slide(prs, "实验六·两种更真实的负载",
                  "混合查询（T2I+I2T 各半）与大图库（59 万 caption）")
    data_table(s,
               ["负载", "图库（caption）", "QPS", "P99 (ms)", "T2I@10", "I2T@10"],
               [["纯 I2T（基准）", "25,014", "979", "95.95", "—", "0.857"],
                ["混合 50/50", "25,014", "978", "112.30", "0.7730", "0.8511"],
                ["纯 I2T（大图库）", "591,753", "977", "122.65", "—", "0.5240"]],
               Inches(0.9), Inches(1.95), Inches(11.6),
               col_w=[2.4, 2.2, 1.3, 1.6, 1.5, 1.5], fs=10.5, header_fs=9.5,
               row_h=Inches(0.44), header_h=Inches(0.46))
    bullet_block(s, [
        "混合负载：实际到达 2,489 条文本 + 2,511 条图像（49.8%）；P99 +17% 来自攒批效率下降（批内混两条链路，固定批 64 补齐更多），吞吐不变",
        "大图库：图库扩 23.6 倍，检索只从 10.9 涨到 12.5 ms、QPS 仍 977——60 万量级 GPU 暴力检索依然够用",
        "但召回从 0.851 掉到 0.524：图库变大后“语义相近但非配对”的干扰项成比例增加，模型的区分度没跟上",
        "结论：索引只解决“找得到”，模型才决定“选得对”——性能瓶颈在检索，效果瓶颈在模型",
    ], Inches(0.9), Inches(3.90), Inches(11.6), Inches(2.6), size=10, gap=6)
    notes(s, "最后补两组更真实的负载。混合查询 QPS 还是 978，P99 涨 17%，因为批内混了两条链路。"
             "大图库把 caption 扩到 59 万，速度几乎没变，但召回从 0.851 掉到 0.524。"
             "所以索引解决找得到，模型决定选得对。")


def slide_exp6_chain_summary(prs):
    s = slide_figure(prs, "实验六·优化链总结",
                     "每请求耗时（µs），批 64：15,661 → 298，约 1/50",
                     FIG / "fig_exp6_chain.png",
                     bullets=["三步在解码：GPU 批量（−85%）、多线程（−44%）、多进程（−78%）",
                              "两步在编排：固定批形状去掉重分配、预热与多次平均去掉冷启动",
                              "一步在编码：TensorRT 编译 + int8 PTQ",
                              "最有效的两步都不是算法：多进程解码与主线程单核，分别贡献 87% 与 74%"],
                     mode="top", img_w=Inches(9.6), size=10.5,
                     note="优化链总结：从 15,661 微秒降到 298，三步在解码、两步在编排、一步在编码。")


# ----------------------------------------------------------------- 收尾
def slide_conclusion(prs):
    s = new_slide(prs, "结论与局限", "四个反直觉的发现，三条如实说明的局限")
    bullet_block(s, [
        "瓶颈会迁移：解码 → 编码 → 检索，每次优化只是把问题推到下一层",
        "最有效的两步不是算法：多进程解码、主线程单核，分别贡献 87% 与 74%",
        "负例不是越多越好：队列样本会过期；批内负例才是纯收益",
        "容量要与数据量匹配：MLP 与 512 维在 118k 图上都是负收益",
        "索引只解决找得到：59 万图库下检索仍只要 12.5 ms，但召回掉到 0.524",
    ], Inches(0.9), Inches(1.95), Inches(6.8), Inches(3.6), size=11.5, gap=7)
    box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(7.85), Inches(1.95),
                             Inches(4.85), Inches(2.75))
    box.fill.solid()
    box.fill.fore_color.rgb = RGBColor(0xF7, 0xF9, 0xFC)
    box.line.color.rgb = RGBColor(0xD5, 0xDF, 0xEC)
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.2)
    tf.margin_top = Inches(0.14)
    tf.vertical_anchor = MSO_ANCHOR.TOP
    r = tf.paragraphs[0].add_run()
    r.text = "局限（如实说明）"
    set_font(r, 12, bold=True, color=RED)
    for txt in ["检索占 70%，top-k 仍是通用实现",
                "部署用 baseline 权重，比调优后低 0.28 pt",
                "量化只覆盖图像塔；过拟合未根治（42.8 pt）"]:
        p2 = tf.add_paragraph()
        p2.space_before = Pt(5)
        rr = p2.add_run()
        rr.text = "· " + txt
        set_font(rr, 9.5, color=RGBColor(0x44, 0x44, 0x44))
    tf2 = textbox(s, Inches(0.9), Inches(5.9), Inches(11.6), Inches(0.8))
    r2 = tf2.paragraphs[0].add_run()
    r2.text = "下一步优先级：把 top-k 换成分块预筛 + 局部排序，或直接启用 HNSW"
    set_font(r2, 13, bold=True, color=ACCENT)
    notes(s, "五个发现，三条局限。下一步最该做的是把 top-k 换成分块预筛，或者直接启用 HNSW。")


def slide_end(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, H)
    bg.fill.solid()
    bg.fill.fore_color.rgb = RGBColor(0xF7, 0xF9, 0xFC)
    bg.line.fill.background()
    tf = textbox(s, Inches(0.9), Inches(2.8), Inches(11.5), Inches(0.9))
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "汇报完毕，请各位老师批评指正"
    set_font(r, 30, bold=True, color=DARK)
    tf2 = textbox(s, Inches(0.9), Inches(3.95), Inches(11.5), Inches(0.5))
    p2 = tf2.paragraphs[0]
    p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run()
    r2.text = "报告全文、复现脚本与全部图表见仓库 report/ 与 tool/ 目录"
    set_font(r2, 13, color=GRAY)
    notes(s, "我的汇报到这里，感谢各位老师。")


def main():
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H

    slide_cover(prs); slide_problem(prs); slide_roadmap(prs)

    slide_convnext(prs)
    slide_block(prs)
    slide_bert(prs)
    slide_attn_ln(prs)
    slide_core_formulas(prs)
    slide_cos_verify(prs)
    slide_dual_infonce(prs)
    slide_infonce_curves(prs)
    slide_hnsw_principle(prs)
    slide_hnsw_build(prs)
    slide_hnsw_backend(prs)
    slide_exp4(prs)

    slide_exp5_metrics(prs)
    slide_exp5_start(prs)

    stage_slide(
        prs, "实验五·5.1 阶段①：解冻 + 优化器 + 两阶段 + 增强",
        "batch 256、20 epoch；可训练参数 0.59M → 29.06M",
        FIG / "train_20261128_042707.png",
        ["改进内容：ConvNeXt 解冻末 1 个 stage、BERT 解冻末 2 层；AdamW + 线性 warmup + cosine 衰减；"
         "先冻结双塔只训投影层 2 轮，再解冻整体训练；图像随机裁剪缩放 + 水平翻转",
         "动机与依据：两个塔是分别预训练的，投影层初始随机，直接联合训练会让随机投影层的噪声梯度把编码器带偏；"
         "分两阶段先对齐再微调，是 CLIP 微调论文的推荐做法",
         "结果：T2I@10 79.5、I2T@10 87.8，比只训投影层的 64.3 / 75.3 各涨约 15 pt",
         "分析：提升主要来自解冻——编码器能在新任务上微调；但曲线 20 轮仍在升、显存只用了 2.81 GB、"
         "单 epoch 13 s，说明算力还远没吃满，下一步该加训练量"],
        "阶段①把解冻、AdamW、两阶段训练和图像增强一起上了，末轮 T2I@10 是 79.5，比只训投影层涨了 15 个点。"
        "注意图底部：显存只有 2.81 GB、单 epoch 13 秒，机器远没跑满。",
        citation="Radford et al., Learning Transferable Visual Models From Natural Language Supervision, ICML 2021；Wortsman et al., CLIP Itself is a Strong Fine-tuner, CVPR 2022")

    stage_slide(
        prs, "实验五·5.1 阶段②：加大训练量",
        "batch 256 → 384、epoch 20 → 30、学习率略升",
        FIG / "train_20261128_054409.png",
        ["改进内容：把批大小提到 384、训练轮数从 20 提到 30，学习率按 sqrt 比例略升",
         "动机与依据：阶段①的单 epoch 只要 12 秒、显存占用很低，说明算力有富余；按经验，在未过拟合前加大 batch 与步数通常还有收益",
         "结果：T2I@10 81.60、I2T@10 89.74，各约 +2.1 pt",
         "分析：第 20 轮之后仍有上扬，说明训练量确实没吃够；但后 10 轮的增量明显小于前 20 轮，边际收益在下降。"
         "此时怀疑过拟合，但这一阶段还没开训练集评估，拿不到 train/val 差距——所以下一步专门加评估",
         ],
        "阶段②加大训练量，T2I@10 涨到 81.6。后 10 轮增量明显变小，我们怀疑过拟合，"
        "但当时还没开训练集评估，所以下一步专门加上。")

    stage_slide(
        prs, "实验五·5.1 阶段③：加入训练集评估",
        "每 epoch 同时评估训练集（前 1014 张）；batch 512、caption 遍历 5 遍",
        FIG / "train_20261128_062840.png",
        ["改进内容：每个 epoch 除验证集外同时评估训练集，把两组曲线画在同一张图里；批大小提到 512、caption 遍历 5 遍",
         "动机与依据：阶段②看到验证集曲线过早收敛，只有把 train 与 val 并排，才能区分“收敛慢”和“过拟合”，"
         "否则只能靠猜",
         "结果：T2I@10 83.00、I2T@10 91.52；验证集 T2I@1 第 10 轮 0.4379、第 15 轮见顶 0.4442，此后回落到 0.4323",
         "分析：训练集同一指标升到 0.8606，末轮相差 42.8 个百分点——第 10 轮之后模型主要在记忆训练集。"
         "这条证据直接决定了下一步“砍轮次”"],
        "阶段③的关键动作是加入训练集评估。验证集第 15 轮见顶后回落，训练集还在涨，末轮差 42.8 个百分点。")

    s = slide_figure(prs, "实验五·5.1 阶段③：过拟合的诊断",
                 "把训练集与验证集的 T2I@1 画在一起，剪刀差一目了然",
                 FIG / "fig_slide_overfit.png",
                 bullets=["验证集第 15 轮见顶 0.444，此后不升反降；训练集升到 0.860",
                          "末轮相差 42.8 个百分点——第 10 轮之后主要在记忆训练集",
                          "直接结论：砍轮次、加大 batch，用更少的步数换更少的机会去记忆"],
                 mode="left", size=11,
                 note="这张图是后续决策的直接依据。")

    stage_slide(
        prs, "实验五·5.1 阶段④：砍掉一半轮次，换更大的 batch",
        "epoch 30 → 15；batch 512 → 768（批内负例从 511 增到 767）",
        FIG / "train_20261128_072709.png",
        ["改进内容：把 epoch 从 30 砍到 15，把省下的时间换成更大的 batch（512 → 768）",
         "动机与依据：阶段③已经证明 10 轮之后在过拟合，多训只是多记；而更大 batch 能给每个正样本更多批内负例，"
         "在 InfoNCE 里是纯收益——用“更多负例”替代“更多步数”",
         "结果：T2I@10 83.87、I2T@10 91.72，末轮反而高于阶段③训满 30 轮；验证集 T2I@1 0.4444 也略高于③第 15 轮的 0.4442",
         "分析：训练与验证的差距从 42.8 pt 收窄到 21.4 pt，过拟合明显减轻，时间还省一半——"
         "说明负例数比训练时长更重要"],
        "阶段④砍一半轮次、batch 提到 768。末轮反而更高，差距从 42.8 收窄到 21.4，时间还省一半。")

    stage_slide(
        prs, "实验五·5.1 阶段⑤：扩解冻 + 降 lr + 加宽输出",
        "ConvNeXt 2 个 stage、BERT 4 层；lr 4e-5 → 2.5e-5；embed 256 → 512",
        FIG / "train_20261128_081639.png",
        ["改进内容：batch 继续加有 OOM 风险，改走容量路线——解冻范围扩到 ConvNeXt 2 个 stage、BERT 4 层；"
         "编码器学习率从 4e-5 降到 2.5e-5；输出维度 256 → 512",
         "动机与依据：阶段④已经把 batch 推到 768（显存边界），再往上不行；而文本投影原本是 1536→256、压缩比 6:1，"
         "怀疑信息被压掉，所以加宽输出；同时扩解冻要降 lr，否则容易破坏预训练特征",
         "结果：T2I@10 0.8596、I2T@10 0.9389，首次越过 0.85 目标线",
         "分析：训练与验证的 T2I@1 仍差 24.7 pt、峰值显存 24.87 GB 接近上限——过拟合只是被“抬高水位”，"
         "且 512 维在 COCO 上会回退，后面在 5.2 验证"],
        "阶段⑤扩大解冻、降低学习率、输出维度加到 512，T2I@10 达到 0.8596 首次达标。"
        "但差距仍有 24.7 个点，过拟合只是被抬高水位。")

    slide_exp5_summary(prs)
    slide_switch(prs)

    stage_slide(
        prs, "实验五·5.2 baseline：换到 MS-COCO",
        "118,287 图训练；图中只保留上排 COCO 三个面板",
        FIG / "train_20261130_061637_coco01.png",
        ["改进内容：沿用 5.1 最终参数（batch 768、20 epoch、解冻 2/4 层、embed 512），在 COCO 118,287 图上重训",
         "动机与依据：需要一个 20 倍大的数据集检验 5.1 的结论能否迁移；同时保留 Flickr 评测作为迁移指标",
         "结果：COCO T2I@10 0.7605、I2T@10 0.8566；迁移到 Flickr 是 60.0 / 72.2",
         "分析：三条指标第 13 轮左右进入平台，20 轮已足够；单 epoch 322.8 s、峰值显存 24.87 GB——"
         "COCO 的训练成本是 Flickr 的 25 倍，因此后面每轮只做单次、不做扫参"],
        "换到 COCO，训练 118,287 图。baseline 是 0.7605 和 0.8566，曲线第 13 轮左右进平台。",
        crop=True)

    stage_slide(
        prs, "实验五·5.2 第②轮：LLRD + MoCo + 扩 BERT",
        "分层学习率衰减 + 动量队列 + 解冻 8 层，batch 降到 512",
        FIG / "train_20261201_023114_coco4.png",
        ["改进内容：引入分层学习率衰减（越靠输入层 lr 越小）；用动量编码器 + 样本队列把历史 batch 当额外负例；"
         "BERT 解冻从 4 层扩到 8 层；batch 降到 512 防 OOM",
         "动机与依据：LLRD 来自 CLIP 微调论文，用来在扩解冻时保护底层通用特征；MoCo 是想进一步扩大负例数量——"
         "5.1 已经证明“负例数呈正收益”，而批大小已被显存卡死，只能用队列扩",
         "结果：COCO T2I@10 0.7451（−1.54 pt）、I2T@10 0.8228（−3.38 pt）",
         "分析：曲线整条压在 baseline 之下、到第 20 轮仍未追平——是上限更低，不是收敛慢。"
         "三个改动同时上，至少有一个方向错了，需要拆变量"],
        "第②轮同时上 LLRD、MoCo、扩 BERT，结果全面下降。曲线整条压在 baseline 之下、20 轮没追平，"
        "需要拆变量。",
        crop=True,
        citation="Wortsman et al., CLIP Itself is a Strong Fine-tuner, CVPR 2022；"
                 "He et al., Momentum Contrast for Unsupervised Visual Representation Learning, CVPR 2020")

    stage_slide(
        prs, "实验五·5.2 第③轮：压 queue + 缩解冻 + 改 MLP",
        "queue 2048 → 1024、BERT 8 → 6 层、投影层换 MLP",
        FIG / "train_20261201_064349_coco5.png",
        ["改进内容：把 queue 从 2048 压到 1024；解冻层从 8 缩回 6 防 OOM；投影层从单层线性改成 MLP"
         "（Linear → GELU → LayerNorm → Linear）",
         "动机与依据：判断队列里的旧样本由差异很大的旧模型编码、方向对不上，所以压小队列；"
         "同时想给投影层更大容量以提升跨模态拟合能力",
         "结果：T2I@10 0.7436、I2T@10 0.8212（I2T 甚至更低）",
         "分析：曲线形态与第②轮几乎一致，仍整体低于 baseline——回调 queue 与解冻层不足以扭转方向，"
         "嫌疑落到同时引入的 MLP 上，下一步拆掉 MoCo 只留 MLP 验证"],
        "第③轮压小 queue、缩回解冻、改 MLP，结果仍下降，曲线形态和第②轮几乎一样，嫌疑落到 MLP。",
        crop=True)

    stage_slide(
        prs, "实验五·5.2 第④轮：删掉 MoCo，只测 MLP",
        "该轮只训练 8 轮；用同轮次对照才公平",
        FIG / "train_20261205_073700_coco7.png",
        ["改进内容：把 MoCo 彻底删除（queue size = 0），回调解冻层数，只保留“投影层改 MLP”这一个变量",
         "动机与依据：第③轮同时改了三个东西，无法归因；做消融要把变量收敛到一个，才能确定是谁的锅",
         "结果：末轮 T2I@10 0.7387、I2T@10 0.8348；同轮次对照——baseline 第 8 轮是 0.7429 / 0.8446，"
         "本轮 0.7387 / 0.8348，同样偏低",
         "分析：该轮只训 8 轮，所以不拿末轮和别人的 20 轮比，而是取 baseline 同轮次；既然 MoCo 已删，"
         "剩下的唯一变量就是 MLP——负收益来自它"],
        "第④轮删掉 MoCo 只留 MLP，只训 8 轮。取 baseline 第 8 轮做同轮次对照，同样偏低，所以负收益来自 MLP。",
        crop=True)

    stage_slide(
        prs, "实验五·5.2 第⑤轮：回到最简",
        "单层线性 + 输出维度 256",
        FIG / "train_20261205_092423_coco8.png",
        ["改进内容：投影层从 MLP 改回单层线性，输出维度从 512 改回 256，其余与 baseline 完全一致",
         "动机与依据：第④轮已确认 MLP 是负收益；再顺着“容量是否过配”的思路，把 5.1 里加宽的 512 维也收回去，"
         "做一个干净的单变量回退",
         "结果：T2I@10 0.7633、I2T@10 0.8594，各超 baseline 0.28 pt",
         "分析：曲线与 baseline 几乎重合，差异只体现在末轮几个点上——收益很小但确实是正的；"
         "说明在这个数据规模下，baseline 的结构已经接近较优解，容量类改动没有空间"],
        "第⑤轮把投影层改回单层线性、维度改回 256，各超 baseline 0.28 个点，曲线几乎重合。",
        crop=True)

    slide_coco_summary(prs)

    slide_exp6_goal(prs)
    slide_exp6_why_i2t(prs)
    slide_exp6_decode_share(prs)
    slide_exp6_decode(prs)
    slide_exp6_trt(prs)
    slide_exp6_quant_principle(prs)
    slide_exp6_quant_gain(prs)
    slide_exp6_single_core(prs)
    slide_exp6_breakdown(prs)
    slide_exp6_e2e(prs)
    slide_exp6_workload(prs)
    slide_exp6_chain_summary(prs)

    slide_conclusion(prs)
    slide_end(prs)

    total = len(prs.slides)
    for i, slide in enumerate(prs.slides, start=1):
        if 1 < i < total:
            add_footer(slide, i, total)

    for slide in prs.slides:
        for shape in slide.shapes:
            style = shape._element.find(qn("p:style"))
            if style is not None:
                shape._element.remove(style)

    prs.save(OUT)
    chars = sum(len(s.notes_slide.notes_text_frame.text) for s in prs.slides)
    imgs = sum(1 for s in prs.slides for sh in s.shapes if sh.shape_type == 13)
    tables = sum(1 for s in prs.slides for sh in s.shapes if sh.has_table)
    print(f"写入 {OUT}（{total} 页，{OUT.stat().st_size / 1024:.0f} KB）")
    print(f"插图 {imgs} 张、数据表 {tables} 个；备注 {chars} 字，约 {chars / 250:.1f} 分钟")


if __name__ == "__main__":
    main()
