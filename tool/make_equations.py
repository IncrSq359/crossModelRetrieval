"""把报告中的 $$...$$ 公式块渲染成 PNG，供 Word 报告插入。

为什么用图片而不是 Word 原生公式域：本机缺少 antlr4（LaTeX 解析依赖），
无法走 LaTeX → MathML → OMML 的原生公式链路；改为按 LaTeX 语法渲染成图。
字体用 STIX（与 Times New Roman 同族），与正文的视觉风格一致。

用法（仓库根目录，需 matplotlib）：
    python tool/make_equations.py
产出：
    report/equations/eq_01.png ...
    report/build/equations.json   （含每张图的宽高英寸，供 docx 按比例插入）
"""

import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MD = ROOT / "report" / "实验报告_跨模态检索.md"
OUT_DIR = ROOT / "report" / "equations"
MANIFEST = ROOT / "report" / "build" / "equations.json"

DPI = 300
FONT_PT = 13.0

rcParams["mathtext.fontset"] = "stix"
rcParams["font.family"] = "STIXGeneral"


def _render_line(tex, path):
    """渲染单行公式，返回图片尺寸（英寸）。"""
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, f"${tex}$", fontsize=FONT_PT, ha="left", va="bottom",
             color="black")
    fig.savefig(path, dpi=DPI, transparent=True, bbox_inches="tight",
                pad_inches=0.02)
    plt.close(fig)
    w, h = Image.open(path).size
    return w / DPI, h / DPI


def render(tex, path):
    """逐行渲染再纵向拼接：多行公式里的分式、求和不会被裁切。"""
    lines = [ln.strip() for ln in tex.strip().splitlines() if ln.strip()]
    tmp_dir = path.parent / "_tmp"
    tmp_dir.mkdir(exist_ok=True)

    parts = []
    for idx, line in enumerate(lines):
        p = tmp_dir / f"{path.stem}_{idx}.png"
        _render_line(line, p)
        parts.append(Image.open(p).convert("RGBA"))

    gap = 10
    width = max(p.width for p in parts)
    height = sum(p.height for p in parts) + gap * (len(parts) - 1)
    canvas = Image.new("RGBA", (width, height), (255, 255, 255, 0))
    y = 0
    for p in parts:
        canvas.paste(p, ((width - p.width) // 2, y), p)
        y += p.height + gap
    canvas.save(path)

    for p in tmp_dir.glob(f"{path.stem}_*.png"):
        p.unlink()
    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    w, h = Image.open(path).size
    return w / DPI, h / DPI


def main():
    txt = MD.read_text(encoding="utf-8")
    blocks = re.findall(r"\$\$(.*?)\$\$", txt, re.S)
    if not blocks:
        sys.exit(f"{MD} 里没有 $$ 公式块")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)

    items = []
    for k, tex in enumerate(blocks, start=1):
        name = f"eq_{k:02d}.png"
        path = OUT_DIR / name
        try:
            w_in, h_in = render(tex, path)
        except Exception as exc:
            print(f"  [失败] eq_{k:02d}: {type(exc).__name__}: {exc}")
            print(f"         源: {tex.strip().splitlines()[0][:90]}")
            raise SystemExit(1)
        items.append({"index": k, "file": name, "width_in": round(w_in, 4),
                      "height_in": round(h_in, 4),
                      "first_line": tex.strip().splitlines()[0][:80]})
        print(f"  eq_{k:02d}.png  {w_in:.2f} x {h_in:.2f} in")

    MANIFEST.write_text(json.dumps(items, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    widest = max(items, key=lambda d: d["width_in"])
    print(f"共 {len(items)} 个公式；最宽 {widest['file']} = {widest['width_in']:.2f} in")
    print(f"写入 {MANIFEST}")


if __name__ == "__main__":
    main()
