"""压测报告生成：把 loadtest.py 的 CSV 变成 Markdown 表格 + SVG 曲线。

不依赖 matplotlib（这台机器没装，也不想为画图装包），曲线直接用 SVG 手写：
SVG 是纯文本，浏览器/Word/PPT 都能直接插入，失量放大不糊。

生成的东西：
    <run>/fig_rps.svg       并发/QPS → 吞吐量
    <run>/fig_latency.svg   并发/QPS → P50 / P95 / P99（带 500ms 红线）
    <run>/report.md         可直接粘进实验报告的一整节（表 + 图 + 结论）

用法：
    python src/bench_report.py --run output/bench/before-20261203-190000
    python src/bench_report.py --run A目录 --compare B目录 --compare-label 优化后
"""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

W, H = 960, 420
PAD_L, PAD_R, PAD_T, PAD_B = 70, 150, 40, 60
COLORS = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c"]


def read_summary(run_dir):
    """读一档压测的 summary.csv。

    Args:
        run_dir: 压测输出目录（含 summary.csv）。
    Returns:
        字典列表，每档一行，数值字段已转成 float/int。
    """
    path = Path(run_dir) / "summary.csv"
    rows = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "step": int(r["step"]),
                "mode": r["mode"],
                "key": float(r["key"]),
                "duration_s": float(r["duration_s"]),
                "requests": int(r["requests"]),
                "ok": int(r["ok"]),
                "errors": int(r["errors"]),
                "error_rate": float(r["error_rate"]),
                "rps": float(r["rps"]),
                "p50": float(r["p50"]),
                "p95": float(r["p95"]),
                "p99": float(r["p99"]),
                "p999": float(r["p999"]),
                "max": float(r["max"]),
                "mean": float(r["mean"]),
            })
    return rows


def read_meta(run_dir):
    """读 meta.json，拿运行环境与参数。

    Args:
        run_dir: 压测输出目录。
    Returns:
        字典；文件不存在时返回空字典。
    """
    path = Path(run_dir) / "meta.json"
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _nice_ceil(value):
    """把轴上限抬到一个好看整数（1/2/5 × 10^k）。

    Args:
        value: 原始最大值。
    Returns:
        不小于 value 的整齐上限。
    """
    if value <= 0:
        return 1.0
    exp = 0
    while value >= 10 ** exp * 10:
        exp += 1
    base = 10 ** exp
    for mult in (1, 2, 2.5, 5, 10, 20, 25, 50, 100):
        if value <= base * mult:
            return base * mult
    return base * 100


def svg_lines(series, x_labels, y_title, title, fname, y_max=None,
              hline=None, hline_label=None):
    """画一张折线图并写成 SVG 文件。

    Args:
        series: [{"name": str, "values": [float...]}]，长度与 x_labels 一致。
        x_labels: x 轴刻度文字。
        y_title: y 轴标题。
        title: 图标题。
        fname: 输出 SVG 路径。
        y_max: y 轴上限；None 表示自动。
        hline: 参考横线的 y 值（如 500ms 红线）；None 表示不画。
        hline_label: 参考横线的文字。
    """
    all_values = [v for s in series for v in s["values"]] + ([hline] if hline else [])
    y_top = y_max or _nice_ceil(max(all_values) if all_values else 1.0)
    plot_w = W - PAD_L - PAD_R
    plot_h = H - PAD_T - PAD_B

    def px(i, n):
        """第 i 个点的 x 像素。"""
        return PAD_L + (plot_w * i / max(1, n - 1))

    def py(v):
        """数值 v 的 y 像素。"""
        return PAD_T + plot_h - (v / y_top) * plot_h

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" font-family="Segoe UI, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{PAD_L}" y="24" font-size="16" font-weight="600" '
        f'fill="#111827">{title}</text>',
    ]

    # 横向网格 + y 轴刻度
    ticks = 5
    for t in range(ticks + 1):
        v = y_top * t / ticks
        y = py(v)
        out.append(f'<line x1="{PAD_L}" y1="{y:.1f}" x2="{W - PAD_R}" '
                   f'y2="{y:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        out.append(f'<text x="{PAD_L - 10}" y="{y + 4:.1f}" font-size="11" '
                   f'text-anchor="end" fill="#6b7280">{v:.0f}</text>')

    # x 轴刻度
    for i, label in enumerate(x_labels):
        x = px(i, len(x_labels))
        out.append(f'<line x1="{x:.1f}" y1="{PAD_T + plot_h}" x2="{x:.1f}" '
                   f'y2="{PAD_T + plot_h + 5}" stroke="#9ca3af"/>')
        out.append(f'<text x="{x:.1f}" y="{PAD_T + plot_h + 20}" font-size="11" '
                   f'text-anchor="middle" fill="#6b7280">{label}</text>')

    # 坐标轴
    out.append(f'<line x1="{PAD_L}" y1="{PAD_T}" x2="{PAD_L}" '
               f'y2="{PAD_T + plot_h}" stroke="#374151" stroke-width="1.5"/>')
    out.append(f'<line x1="{PAD_L}" y1="{PAD_T + plot_h}" x2="{W - PAD_R}" '
               f'y2="{PAD_T + plot_h}" stroke="#374151" stroke-width="1.5"/>')
    out.append(f'<text x="18" y="{PAD_T + plot_h / 2}" font-size="12" '
               f'fill="#374151" transform="rotate(-90 18 '
               f'{PAD_T + plot_h / 2})" text-anchor="middle">{y_title}</text>')

    # 参考横线（例如 P99 500ms 红线）
    if hline is not None:
        y = py(hline)
        out.append(f'<line x1="{PAD_L}" y1="{y:.1f}" x2="{W - PAD_R}" '
                   f'y2="{y:.1f}" stroke="#dc2626" stroke-width="1.5" '
                   f'stroke-dasharray="6 4"/>')
        out.append(f'<text x="{W - PAD_R - 6}" y="{y - 6:.1f}" font-size="11" '
                   f'text-anchor="end" fill="#dc2626">{hline_label}</text>')

    # 折线 + 图例
    for idx, s in enumerate(series):
        color = COLORS[idx % len(COLORS)]
        pts = " ".join(
            f"{px(i, len(s['values'])):.1f},{py(v):.1f}"
            for i, v in enumerate(s["values"])
        )
        out.append(f'<polyline points="{pts}" fill="none" stroke="{color}" '
                   f'stroke-width="2.2" stroke-linejoin="round"/>')
        for i, v in enumerate(s["values"]):
            out.append(f'<circle cx="{px(i, len(s["values"])):.1f}" '
                       f'cy="{py(v):.1f}" r="3.2" fill="{color}"/>')
        ly = PAD_T + 14 + idx * 20
        out.append(f'<rect x="{W - PAD_R + 12}" y="{ly - 9}" width="12" '
                   f'height="3" fill="{color}"/>')
        out.append(f'<text x="{W - PAD_R + 30}" y="{ly - 4}" font-size="12" '
                   f'fill="#374151">{s["name"]}</text>')

    out.append("</svg>")
    Path(fname).write_text("\n".join(out), encoding="utf-8")


def md_table(rows, caption):
    """把一档档数据渲染成 Markdown 表格。

    Args:
        rows: read_summary 返回的行。
        caption: 表格标题。
    Returns:
        Markdown 文本。
    """
    lines = [f"**{caption}**", "",
             "| 档位 | 请求数 | 成功率 | RPS | P50(ms) | P95(ms) | P99(ms) | "
             "P99.9(ms) | max(ms) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        key = f"并发 {int(r['key'])}" if r["mode"] == "closed" else f"QPS {int(r['key'])}"
        success = (r["ok"] / r["requests"] * 100) if r["requests"] else 0.0
        lines.append(
            f"| {key} | {r['requests']} | {success:.2f}% | {r['rps']:.1f} | "
            f"{r['p50']:.1f} | {r['p95']:.1f} | {r['p99']:.1f} | "
            f"{r['p999']:.1f} | {r['max']:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def find_knee(rows, sla=500.0):
    """找 P99 刚好超过 SLA 的那一档，作为"可用容量"。

    Args:
        rows: read_summary 返回的行。
        sla: P99 目标（毫秒）。
    Returns:
        (最大合格档位行, 第一个超标档位行)；都可能为 None。
    """
    good = [r for r in rows if r["p99"] <= sla and r["error_rate"] <= 0.01]
    bad = [r for r in rows if r["p99"] > sla or r["error_rate"] > 0.01]
    return (good[-1] if good else None), (bad[0] if bad else None)


def build_report(run_dir, compares=(), sla=500.0):
    """生成一整节报告（表格 + 图 + 结论）。

    Args:
        run_dir: 主压测目录。
        compares: [(标题, 目录)] 的对比组，可以没有。
        sla: P99 目标（毫秒）。
    Returns:
        Markdown 文本。
    """
    rows = read_summary(run_dir)
    meta = read_meta(run_dir)
    run_dir = Path(run_dir)

    if not rows:
        raise SystemExit(f"{run_dir} 里没有 summary.csv 数据")

    labels = [f"{int(r['key'])}" for r in rows]
    mode_cn = "并发" if rows[0]["mode"] == "closed" else "目标 QPS"

    svg_lines(
        [{"name": "RPS", "values": [r["rps"] for r in rows]}],
        labels, "请求/秒", f"吞吐量 vs {mode_cn}", run_dir / "fig_rps.svg",
    )
    svg_lines(
        [{"name": "P50", "values": [r["p50"] for r in rows]},
         {"name": "P95", "values": [r["p95"] for r in rows]},
         {"name": "P99", "values": [r["p99"] for r in rows]}],
        labels, "延迟 (ms)", f"延迟 vs {mode_cn}", run_dir / "fig_latency.svg",
        hline=sla, hline_label=f"SLA {sla:.0f}ms",
    )

    good, bad = find_knee(rows, sla)
    md = [f"## 压测结果（{meta.get('started_at', '未知时间')}）", ""]
    md.append(f"- 目标服务：`{meta.get('base_url')}`  接口：{meta.get('endpoint')}")
    md.append(f"- 每档时长 {meta.get('duration_s')}s（预热 {meta.get('warmup_s')}s），"
              f"客户端进程 {meta.get('clients')}，查询集 {meta.get('queries')} 条")
    md.append(f"- 代码版本：`{meta.get('git_commit')}`  "
              f"环境：{meta.get('platform')} / CPU {meta.get('cpu_count')} 核")
    md.append("")
    md.append(md_table(rows, f"主表（负载档位 → 吞吐与延迟，{mode_cn}）"))
    md.append(f"![吞吐曲线](fig_rps.svg)")
    md.append("")
    md.append(f"![延迟曲线](fig_latency.svg)")
    md.append("")

    md.append("### 结论")
    md.append("")
    if good is not None:
        md.append(f"- **可用容量：{mode_cn} {int(good['key'])} 级** "
                  f"该档 RPS {good['rps']:.1f}、P99 {good['p99']:.1f}ms，"
                  f"仍在 SLA {sla:.0f}ms 以内。")
    if bad is not None:
        md.append(f"- **拐点：{mode_cn} {int(bad['key'])} 级** "
                  f"P99 涨到 {bad['p99']:.1f}ms，超出 SLA "
                  f"{(bad['p99'] / sla - 1) * 100:.0f}%，吞吐不再随负载增长。")
    if good is None:
        md.append(f"- 最低一档就已经超过 SLA {sla:.0f}ms，需要先做服务端优化。")
    md.append("")

    for title, cmp_dir in compares:
        cmp_rows = read_summary(cmp_dir)
        if not cmp_rows:
            continue
        by_key = {r["key"]: r for r in cmp_rows}
        common = [r for r in rows if r["key"] in by_key]
        if not common:
            continue
        keys = [str(int(r["key"])) for r in common]
        ref_rps = [by_key[r["key"]]["rps"] for r in common]
        cur_rps = [r["rps"] for r in common]
        ref_p99 = [by_key[r["key"]]["p99"] for r in common]
        cur_p99 = [r["p99"] for r in common]

        md.append(f"### 对比：本次 vs {title}")
        md.append("")
        md.append(f"| 档位 | {title} RPS | {title} P99(ms) | 本次 RPS | "
                  f"本次 P99(ms) | 吞吐变化 | 延迟变化 |")
        md.append("|---|---|---|---|---|---|---|")
        for i, r in enumerate(common):
            gain = (cur_rps[i] / ref_rps[i] - 1) * 100 if ref_rps[i] else 0.0
            dlat = (cur_p99[i] / ref_p99[i] - 1) * 100 if ref_p99[i] else 0.0
            md.append(f"| {keys[i]} | {ref_rps[i]:.1f} | {ref_p99[i]:.1f} | "
                      f"{cur_rps[i]:.1f} | {cur_p99[i]:.1f} | {gain:+.0f}% | "
                      f"{dlat:+.0f}% |")
        md.append("")

        svg_lines(
            [{"name": title, "values": ref_rps},
             {"name": "本次", "values": cur_rps}],
            keys, "请求/秒", f"吞吐量对比（{title} vs 本次）",
            run_dir / "fig_compare_rps.svg",
        )
        svg_lines(
            [{"name": f"{title} P99", "values": ref_p99},
             {"name": "本次 P99", "values": cur_p99}],
            keys, "延迟 (ms)", f"P99 对比（{title} vs 本次）",
            run_dir / "fig_compare_p99.svg",
            hline=sla, hline_label=f"SLA {sla:.0f}ms",
        )
        md.append("![吞吐量对比](fig_compare_rps.svg)")
        md.append("")
        md.append("![P99 对比](fig_compare_p99.svg)")
        md.append("")

        peak = max(range(len(common)), key=lambda i: cur_rps[i] / max(ref_rps[i], 1e-9))
        gain = (cur_rps[peak] / ref_rps[peak] - 1) * 100 if ref_rps[peak] else 0.0
        dlat = (cur_p99[peak] / ref_p99[peak] - 1) * 100 if ref_p99[peak] else 0.0
        md.append(f"- 相对 {title}，吞吐提升最大在 {keys[peak]} 档："
                  f"**{gain:+.0f}%**（{ref_rps[peak]:.1f} → {cur_rps[peak]:.1f} RPS），"
                  f"同档 P99 {dlat:+.0f}%（{ref_p99[peak]:.1f} → {cur_p99[peak]:.1f}ms）")
        md.append("")

    report_path = run_dir / "report.md"
    report_path.write_text("\n".join(md), encoding="utf-8")
    print(f"[报告] 已生成 {report_path}")
    return report_path


def main(argv=None):
    """命令行入口。

    Args:
        argv: 参数列表，None 表示用 sys.argv。
    Returns:
        进程退出码。
    """
    p = argparse.ArgumentParser(
        description="把压测 CSV 渲染成 Markdown + SVG 报告"
    )
    p.add_argument("--run", required=True, help="压测输出目录（含 summary.csv）")
    p.add_argument("--compare", action="append", default=[],
                   help="对比目录，可重复给多个")
    p.add_argument("--compare-label", action="append", default=[],
                   help="对比组标题，与 --compare 一一对应")
    p.add_argument("--sla", type=float, default=500.0,
                   help="P99 SLA（毫秒）")
    args = p.parse_args(argv)

    labels = list(args.compare_label)
    while len(labels) < len(args.compare):
        labels.append(f"对比组 {len(labels) + 1}")
    compares = list(zip(labels, args.compare))
    build_report(args.run, compares, args.sla)
    return 0


if __name__ == "__main__":
    sys.exit(main())
