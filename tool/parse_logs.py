"""解析训练 / 评估日志，汇总成结构化 JSON，供报告与图表使用。

用法（仓库根目录）：
    python tool/parse_logs.py

产出 report/build/logs.json：按日志文件名索引，含超参、逐 epoch 指标、
step 级 loss 曲线、评估表格行。所有数值直接来自日志，不做任何插值或臆造。
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "data" / "records"
DATA_STORE = ROOT / "data" / "data_store"
OUT = ROOT / "report" / "build" / "logs.json"

METRIC_KEYS = ("T2I@1", "I2T@1", "T2I@5", "I2T@5", "T2I@10", "I2T@10",
               "T2I-NDCG@10", "I2T-NDCG@10")


def parse_dual_tower_log(path):
    """解析双塔训练日志（[args] JSON + [epoch] + 指标行）。"""
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    info = {"file": path.name, "kind": "dual_tower"}

    m = re.search(r"^\[args\] (\{.*\})\s*$", text, re.M)
    if m:
        try:
            info["args"] = json.loads(m.group(1))
        except json.JSONDecodeError:
            info["args"] = None
    m = re.search(r"^\[args\] preset=(\S+)", text, re.M)
    if m:
        info["preset"] = m.group(1)
    m = re.search(r"^\[env\] gpu=(.+)$", text, re.M)
    if m:
        info["gpu"] = m.group(1).strip()
    m = re.search(r"^\[model\] (.+)$", text, re.M)
    if m:
        info["model"] = m.group(1).strip()

    epochs, steps = [], []
    for i, line in enumerate(lines):
        m = re.match(r"^\[epoch (\d+)/(\d+)\] stage(\d) loss ([\d.]+) ([\d.]+)s peak ([\d.]+)GB", line)
        if m:
            rec = {"epoch": int(m.group(1)), "total_epochs": int(m.group(2)),
                   "stage": int(m.group(3)), "loss": float(m.group(4)),
                   "seconds": float(m.group(5)), "evals": {}}
            # 指标块有两种：早期直接一行 T2I@1...；后期带 [val]/[train]/[coco]/[flickr] 标签
            for nxt in lines[i + 1:i + 9]:
                s = nxt.strip()
                if s.startswith("[epoch"):
                    break
                tm = re.match(r"^\[(\w+)\]\s+(.*)$", s)
                tag, body = (tm.group(1), tm.group(2)) if tm else ("metrics", s)
                if "T2I@1" not in body:
                    continue
                block = {}
                for k, v in re.findall(r"(\S+) (-?[\d.]+)", body):
                    if k in METRIC_KEYS or k == "score":
                        block[k] = float(v)
                if block:
                    rec["evals"][tag] = block
                    if tag == "metrics":
                        rec.update(block)
            epochs.append(rec)
            continue
        m = re.match(r"^\s+ep(\d+) step(\d+)/(\d+) loss ([\d.]+) lr_proj ([\d.eE+-]+) ([\d.]+) img/s", line)
        if m:
            steps.append({"epoch": int(m.group(1)), "step": int(m.group(2)),
                          "total_steps": int(m.group(3)), "loss": float(m.group(4)),
                          "lr": float(m.group(5)), "img_per_s": float(m.group(6))})

    info["epochs"] = epochs
    info["steps"] = steps
    m = re.search(r"^\[done\] best=([\d.]+)", text, re.M)
    if m:
        info["best"] = float(m.group(1))
    else:
        found = re.findall(r"新的 best \((-?[\d.]+)", text)
        if found:
            info["best"] = float(found[-1])
    m = re.search(r"^\[unfreeze\] (.+)$", text, re.M)
    if m:
        info["unfreeze"] = m.group(1).strip()
    return info


def parse_old_txt(path):
    """解析早期投影层训练记录（超参数 + 逐 epoch loss + Recall 汇总）。"""
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    info = {"file": path.name, "kind": "projection_txt", "hyper": {}, "epochs": [], "recall": {}}

    section = None
    for line in lines:
        s = line.strip()
        if s.startswith("====="):
            section = s.strip("= ").strip()
            continue
        if section == "超参数" and ":" in s:
            k, v = s.split(":", 1)
            info["hyper"][k.strip()] = v.strip()
        elif section == "每个 epoch":
            m = re.match(r"epoch (\d+)\s+loss ([\d.]+)\s+用时 ([\d.]+)s", s)
            if m:
                info["epochs"].append({"epoch": int(m.group(1)),
                                       "loss": float(m.group(2)),
                                       "seconds": float(m.group(3))})
        elif section == "Recall" and ":" in s:
            k, v = s.split(":", 1)
            try:
                info["recall"][k.strip()] = float(v.strip())
            except ValueError:
                pass
    return info


def _parse_namespace(line):
    """把 args:Namespace(a=1, b='x') 拆成 dict。"""
    body = line.split("Namespace(", 1)[1].rsplit(")", 1)[0]
    out = {}
    for m in re.finditer(r"(\w+)=([^,]+?)(?=,\s+\w+=|$)", body):
        raw = m.group(2).strip()
        if raw.startswith(("'", '"')) and raw.endswith(("'", '"')):
            out[m.group(1)] = raw[1:-1]
        else:
            try:
                out[m.group(1)] = float(raw) if "." in raw else int(raw)
            except ValueError:
                out[m.group(1)] = raw
    return out


def parse_eval_log(path):
    """解析评估日志：参数、[cfg]、以及两种结果表。"""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    info = {"file": path.name, "kind": "eval", "args": {}, "cfg": "",
            "image_table": [], "e2e_table": [], "breakdown": {}}

    for i, line in enumerate(lines):
        if line.startswith("args:Namespace("):
            info["args"] = _parse_namespace(line)
        elif line.startswith("[cfg]"):
            info["cfg"] = line.strip()
        elif line.strip().startswith("[分解] 中位数"):
            info["breakdown"]["median"] = line.strip().split("：", 1)[-1]
        elif line.strip().startswith("P90") and "：" in line:
            info["breakdown"]["p90"] = line.strip().split("：", 1)[-1]
        elif line.strip().startswith("平均每批"):
            info["breakdown"]["mean"] = line.strip()

    def numbers(s):
        return [float(x) for x in re.findall(r"-?\d+\.?\d*", s)]

    # 图像批处理表：表头含 "batch  queries"
    for i, line in enumerate(lines):
        if re.match(r"^\s*batch\s+queries", line):
            for row in lines[i + 2:]:
                if not row.strip() or set(row.strip()) <= set("- "):
                    break
                vals = numbers(row)
                if len(vals) >= 8:
                    info["image_table"].append({
                        "batch": int(vals[0]), "queries": int(vals[1]), "qps": vals[2],
                        "us_per_req": vals[3], "p50": vals[4], "p99": vals[5],
                        "decode_p50": vals[6], "gpu_p50": vals[7],
                        "recall": vals[8:]})
    # 端到端模拟表：表头含 "目标QPS"
    for i, line in enumerate(lines):
        if "目标QPS" in line:
            for row in lines[i + 2:]:
                if not row.strip() or set(row.strip()) <= set("- "):
                    break
                vals = numbers(row)
                if len(vals) >= 10:
                    info["e2e_table"].append({
                        "target_qps": vals[0], "achieved_qps": vals[1],
                        "requests": int(vals[2]), "avg_batch": vals[3],
                        "p50": vals[4], "p90": vals[5], "p99": vals[6],
                        "p999": vals[7], "max": vals[8], "recall": vals[9:]})
    return info


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    result = {"train": {}, "eval": {}, "projection": {}}

    for p in sorted(RECORDS.glob("train_*.log")):
        result["train"][p.stem] = parse_dual_tower_log(p)
    for p in sorted((RECORDS / "eval").glob("eval_*.log")):
        result["eval"][p.stem] = parse_eval_log(p)
    for p in sorted(DATA_STORE.glob("train_*_final.txt")):
        result["projection"][p.stem] = parse_old_txt(p)

    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"写入 {OUT}")
    print(f"  训练日志 {len(result['train'])} 份，评估日志 {len(result['eval'])} 份，"
          f"早期投影记录 {len(result['projection'])} 份")
    for name, d in result["train"].items():
        if d["epochs"]:
            last = d["epochs"][-1]
            print(f"  [train] {name}: {len(d['epochs'])} epoch, "
                  f"末轮 T2I@10={last.get('T2I@10')} I2T@10={last.get('I2T@10')} "
                  f"best={d.get('best')}")
    for name, d in result["eval"].items():
        tag = ("图像表" if d["image_table"] else "") + ("端到端表" if d["e2e_table"] else "")
        print(f"  [eval ] {name}: {tag or '无表格'}")


if __name__ == "__main__":
    main()
