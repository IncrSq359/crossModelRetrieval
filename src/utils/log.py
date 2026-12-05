import os
import datetime
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# data_store 与「挑战实验」同级，即项目根目录的上一级
DATA_STORE = os.path.join(os.path.dirname(PROJECT_ROOT), "data_store")
RECALL_KEYS = ("T2I@1", "T2I@5", "T2I@10", "I2T@1", "I2T@5", "I2T@10")

def write_log(name, basePath, content, mode="a"):
    os.makedirs(basePath, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(DATA_STORE, f"train_{stamp}_{name}.txt")
    with open(path, mode, encoding="utf-8") as f:
        f.write(content)
    return path


def write_train_log(
    name, hparams, n_params, loss_history, epoch_times, total_time, recalls
):
    """把一次训练的结果写入 data_store 下的独立 txt 文件。

    Args:
        name: 本次实验的名字，会放进文件名。
        hparams: 超参数字典。
        n_params: 可训练参数总数。
        loss_history: 每个 epoch 的平均 loss 列表。
        epoch_times: 每个 epoch 的耗时（秒）列表。
        total_time: 总用时（秒）。
        recalls: Recall 字典，键如 "val_T2I@10"、"train_T2I@10"。
    Returns:
        写入的文件路径。
    """
    content = "===== 超参数 =====\n"
    for key, value in hparams.items():
        content += f"{key}: {value}\n"
    content += f"可训练参数: {n_params}\n总用时: {total_time:.1f}s\n\n"
    content += f"总用时: {total_time:.1f}s\n\n"
    content += "===== 每个 epoch =====\n"
    for i, (loss, t) in enumerate(zip(loss_history, epoch_times), start=1):
        content += f"epoch {i}  loss {loss:.4f}  用时 {t:.1f}s\n"
    content += "\n===== Recall =====\n"
    for key, value in recalls.items():
        content += f"{key}: {value:.4f}\n"
    return write_log(name, DATA_STORE, content)

class _Tee:
    """把 stdout/stderr 同时写到控制台和日志文件。"""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
        return len(data)

    def flush(self):
        for s in self.streams:
            s.flush()

    def isatty(self):
        return False
    
def print_report(rows, note=""):
    """打印基准结果表。"""
    if note:
        print(f"[note] {note}")
    if rows and rows[0].get("mode") == "e2e":
        rec = [k for k in RECALL_KEYS if k in rows[0]]
        head = (f"{'目标QPS':>9}{'实际QPS':>9}{'请求数':>8}{'平均批':>8}"
                f"{'P50':>9}{'P90':>9}{'P99':>9}{'P99.9':>9}{'max':>9}"
                + "".join(f"{k:>9}" for k in rec) + "   (ms)")
        print(head)
        print("-" * (len(head) + 4))
        for r in rows:
            print(f"{r['target_qps']:>9.0f}{r['achieved_qps']:>9.0f}{r['requests']:>8}"
                  f"{r['avg_batch']:>8.1f}{r['p50_ms']:>9.2f}{r['p90_ms']:>9.2f}"
                  f"{r['p99_ms']:>9.2f}{r['p999_ms']:>9.2f}{r['max_ms']:>9.2f}"
                  + "".join(f"{r[k]:>9.4f}" for k in rec))
        if "text_share" in rows[0]:
            s = rows[0]
            print("[混合] 文本 %d 条 / 图像 %d 条（实际占比 %.1f%%）"
                  % (s["n_text"], s["n_img"], s["text_share"] * 100.0))
        if "seg_wait" in rows[0]:
            s = rows[0]
            segs = [("wait", "取数"), ("cat", "拼接"), ("h2d", "H2D"),
                    ("pad", "补齐"), ("encode", "编码"), ("search", "检索")]
            med, p90, tot = [], [], 0.0
            for key, lab in segs:
                mv = s.get("seg_" + key)
                if mv is None:
                    continue
                med.append("%s %.1f" % (lab, mv))
                tot += mv
                pv = s.get("seg_" + key + "_p90")
                if pv is not None:
                    p90.append("%s %.1f" % (lab, pv))
            print("[分解] 中位数：" + " | ".join(med) + "   (合计 %.1f ms)" % tot)
            print("        P90   ：" + " | ".join(p90))
            mean_ms = s.get("batch_mean_ms")
            if mean_ms:
                print("        平均每批 %.1f ms = 中位合计的 %.1f 倍"
                      "（>2 说明尾部主导）" % (mean_ms, mean_ms / max(tot, 1e-6)))
        return
    rec = [k for k in RECALL_KEYS if k in rows[0]]
    split = ["解码P50", "GPU_P50"] if "decode_p50_ms" in rows[0] else []
    head = (f"{'batch':>6}{'queries':>9}{'QPS':>10}{'us/req':>9}"
            f"{'批P50(ms)':>12}{'批P99(ms)':>12}"
            + "".join(f"{c:>10}" for c in split)
            + "".join(f"{k:>9}" for k in rec))
    print(head)
    print("-" * len(head))
    for r in rows:
        line = (f"{r['batch_size']:>6}{r['n_queries']:>9}{r['qps']:>10.1f}"
                f"{r['us_per_req']:>9.0f}{r['batch_p50_ms']:>12.2f}"
                f"{r['batch_p99_ms']:>12.2f}")
        if split:
            line += (f"{r['decode_p50_ms']:>10.2f}{r['gpu_p50_ms']:>10.2f}")
        line += "".join(f"{r[k]:>9.4f}" for k in rec)
        print(line)


def print_quant_delta(base_rows, quant_rows):
    """打印量化前后的每请求耗时与吞吐对比。"""
    print("\n[对比] 每请求耗时 us/req，越大越慢")
    for a, b in zip(base_rows, quant_rows):
        speed = a["us_per_req"] / b["us_per_req"] if b["us_per_req"] else 0.0
        print(f"  batch={a['batch_size']:>3}  {a['us_per_req']:>7.0f} → "
              f"{b['us_per_req']:>7.0f} us  {speed:.2f}x   "
              f"QPS {a['qps']:>7.1f} → {b['qps']:>7.1f}")
    print("  (同一进程内两份模型同时驻留，计时可能偏慢；"
          "精确对比请用 --quantize 与默认参数各单独跑一次)")