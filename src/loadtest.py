"""QPS 压测平台：对部署好的检索服务打并发负载，输出可直接出报告的 CSV。

设计目标是"能给云服务器用"：负载目标、并发/QPS 档位、持续时间、客户端进程数
全部由命令行参数决定，不在代码里写死任何"本机最优值"。

两种负载模式
------------
closed  闭合模式：固定并发数，每个虚拟用户发完一个再发下一个。
        用来找「吞吐天花板」和「P99 拐点」——上不去就是服务端到顶了。
rate    定速模式：按目标 QPS 匀速发（开环），不等前面的响应。
        用来验证「1000 QPS 这个目标能不能守住 P99」——这才是上线口径。

多进程
------
单进程事件循环在千兆 QPS 级别会先被自己撑爆（JSON 编解码、TLS、Python 开销），
所以 --clients N 会切出 N 个子进程各发 1/N 的负载，父进程只做汇总与统计。

输出
----
<out>/<tag>-<时间>/
    raw.csv              逐请求一行（step, endpoint, status, latency_ms）
    summary.csv          每档一行（rps / p50 / p95 / p99 / p99.9 / 错误率 ...）
    server_metrics.csv   采样服务端 /api/metrics 的时间线（若服务端有该接口）
    meta.json            本次压测的全部参数、环境与 git 版本

用法示例
--------
    # 找天花板：并发 1,4,16,64,128 各打 20 秒
    python src/loadtest.py --base-url http://10.0.0.8:8000 \
        --mode closed --concurrency 1,4,16,64,128 --duration 20 --clients 4

    # 验证 1000 QPS 目标
    python src/loadtest.py --base-url http://10.0.0.8:8000 \
        --mode rate --qps 250,500,1000 --duration 60 --clients 4

    # 混合负载（80% 文本 + 20% 图片）
    python src/loadtest.py --mode closed --concurrency 32 --mix 80 --endpoint mixed
"""

import argparse
import asyncio
import csv
import json
import multiprocessing as mp
import os
import platform
import random
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import httpx
import psutil

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CAPTIONS = ROOT / "data" / "annotations" / "captions_flickr30k.csv"
DEFAULT_IMAGES = ROOT / "data" / "raw" / "flickr30k" / "flickr30k-images"

RAW_COLUMNS = ["step", "endpoint", "status", "latency_ms", "t_rel"]
SUMMARY_COLUMNS = [
    "step", "mode", "key", "duration_s", "requests", "ok", "errors",
    "error_rate", "rps", "p50", "p95", "p99", "p999", "max", "mean",
    "client_cpu_pct", "system_cpu_pct",
]


# ---------------------------------------------------------------- 查询集

def load_caption_queries(path=DEFAULT_CAPTIONS, limit=200, seed=42):
    """从 Flickr30k 标注里抽固定的一批真实 caption 当查询。

    用真实 caption 而不是手写句子：长度分布、生僻词都和线上一致，
    而且各档压测打的是同一组输入（seed 固定），数据才可比。

    Args:
        path: 标注 CSV 路径。
        limit: 抽取条数。
        seed: 抽样种子。
    Returns:
        去重后的 caption 字符串列表。
    """
    seen = set()
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            text = (row.get("caption") or "").strip()
            if text:
                seen.add(text)
    pool = sorted(seen)
    rng = random.Random(seed)
    if len(pool) > limit:
        pool = rng.sample(pool, limit)
    return pool


def load_query_file(path):
    """读自定义查询文件：每行一句，空行忽略。

    Args:
        path: 文本文件路径。
    Returns:
        查询字符串列表。
    """
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def load_image_payloads(path=DEFAULT_IMAGES, limit=20, seed=42):
    """抽固定的一批图片，读成字节缓存在内存里。

    提前读成 bytes 是关键：否则压测时磁盘 I/O 会被算进"服务端延迟"之外，
    各档之间因为文件缓存命中率不同还会互相污染数据。

    Args:
        path: 图片目录。
        limit: 抽取张数。
        seed: 抽样种子。
    Returns:
        [(文件名, 字节)] 列表。
    """
    files = sorted(p for p in Path(path).glob("*.jpg"))
    rng = random.Random(seed)
    if len(files) > limit:
        files = rng.sample(files, limit)
    return [(p.name, p.read_bytes()) for p in files]


# ---------------------------------------------------------------- 统计

def percentile(sorted_values, q):
    """最近秩法取分位数，和服务端 metrics.py 口径一致。

    Args:
        sorted_values: 已升序排序的数值列表。
        q: 0~1 的分位点。
    Returns:
        分位数值；列表为空时返回 0.0。
    """
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, int(q * len(sorted_values)))
    return sorted_values[idx]


def summarize(rows, duration_s):
    """把一档的逐请求记录汇总成一行指标。

    Args:
        rows: [(endpoint, status, latency_ms, t_rel)] 列表。
        duration_s: 该档实际时长（秒）。
    Returns:
        与 SUMMARY_COLUMNS 对齐的字典。
    """
    lat = sorted(r[2] for r in rows)
    ok = sum(1 for r in rows if 200 <= r[1] < 300)
    errors = len(rows) - ok
    return {
        "duration_s": round(duration_s, 2),
        "requests": len(rows),
        "ok": ok,
        "errors": errors,
        "error_rate": round(errors / len(rows), 4) if rows else 0.0,
        "rps": round(len(rows) / duration_s, 1) if duration_s > 0 else 0.0,
        "p50": round(percentile(lat, 0.50), 1),
        "p95": round(percentile(lat, 0.95), 1),
        "p99": round(percentile(lat, 0.99), 1),
        "p999": round(percentile(lat, 0.999), 1),
        "max": round(lat[-1], 1) if lat else 0.0,
        "mean": round(statistics.fmean(lat), 1) if lat else 0.0,
    }


# ---------------------------------------------------------------- 客户端子进程

def _pick_request_payload(ctx):
    """按混合比例挑一条请求负载。

    Args:
        ctx: 子进程运行上下文（含 queries / images / mix）。
    Returns:
        ("text", 文本) 或 ("image", 字节)。
    """
    if ctx["images"] and random.random() * 100.0 >= ctx["text_pct"]:
        name, blob = random.choice(ctx["images"])
        return "image", (name, blob)
    return "text", random.choice(ctx["queries"])


async def _send(client, ctx):
    """发一条请求，返回 (endpoint, status, latency_ms)。

    Args:
        client: httpx.AsyncClient。
        ctx: 子进程运行上下文。
    Returns:
        (endpoint, status, latency_ms)；异常时 status 为 0。
    """
    kind, payload = _pick_request_payload(ctx)
    t0 = time.perf_counter()
    try:
        if kind == "text":
            resp = await client.post(
                ctx["text_url"],
                json={"query": payload, "top_k": ctx["top_k"]},
            )
        else:
            name, blob = payload
            resp = await client.post(
                ctx["image_url"],
                files={"file": (name, blob, "image/jpeg")},
                params={"top_k": ctx["top_k"]},
            )
        if resp.status_code >= 400:
            return kind, resp.status_code, (time.perf_counter() - t0) * 1000.0
        resp.json()
        return kind, resp.status_code, (time.perf_counter() - t0) * 1000.0
    except Exception:  # noqa: BLE001  超时/连接断开都记为错误
        return kind, 0, (time.perf_counter() - t0) * 1000.0


async def _worker_closed(client, ctx, stop_at, t_start, out):
    """闭合模式虚拟用户：发一条、等返回、再发下一条。

    Args:
        client: httpx.AsyncClient。
        ctx: 子进程运行上下文。
        stop_at: 停止时刻（time.perf_counter 基准）。
        t_start: 本档开始时刻。
        out: 收集 (endpoint, status, latency_ms, t_rel) 的列表。
    """
    errors = 0
    total = 0
    while time.perf_counter() < stop_at:
        kind, status, latency = await _send(client, ctx)
        out.append((kind, status, latency, time.perf_counter() - t_start))
        total += 1
        errors += 0 if 200 <= status < 300 else 1
        if total >= 200 and errors / total > 0.5:
            return  # 错误率过半，这档没意义，提前收工


async def _worker_rate(client, ctx, stop_at, t_start, out, rate, max_inflight):
    """定速模式发送器：按固定节奏开火，不等响应回来（开环）。

    Args:
        client: httpx.AsyncClient。
        ctx: 子进程运行上下文。
        stop_at: 停止时刻。
        t_start: 本档开始时刻。
        out: 收集记录的列表。
        rate: 本子进程每秒应发的请求数。
        max_inflight: 同时在飞的上限，超过就先等，避免雪崩时把内存打爆。
    """
    interval = 1.0 / rate if rate > 0 else 0.0
    tasks = set()
    next_slot = time.perf_counter()
    while time.perf_counter() < stop_at:
        now = time.perf_counter()
        if next_slot > now:
            await asyncio.sleep(next_slot - now)
        if len(tasks) >= max_inflight:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            continue
        next_slot += interval
        if next_slot < now:  # 落后了不补发，避免雪崩式补量
            next_slot = now
        task = asyncio.create_task(_record(client, ctx, t_start, out))
        tasks.add(task)
        task.add_done_callback(tasks.discard)
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)


async def _record(client, ctx, t_start, out):
    """发一条并把结果记进 out。

    Args:
        client: httpx.AsyncClient。
        ctx: 子进程运行上下文。
        t_start: 本档开始时刻。
        out: 收集记录的列表。
    """
    kind, status, latency = await _send(client, ctx)
    out.append((kind, status, latency, time.perf_counter() - t_start))


async def _child_async(ctx, shard_index, shard_count, raw_path):
    """子进程主协程：预热 → 等到统一开火时刻 → 发射。

    Args:
        ctx: 子进程运行上下文。
        shard_index: 本子进程编号。
        shard_count: 子进程总数。
        raw_path: 本子进程的逐请求 CSV 输出路径。
    """
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    timeout = httpx.Timeout(ctx["timeout"])
    # 每个子进程用不同种子：既能打散请求分布，又能整档复现
    random.seed(ctx.get("seed", 42) + shard_index)
    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
        # 预热：先打一小撮，避免把"首次连接/首次推理"算进测量
        if ctx["warmup"] > 0:
            warm_stop = time.perf_counter() + ctx["warmup"]
            while time.perf_counter() < warm_stop:
                await _send(client, ctx)
                await asyncio.sleep(0.05)

        # 对齐开火时刻：父进程给的是绝对墙钟时间，这里换算成 perf_counter
        wait = ctx["start_wall"] - time.time()
        if wait > 0:
            await asyncio.sleep(wait)
        t_start = time.perf_counter()
        stop_at = t_start + ctx["duration"]

        out = []
        if ctx["mode"] == "closed":
            per = max(1, ctx["concurrency"] // shard_count)
            await asyncio.gather(*[
                _worker_closed(client, ctx, stop_at, t_start, out)
                for _ in range(per)
            ])
        else:
            rate = max(0.0001, ctx["qps"] / shard_count)
            await _worker_rate(
                client, ctx, stop_at, t_start, out, rate, ctx["max_inflight"]
            )

    with open(raw_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["endpoint", "status", "latency_ms", "t_rel"])
        for kind, status, latency, t_rel in out:
            writer.writerow([kind, status, round(latency, 2), round(t_rel, 4)])


def _child_entry(ctx, shard_index, shard_count, raw_path):
    """子进程入口（spawn 需要模块级函数）。

    Args:
        ctx: 子进程运行上下文。
        shard_index: 本子进程编号。
        shard_count: 子进程总数。
        raw_path: 输出 CSV 路径。
    """
    asyncio.run(_child_async(ctx, shard_index, shard_count, raw_path))


# ---------------------------------------------------------------- 服务端指标采样

def poll_cpu(stop_event, out_samples, interval=0.5):
    """后台线程：采客户端与整机 CPU，用来判断"是服务端到顶还是客户端打不动了"。

    Args:
        stop_event: threading.Event，被 set 时退出。
        out_samples: 收集 (整机 CPU%, 客户端 CPU%）的列表。
        interval: 采样间隔（秒）。
    """
    proc = psutil.Process()
    cores = max(1, psutil.cpu_count() or 1)
    proc.cpu_percent(None)  # 第一次调用只做基准
    while not stop_event.is_set():
        system_cpu = psutil.cpu_percent(interval=None)
        client_cpu = proc.cpu_percent(interval=None) / cores
        out_samples.append((system_cpu, client_cpu))
        time.sleep(interval)


def poll_server_metrics(url, stop_event, out_rows, interval=1.0):
    """后台线程：每 interval 秒拉一次 /api/metrics，记录时间线。

    Args:
        url: /api/metrics 地址。
        stop_event: threading.Event，被 set 时退出。
        out_rows: 收集 (ts, inflight, total, queue_p99, encode_p99, batch_mean)。
        interval: 采样间隔（秒）。
    """
    t0 = time.perf_counter()
    while not stop_event.is_set():
        try:
            resp = httpx.get(url, timeout=3.0)
            data = resp.json()
            out_rows.append((
                round(time.perf_counter() - t0, 2),
                data.get("inflight"),
                data.get("total_requests"),
                (data.get("queue_wait_ms") or {}).get("p99"),
                (data.get("encode_ms") or {}).get("p99"),
                (data.get("batch_size") or {}).get("mean"),
            ))
        except Exception:  # noqa: BLE001  服务端没这个接口就算了
            pass
        time.sleep(interval)


# ---------------------------------------------------------------- 父进程

def build_context(args, start_wall, step_meta):
    """组装一份可被 spawn 子进程序列化的运行上下文。

    Args:
        args: 命令行参数。
        start_wall: 统一开火时刻（墙钟）。
        step_meta: 本档的模式与档位（mode / key）。
    Returns:
        字典，所有值都可 pickle。
    """
    text_pct = 100.0 if args.endpoint == "text" else (
        0.0 if args.endpoint == "image" else float(args.mix)
    )
    ctx = {
        "text_url": args.base_url.rstrip("/") + "/api/search/text",
        "image_url": args.base_url.rstrip("/") + "/api/search/image",
        "queries": args.queries,
        "images": args.images if args.endpoint != "text" else [],
        "text_pct": text_pct,
        "top_k": args.top_k,
        "timeout": args.timeout,
        "warmup": args.warmup,
        "duration": args.duration,
        "start_wall": start_wall,
        "max_inflight": args.max_inflight,
        "seed": args.query_seed,
        "mode": step_meta["mode"],
        "concurrency": step_meta.get("concurrency", 1),
        "qps": step_meta.get("qps", 1.0),
    }
    if text_pct == 0.0:
        ctx["queries"] = ["unused"]
    return ctx


def run_step(args, step_id, step_meta, out_dir):
    """跑一档压测：起 N 个客户端子进程，合并所有逐请求记录。

    Args:
        args: 命令行参数。
        step_id: 档位编号（从 1 开始）。
        step_meta: {"mode": "closed"/"rate", "concurrency": int} 或 {"qps": float}。
        out_dir: 本次压测的输出目录。
    Returns:
        (summary_row, server_metric_rows)。
    """
    step_dir = out_dir / f"step{step_id:02d}"
    step_dir.mkdir(parents=True, exist_ok=True)
    start_wall = time.time() + 1.5
    ctx = build_context(args, start_wall, step_meta)

    procs = []
    raw_paths = []
    spawn = mp.get_context("spawn")
    clients = max(1, min(args.clients, max(1, step_meta.get("concurrency",
                                                          args.clients))))
    for i in range(clients):
        raw_path = step_dir / f"client{i}.csv"
        raw_paths.append(raw_path)
        proc = spawn.Process(
            target=_child_entry, args=(ctx, i, clients, str(raw_path))
        )
        proc.start()
        procs.append(proc)

    server_rows = []
    cpu_samples = []
    stop_event = threading.Event()
    stop_cpu = threading.Event()
    poller = None
    if args.metrics_url:
        poller = threading.Thread(
            target=poll_server_metrics,
            args=(args.metrics_url, stop_event, server_rows),
            daemon=True,
        )
        poller.start()
    cpu_poller = threading.Thread(
        target=poll_cpu, args=(stop_cpu, cpu_samples), daemon=True
    )
    cpu_poller.start()

    try:
        for proc in procs:
            proc.join()
    except KeyboardInterrupt:
        for proc in procs:
            proc.terminate()
        raise
    finally:
        if poller is not None:
            stop_event.set()
            poller.join(timeout=2.0)
        stop_cpu.set()
        cpu_poller.join(timeout=2.0)

    rows = []
    for raw_path in raw_paths:
        if not raw_path.exists():
            continue
        with open(raw_path, "r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                rows.append((r["endpoint"], int(r["status"]),
                             float(r["latency_ms"]), float(r["t_rel"])))

    row = summarize([(a, b, c) for a, b, c, _ in rows], args.duration)
    row["step"] = step_id
    row["mode"] = step_meta["mode"]
    row["key"] = step_meta.get("concurrency") or step_meta.get("qps")
    if cpu_samples:
        row["client_cpu_pct"] = round(max(s[1] for s in cpu_samples), 1)
        row["system_cpu_pct"] = round(max(s[0] for s in cpu_samples), 1)

    with open(step_dir / "raw.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(RAW_COLUMNS)
        for kind, status, latency, t_rel in rows:
            writer.writerow([step_id, kind, status, round(latency, 2),
                             round(t_rel, 4)])

    if server_rows:
        with open(step_dir / "server_metrics.csv", "w", encoding="utf-8",
                  newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["t_rel", "inflight", "total_requests",
                             "queue_p99", "encode_p99", "batch_mean"])
            for r in server_rows:
                writer.writerow(r)

    return row, server_rows


def git_commit():
    """取当前 git commit（短哈希），拿不到就返回空串。

    Returns:
        7 位短哈希或空字符串。
    """
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT, capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def parse_args(argv=None):
    """解析命令行参数。

    Args:
        argv: 参数列表，None 表示用 sys.argv。
    Returns:
        argparse.Namespace。
    """
    p = argparse.ArgumentParser(
        description="跨模态检索服务 QPS 压测平台",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--base-url", default="http://127.0.0.1:8000",
                   help="被测服务地址")
    p.add_argument("--mode", choices=["closed", "rate"], default="closed",
                   help="closed=固定并发找天花板；rate=定速验证目标 QPS")
    p.add_argument("--concurrency", default="1,4,8,16,32",
                   help="closed 模式的并发阶梯，逗号分隔")
    p.add_argument("--qps", default="100,250,500,1000",
                   help="rate 模式的目标 QPS 阶梯，逗号分隔")
    p.add_argument("--endpoint", choices=["text", "image", "mixed"],
                   default="text", help="打哪个接口")
    p.add_argument("--mix", type=float, default=80.0,
                   help="mixed 模式下文本请求占比（%%）")
    p.add_argument("--duration", type=float, default=15.0,
                   help="每档测量时长（秒）")
    p.add_argument("--warmup", type=float, default=3.0,
                   help="每档预热时长（秒）")
    p.add_argument("--top-k", type=int, default=20, help="检索返回条数")
    p.add_argument("--timeout", type=float, default=10.0,
                   help="单请求超时（秒）")
    p.add_argument("--clients", type=int, default=1,
                   help="客户端子进程数（本机打不动时加）")
    p.add_argument("--max-inflight", type=int, default=2000,
                   help="rate 模式下单个子进程的在飞请求上限")
    p.add_argument("--max-error-rate", type=float, default=0.05,
                   help="某档错误率超过该值就停止后续档位")
    p.add_argument("--queries", default=None,
                   help="自定义查询文件（每行一句）；默认从标注里抽样")
    p.add_argument("--query-limit", type=int, default=200,
                   help="从标注里抽多少条查询")
    p.add_argument("--query-seed", type=int, default=42, help="抽样种子")
    p.add_argument("--images", default=None,
                   help="自定义图片目录；默认抽样 flickr30k")
    p.add_argument("--image-limit", type=int, default=20,
                   help="抽多少张图片")
    p.add_argument("--metrics-url", default=None,
                   help="服务端 /api/metrics 地址，默认按 base-url 推导")
    p.add_argument("--out", default=str(ROOT / "output" / "bench"),
                   help="输出根目录")
    p.add_argument("--tag", default="run", help="本次压测的标签（进目录名）")
    return p.parse_args(argv)


def main(argv=None):
    """压测主流程：逐档加压、汇总、落盘。

    Args:
        argv: 参数列表，None 表示用 sys.argv。
    """
    args = parse_args(argv)

    if args.queries is None:
        args.queries = load_caption_queries(
            DEFAULT_CAPTIONS, args.query_limit, args.query_seed
        )
    else:
        args.queries = load_query_file(args.queries)
    if args.images is None and args.endpoint != "text":
        args.images = load_image_payloads(DEFAULT_IMAGES, args.image_limit)
    else:
        args.images = args.images or []

    if args.metrics_url is None:
        args.metrics_url = args.base_url.rstrip("/") + "/api/metrics"

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out) / f"{args.tag}-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    steps = []
    if args.mode == "closed":
        for token in args.concurrency.split(","):
            token = token.strip()
            if token:
                steps.append({"mode": "closed", "concurrency": int(token)})
    else:
        for token in args.qps.split(","):
            token = token.strip()
            if token:
                steps.append({"mode": "rate", "qps": float(token)})

    meta = {
        "argv": sys.argv if argv is None else argv,
        "base_url": args.base_url,
        "mode": args.mode,
        "endpoint": args.endpoint,
        "mix": args.mix,
        "duration_s": args.duration,
        "warmup_s": args.warmup,
        "top_k": args.top_k,
        "clients": args.clients,
        "steps": steps,
        "queries": len(args.queries),
        "images": len(args.images),
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "out_dir": str(out_dir),
    }

    print(f"[压测] 目标 {args.base_url}  模式 {args.mode}  接口 {args.endpoint}  "
          f"档位 {len(steps)}  每档 {args.duration}s（预热 {args.warmup}s）")
    print(f"[压测] 查询集 {len(args.queries)} 条真实 caption，"
          f"图片 {len(args.images)} 张，客户端进程 {args.clients}")
    print(f"[压测] 输出 {out_dir}")

    summary_rows = []
    try:
        for i, step_meta in enumerate(steps, start=1):
            row, server_rows = run_step(args, i, step_meta, out_dir)
            summary_rows.append(row)
            key = f"{step_meta['mode']}={row['key']}"
            queue = ""
            if server_rows:
                qs = [r[3] for r in server_rows if r[3] is not None]
                if qs:
                    queue = f"  服务端排队p99={max(qs):.0f}ms"
            print(f"[{i}/{len(steps)}] {key:<16} "
                  f"RPS={row['rps']:7.1f}  "
                  f"p50={row['p50']:7.1f}  p95={row['p95']:7.1f}  "
                  f"p99={row['p99']:7.1f}  错误 {row['error_rate']*100:.2f}%"
                  f"  客户端CPU={row.get('client_cpu_pct', 0):.0f}%"
                  f"{queue}")
            if row.get("client_cpu_pct", 0) > 85:
                print("[压测] 客户端 CPU 已饱和，这一档的 RPS 可能是压测机自己不够用，"
                      "加 --clients 再试")
            if row["error_rate"] > args.max_error_rate:
                print(f"[压测] 错误率 {row['error_rate']*100:.2f}% 超过阈值，"
                      f"停止后续档位")
                break
    except KeyboardInterrupt:
        print("\n[压测] 手动中断，已跑的档位仍然会落盘")

    with open(out_dir / "summary.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow({k: row.get(k) for k in SUMMARY_COLUMNS})

    meta["finished_at"] = datetime.now().isoformat(timespec="seconds")
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[压测] 完成，共 {len(summary_rows)} 档。"
          f"summary.csv / meta.json 在 {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
