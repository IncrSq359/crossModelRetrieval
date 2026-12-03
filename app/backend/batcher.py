"""动态批处理：把同时在飞的多个查询攒成一批，一次前向算完。

为什么需要它：单条文本编码要 46~65ms，而一次前向算 16 条只要 279ms
（单条 17ms）。也就是说「并发上来的那点排队」换来的是 3 倍吞吐，
这是实测到的、唯一能翻倍的杠杆。

工作方式（和线上推理服务一个套路）：
    请求 → asyncio.Queue → 收集循环（攒够 max_batch 或等满 max_wait）
         → 线程池里跑一次批量前向 → 把结果按原顺序发回各自的 Future

两个必须理解的参数：
    max_batch   越大越省算力，但单批耗时线性增长 → 尾延迟变差
    max_wait_ms 等得越久越容易攒满，但每个请求都白等这么久 → 延迟变差
压测矩阵要扫的是这两个值的组合，而不是只报一个"最优配置"。

同时在飞的批数由 max_inflight 限制（默认 CPU 核数 / torch 线程数）：
批和批之间也要抢核，开太多批只会让每个批都变慢，不会提高吞吐。
"""

import asyncio
import os
import time

from starlette.concurrency import run_in_threadpool

from app.backend import metrics as metrics_mod


def default_inflight(torch_threads):
    """按核数与每请求线程数估算同时可跑的批数。

    Args:
        torch_threads: 每个请求前向占用的线程数。
    Returns:
        至少为 1 的整数。
    """
    cores = os.cpu_count() or 4
    return max(1, cores // max(1, torch_threads))


class BatchEncoder:
    """一塔一个的批编码器（文本塔、图像塔各一个）。

    Attributes:
        name: 名称，出现在 /api/metrics 里。
        max_batch: 单批最大条数。
        max_wait_ms: 攒批最长等待毫秒数。
        max_inflight: 同时在跑的批数上限。
    """

    def __init__(self, name, encode_fn, max_batch=16, max_wait_ms=10,
                 max_inflight=4):
        """
        Args:
            name: 名称（"text" / "image"）。
            encode_fn: 同步函数，接收输入列表返回输出列表，顺序一致。
            max_batch: 单批最大条数。
            max_wait_ms: 攒批最长等待毫秒数。
            max_inflight: 同时在跑的批数上限。
        """
        self.name = name
        self.encode_fn = encode_fn
        self.max_batch = max(1, max_batch)
        self.max_wait_ms = max(0, max_wait_ms)
        self.max_inflight = max(1, max_inflight)

        self._queue = asyncio.Queue()
        self._sem = None
        self._loop_task = None
        self._tasks = set()
        self.batches_done = 0

    async def start(self):
        """启动收集循环（在 lifespan 里调用）。"""
        self._sem = asyncio.Semaphore(self.max_inflight)
        self._loop_task = asyncio.create_task(
            self._collect_loop(), name=f"batcher-{self.name}"
        )

    async def stop(self):
        """停止收集循环，并把还在排队的请求置为异常，避免客户端挂死。"""
        if self._loop_task is not None:
            self._loop_task.cancel()
            try:
                await self._loop_task
            except BaseException:  # noqa: BLE001  关闭时的取消异常一律吞掉
                pass
            self._loop_task = None
        while not self._queue.empty():
            _, _, fut, _ = self._queue.get_nowait()
            if not fut.done():
                fut.set_exception(RuntimeError(f"batcher-{self.name} 已关闭"))
        for task in list(self._tasks):
            task.cancel()

    async def encode(self, item):
        """把一个输入送进批处理，等它的结果。

        Args:
            item: 单条输入（文本字符串或 PIL 图片）。
        Returns:
            与这条输入对应的单个输出。
        """
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        await self._queue.put((time.perf_counter(), [item], fut, False))
        return await fut

    async def encode_many(self, items):
        """把一批输入送进同一个批（保证不会被拆开），等整批结果。

        Args:
            items: 输入列表。
        Returns:
            与 items 同序的输出列表。
        """
        items = list(items)
        if not items:
            return []
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        await self._queue.put((time.perf_counter(), items, fut, True))
        return await fut

    async def _collect_loop(self):
        """收集循环：一直攒批、派发。"""
        wait_s = self.max_wait_ms / 1000.0
        loop = asyncio.get_running_loop()
        while True:
            first = await self._queue.get()
            batch = [first]
            n_items = len(first[1])
            deadline = loop.time() + wait_s
            while n_items < self.max_batch:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    break
                try:
                    nxt = await asyncio.wait_for(self._queue.get(), remaining)
                except asyncio.TimeoutError:
                    break
                batch.append(nxt)
                n_items += len(nxt[1])
            await self._sem.acquire()
            task = asyncio.create_task(self._dispatch(batch))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    async def _dispatch(self, batch):
        """执行一批：线程池里跑批量前向，把结果按原顺序发回各自的 Future。

        Args:
            batch: [(入队时刻, 输入列表, Future, 是否多元素请求)] 的列表。
        """
        flat = []
        for _, items, _, _ in batch:
            flat.extend(items)
        try:
            t0 = time.perf_counter()
            outputs = await run_in_threadpool(self.encode_fn, flat)
            encode_ms = (time.perf_counter() - t0) * 1000.0
            metrics_mod.METRICS.encode.add(encode_ms)
            metrics_mod.METRICS.batch_size.add(len(flat))
            cursor = 0
            for t_enqueue, items, fut, many in batch:
                n = len(items)
                chunk = list(outputs[cursor:cursor + n])
                cursor += n
                if fut.done():
                    continue
                metrics_mod.METRICS.queue_wait.add((t0 - t_enqueue) * 1000.0)
                fut.set_result(chunk if many else chunk[0])
            self.batches_done += 1
        except Exception as exc:  # noqa: BLE001  整批失败要逐个告知
            for _, _, fut, _ in batch:
                if not fut.done():
                    fut.set_exception(exc)
        finally:
            self._sem.release()
