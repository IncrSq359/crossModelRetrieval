"""运行期指标：给压测提供"服务端视角"的数字。

客户端量到的 P99 是"排队 + 编码 + 检索"的混合结果，一旦超时你无法判断是
编码慢还是排队慢。所以服务端要把这几段分开记下来，压测时用 /api/metrics 拉走：

    queue_wait_ms  请求在批处理队列里等待的时间（排队成本）
    encode_ms      一次前向的时间（计算成本）
    batch_size     每批实际条数（批处理是否真的攒上了）
    retriever_ms   检索耗时（本机 0.3ms，用来证明瓶颈不在这）

滚动窗口只保留最近 N 条，避免长压测把内存吃掉。
"""

import threading
import time


class RollingStats:
    """定长滚动窗口的耗时统计，线程安全。

    Attributes:
        name: 指标名，出现在 /api/metrics 里。
        window: 窗口长度。
    """

    def __init__(self, name, window=5000):
        """
        Args:
            name: 指标名。
            window: 只保留最近 window 个样本。
        """
        self.name = name
        self.window = max(1, int(window))
        self._values = []
        self._start = 0
        self._lock = threading.Lock()
        self._total = 0

    def add(self, value):
        """记一个样本。

        Args:
            value: 耗时（毫秒）或批大小，浮点数。
        """
        with self._lock:
            self._total += 1
            if len(self._values) < self.window:
                self._values.append(float(value))
            else:
                self._values[self._start] = float(value)
                self._start = (self._start + 1) % self.window

    def snapshot(self):
        """导出当前窗口的分布。

        Returns:
            字典：count（窗口内样本数）、total（累计样本数）、
            mean/p50/p95/p99/max，窗口为空时这些值为 None。
        """
        with self._lock:
            values = list(self._values)
            total = self._total
        if not values:
            return {"count": 0, "total": total, "mean": None,
                    "p50": None, "p95": None, "p99": None, "max": None}
        values.sort()
        n = len(values)

        def pct(q):
            """取第 q 分位（最近秩法，和压测客户端口径一致）。"""
            return values[min(n - 1, int(q * n))]

        return {
            "count": n,
            "total": total,
            "mean": round(sum(values) / n, 2),
            "p50": round(pct(0.50), 2),
            "p95": round(pct(0.95), 2),
            "p99": round(pct(0.99), 2),
            "max": round(values[-1], 2),
        }


class RuntimeMetrics:
    """整个进程的运行期指标集合。

    Attributes:
        window: 每个耗时指标的滚动窗口长度。
        encode: 编码耗时（毫秒）。
        queue_wait: 在批处理队列里的等待时间（毫秒）。
        batch_size: 每批条数。
        retriever: 检索耗时（毫秒）。
    """

    def __init__(self, window=5000):
        """
        Args:
            window: 每个耗时指标的滚动窗口长度。
        """
        self.started_at = time.time()
        self._lock = threading.Lock()
        self.total_requests = 0
        self.total_errors = 0
        self.inflight = 0
        self.encode = RollingStats("encode_ms", window)
        self.queue_wait = RollingStats("queue_wait_ms", window)
        self.batch_size = RollingStats("batch_size", window)
        self.retriever = RollingStats("retriever_ms", window)

    def enter(self):
        """请求进入：在飞数 +1、总请求数 +1。"""
        with self._lock:
            self.inflight += 1
            self.total_requests += 1

    def exit(self, error=False):
        """请求结束：在飞数 -1，必要时记一次错误。

        Args:
            error: 本次请求是否失败。
        """
        with self._lock:
            self.inflight = max(0, self.inflight - 1)
            if error:
                self.total_errors += 1

    def snapshot(self):
        """导出全部指标，供 /api/metrics 返回。

        Returns:
            可 JSON 序列化的字典。
        """
        with self._lock:
            inflight = self.inflight
            total = self.total_requests
            errors = self.total_errors
        return {
            "uptime_s": round(time.time() - self.started_at, 1),
            "total_requests": total,
            "total_errors": errors,
            "inflight": inflight,
            "encode_ms": self.encode.snapshot(),
            "queue_wait_ms": self.queue_wait.snapshot(),
            "batch_size": self.batch_size.snapshot(),
            "retriever_ms": self.retriever.snapshot(),
        }


METRICS = RuntimeMetrics()


def configure_window(window):
    """按配置重建所有滚动窗口（启动时调用一次）。

    Args:
        window: 新的窗口长度。
    """
    global METRICS
    METRICS = RuntimeMetrics(window)
