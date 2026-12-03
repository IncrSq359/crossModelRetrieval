"""性能参数：集中读取环境变量，供压测时按档位调参。

压测的目标后端在云服务器上，所以这里的每一个参数都必须能在启动时用环境变量
覆盖，而不需要改代码、重新打包：

    PERF_TORCH_THREADS  torch 每个请求可用的 CPU 线程数（默认 4）
    PERF_FAISS_THREADS  faiss 检索线程数（默认 1，检索本身只要 0.3ms）
    PERF_MAX_CONCURRENCY  同时在飞的请求上限（默认 0 = 不限）
    PERF_BATCH_ENABLED    是否开启动态批处理（默认 1）
    PERF_MAX_BATCH        单批最大条数（默认 16）
    PERF_MAX_WAIT_MS      攒批最长等待毫秒（默认 10）
    PERF_METRICS_WINDOW   /api/metrics 的滚动窗口请求数（默认 5000）

为什么要在这里统一收口：压测要对比的正是「线程数 16 还是 4」「批处理开还是关」，
如果这些值是硬编码在代码里的，每对比一组就要改代码、重开服务，数据就不可比了。
"""

import os

import torch


def _env_int(name, default):
    """读一个整数环境变量，非法值退回默认值。

    Args:
        name: 环境变量名。
        default: 环境变量不存在或为空时的默认值。

    Returns:
        解析后的整数。
    """
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_bool(name, default):
    """读一个布尔环境变量，接受 1/0、true/false、yes/no。

    Args:
        name: 环境变量名。
        default: 环境变量不存在时的默认值。

    Returns:
        解析后的布尔值。
    """
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


class PerfConfig:
    """一次启动生效的全部性能参数。

    Attributes:
        torch_threads: torch 单个算子可用的线程数。
        faiss_threads: faiss 内部 OpenMP 线程数。
        max_concurrency: 在飞请求上限，0 表示不限。
        batch_enabled: 是否开启动态批处理。
        max_batch: 单批最大条数。
        max_wait_ms: 攒批最长等待时间（毫秒）。
        metrics_window: 指标滚动窗口长度。
    """

    def __init__(self):
        """从环境变量构造配置，缺省值即"能直接跑"的推荐值。"""
        self.torch_threads = _env_int("PERF_TORCH_THREADS", 4)
        self.faiss_threads = _env_int("PERF_FAISS_THREADS", 1)
        self.max_concurrency = _env_int("PERF_MAX_CONCURRENCY", 0)
        self.batch_enabled = _env_bool("PERF_BATCH_ENABLED", True)
        self.max_batch = _env_int("PERF_MAX_BATCH", 16)
        self.max_wait_ms = _env_int("PERF_MAX_WAIT_MS", 10)
        self.metrics_window = _env_int("PERF_METRICS_WINDOW", 5000)

    def apply(self):
        """把线程数真正设进 torch 与 faiss。

        torch 的线程数是进程级的，一次设好即可；faiss 若不显式设成 1，
        默认会开满核，单条 0.3ms 的检索反而被线程调度拖慢。
        """
        torch.set_num_threads(max(1, self.torch_threads))
        try:
            import faiss

            faiss.omp_set_num_threads(max(1, self.faiss_threads))
        except Exception:  # noqa: BLE001  faiss 是可选依赖，装了才设
            pass

    def to_dict(self):
        """导出为字典，供 /api/metrics 与启动日志打印。

        Returns:
            键值全是可 JSON 序列化的标量。
        """
        return {
            "torch_threads": self.torch_threads,
            "faiss_threads": self.faiss_threads,
            "max_concurrency": self.max_concurrency,
            "batch_enabled": self.batch_enabled,
            "max_batch": self.max_batch,
            "max_wait_ms": self.max_wait_ms,
            "metrics_window": self.metrics_window,
            "torch_threads_effective": torch.get_num_threads(),
        }


CONFIG = PerfConfig()
