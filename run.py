"""启动入口：python run.py 即可启动后端并提供前端页面。

压测时不需要改代码，全部用环境变量覆盖：

    HOST=0.0.0.0            监听地址（部署到云服务器时改成 0.0.0.0）
    PORT=8000               监听端口
    SERVE_WORKERS=4         进程数（每个进程会独立加载一份模型，注意内存）
    PERF_TORCH_THREADS=4    每请求 torch 线程数（见 app/backend/perf.py）
    PERF_BATCH_ENABLED=1    是否开启动态批处理
    PERF_MAX_CONCURRENCY=0  在飞请求上限，0 表示不限

例：云端 8 进程、每进程 4 线程压满 32 核
    SERVE_WORKERS=8 PERF_TORCH_THREADS=4 python run.py
"""

import os

import uvicorn


def main():
    """启动 FastAPI 服务；参数全部来自环境变量，缺省即本机开发配置。"""
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    workers = max(1, int(os.environ.get("SERVE_WORKERS", "1")))
    log_level = os.environ.get("LOG_LEVEL", "info")
    print(f"[启动] 监听 {host}:{port}  worker={workers}  日志级别={log_level}")
    uvicorn.run(
        "app.backend.main:app",
        host=host,
        port=port,
        workers=workers,
        log_level=log_level,
    )


if __name__ == "__main__":
    main()
