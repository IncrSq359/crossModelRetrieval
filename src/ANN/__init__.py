"""ANN 索引实现。

`Index` 优先用 HNSW.py（faiss + 可选自实现 C++），该模块依赖 hnsw_cpp
（目前只有 Windows 的 .pyd），导入失败时回退到纯 faiss 的 HNSW_faiss.py。
"""

try:  # 自实现 C++ 扩展，仅 Windows 有预编译产物
    from .hnsw_cpp import HNSW
except ImportError:
    HNSW = None

try:
    from .HNSW import Index
except ImportError:  # 没有 hnsw_cpp 时退到纯 faiss 版本
    from .HNSW_faiss import Index

__all__ = ["Index", "HNSW"]
