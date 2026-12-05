"""图库模块：负责文件名与 caption 的对应关系。

图库向量本身由 ``src.data.gallery_cache.build_gallery`` 用模型编码并缓存，
这里只处理「标注 CSV ↔ 文件名 ↔ 图库行号」这三者的映射。
"""

import csv


def load_captions(csv_path):
    """读取标注 CSV，按图片文件名归拢 caption。

    Args:
        csv_path: 标注 CSV 路径。
    Returns:
        dict：键是文件名，值是该图的 caption 列表（共 5 条）。
    """
    captions = {}
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            captions.setdefault(row["filename"], []).append(row["caption"])
    return captions


def build_filename_index(filenames):
    """建立 文件名 -> 特征矩阵行号 的映射。

    Args:
        filenames: 文件名列表，第 i 个元素对应特征矩阵第 i 行。
    Returns:
        dict：键是文件名，值是行号（从 0 开始）。
    """
    return {fn: i for i, fn in enumerate(filenames)}
