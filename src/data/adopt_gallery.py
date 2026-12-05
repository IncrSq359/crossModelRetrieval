"""收纳已有 .npy 图库为合法缓存。

单独成一个入口，避免 `python -m src.data.gallery_cache` 触发
「模块已被包导入」的 RuntimeWarning。

    python -m src.data.adopt_gallery --npy output/gallery_cache/gallery_coco_118287.npy \
        --data coco --split train --ckpt output/dual_tower/best_20261130_061637_coco01.pt
"""

from .gallery_cache import _main

if __name__ == "__main__":
    _main()
