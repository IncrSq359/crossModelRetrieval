"""旧管线（预提特征 + 投影层）的数据读取。

单独成文件，避免为了读两个 .pth 而拖入 dataset.py 的 torchcodec 依赖。

产物布局见 data/data_store/：
    image_features.pth         features [31014, 768] / filenames / splits
    text_features.pth          features [155070, 768] / filenames / caption_idxs
    text_features_v2.pth       cls, mean [155070, 768] / filenames / caption_idxs
    projection_flickr30k.pth   proj_img / proj_txt / embed_dim
"""

from pathlib import Path

import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_STORE = PROJECT_ROOT / "data" / "data_store"
IMG_FEAT_PATH = DATA_STORE / "image_features.pth"
TXT_FEAT_PATH = DATA_STORE / "text_features.pth"
PROJ_PATH = DATA_STORE / "projection_flickr30k.pth"


def load_data(img_path=None, txt_path=None):
    """加载缓存特征，并建好评测要用的索引。

    Args:
        img_path: 图像特征文件，默认 data/data_store/image_features.pth。
        txt_path: 文本特征文件，默认 data/data_store/text_features.pth。
    Returns:
        字典，键为：
            img_feat: 图像特征 [31014, 768]。
            txt_feat: 文本特征。有 "features" 时直接用（768 维，
                对应 proj_txt 输入 768）；有 "mean" 与 "cls" 时拼成 1536 维
                （对应输入更宽的投影层）。
            caption_rows_of: 图像行号 -> 该图 5 条 caption 的行号列表。
            train_img_rows: 训练集图像行号列表。
            val_img_rows: 验证集图像行号列表。
    """
    img_path = Path(img_path) if img_path else IMG_FEAT_PATH
    txt_path = Path(txt_path) if txt_path else TXT_FEAT_PATH
    img_data = torch.load(img_path, map_location="cpu", weights_only=False)
    txt_data = torch.load(txt_path, map_location="cpu", weights_only=False)

    # 文件名 -> 图像特征行号
    img_index = {fn: i for i, fn in enumerate(img_data["filenames"])}

    # 图像行号 -> 该图 5 条 caption 的行号
    caption_rows_of = {}
    for txt_row, fn in enumerate(txt_data["filenames"]):
        caption_rows_of.setdefault(img_index[fn], []).append(txt_row)

    splits = img_data["splits"]
    train_img_rows = [i for i, s in enumerate(splits) if s == "train"]
    val_img_rows = [i for i, s in enumerate(splits) if s == "val"]

    if "features" in txt_data:
        txt_feat = txt_data["features"]
    elif "mean" in txt_data and "cls" in txt_data:
        if txt_data["mean"].shape != txt_data["cls"].shape:
            raise ValueError(
                "mean 与 cls 形状必须一致，实际为 "
                f"{tuple(txt_data['mean'].shape)} 和 {tuple(txt_data['cls'].shape)}")
        txt_feat = torch.cat((txt_data["mean"], txt_data["cls"]), dim=1)
    else:
        raise KeyError(
            f"{txt_path} 里既没有 'features'，也没有 'mean'+'cls'；"
            f"现有键：{list(txt_data)}")

    return {
        "img_feat": img_data["features"],
        "txt_feat": txt_feat,
        "caption_rows_of": caption_rows_of,
        "train_img_rows": train_img_rows,
        "val_img_rows": val_img_rows,
    }


def load_projection(path=None):
    """加载训练好的投影层权重。

    Args:
        path: projection_flickr30k.pth 的路径，默认取 data/data_store 下的。
    Returns:
        (proj_img, proj_txt)：两个载入了权重的 nn.Linear。
    """
    ckpt = torch.load(Path(path) if path else PROJ_PATH,
                      map_location="cpu", weights_only=False)

    proj_img = nn.Linear(ckpt["proj_img"]["weight"].shape[1], ckpt["embed_dim"])
    proj_txt = nn.Linear(ckpt["proj_txt"]["weight"].shape[1], ckpt["embed_dim"])
    proj_img.load_state_dict(ckpt["proj_img"])
    proj_txt.load_state_dict(ckpt["proj_txt"])
    proj_img.eval()
    proj_txt.eval()
    return proj_img, proj_txt
