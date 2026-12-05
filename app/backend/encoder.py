"""查询侧编码模块：把用户输入的图片或文本变成共享空间的单位向量。

直接复用主线 ``DualTowerModel.encode_image`` / ``encode_text``，不再自己
拼 ``convnext -> proj -> normalize``：那等于把训练、评估、服务三套前向各
写一遍，一旦某处改了（比如 txt 拼接顺序）就会悄悄分叉。
"""

import numpy as np
import torch

from src.model.model import load_dual_tower


def _model_device(model):
    """取模型所在设备。"""
    return next(model.parameters()).device


def pil_to_tensor(img):
    """PIL 图片 -> uint8 CHW 张量。

    torchcodec 解码出来就是这个布局，先转成它再走 val_transform，
    查询侧与图库侧（build_gallery 内部）的预处理才完全一致。

    Args:
        img: PIL.Image。
    Returns:
        形状 [3, H, W] 的 uint8 张量。
    """
    arr = np.array(img.convert("RGB"), dtype=np.uint8)   # copy=True，得到可写数组
    return torch.from_numpy(arr).permute(2, 0, 1)


def load_model(ckpt_path, convnext_path, device=None):
    """加载主线双塔模型。

    Args:
        ckpt_path: 训练产出的 checkpoint（save_checkpoint 的 .pt）。
        convnext_path: ConvNeXt-T 官方权重路径。
        device: 目标设备；None 或 "auto" 时自动选择。
    Returns:
        (model, meta)：eval 模式、全部参数 requires_grad=False 的双塔，
        meta 含 embed_dim / proj_mlp / epoch / best / n_params。
    """
    if device is None or device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    model, meta = load_dual_tower(ckpt_path, convnext_path, device=device)
    return model, meta


def encode_image_batch(model, transform, images):
    """把一批 PIL 图片编码成单位向量（批量版）。

    Args:
        model: load_model 返回的 DualTowerModel。
        transform: 预处理流水线；必须与建图库时用的是同一套。
        images: PIL.Image 列表，长度 B ≥ 1。
    Returns:
        形状 [B, embed_dim] 的 L2 归一化向量，在 CPU 上，行序与 images 一致。
    """
    batch = torch.stack([transform(pil_to_tensor(img)) for img in images], dim=0)
    dev = _model_device(model)
    with torch.no_grad():
        emb = model.encode_image(batch.to(dev, non_blocking=True)).float()
    return emb.cpu()


def encode_text_batch(model, tokenizer, texts, max_len=32):
    """把一批文本编码成单位向量（批量版）。

    Args:
        model: load_model 返回的 DualTowerModel。
        tokenizer: BertTokenizer，参数必须与训练时一致。
        texts: 文本列表，长度 B ≥ 1。
        max_len: 截断/填充长度，必须与训练时一致（32）。
    Returns:
        形状 [B, embed_dim] 的 L2 归一化向量，在 CPU 上，行序与 texts 一致。
    """
    encoded = tokenizer(
        list(texts),
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    dev = _model_device(model)
    with torch.no_grad():
        emb = model.encode_text(
            encoded["input_ids"].to(dev, non_blocking=True),
            encoded["attention_mask"].to(dev, non_blocking=True),
        ).float()
    return emb.cpu()


def encode_text(model, tokenizer, text, max_len=32):
    """把一句文本编码成单位向量。

    Args:
        model: load_model 返回的 DualTowerModel。
        tokenizer: BertTokenizer。
        text: 查询字符串。
        max_len: 截断/填充长度。
    Returns:
        形状 [embed_dim] 的 L2 归一化向量。
    """
    return encode_text_batch(model, tokenizer, [text], max_len=max_len)[0]
