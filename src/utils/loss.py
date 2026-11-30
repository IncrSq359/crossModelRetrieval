import torch
from torch.nn import functional as F
from torch import Tensor


def info_nce_loss(img_emb, txt_emb, temperature=0.07):
    """双向 InfoNCE 损失。

    Args:
        img_emb: 图像向量 [B, D]，已 L2 归一化。
        txt_emb: 文本向量 [B, D]，已 L2 归一化。
        temperature: 温度系数，越小越「尖锐」。
    Returns:
        标量损失。
    """
    logits = img_emb @ txt_emb.T / temperature  # [B, B]，对角线是正样本
    labels = torch.arange(
        img_emb.shape[0], device=img_emb.device)  # 第 i 行的正确答案是第 i 列
    loss_i2t = F.cross_entropy(logits, labels, label_smoothing=0.1)  # 按行：图找文
    loss_t2i = F.cross_entropy(logits.T, labels, label_smoothing=0.1)  # 按列：文找图
    return (loss_i2t + loss_t2i) / 2


def info_nce_loss_queue(img_emb: Tensor, txt_emb: Tensor, q_img, q_txt, temperature=0.07, label_smoothing=0.1):
    all_img = torch.cat([img_emb, q_img], dim=0)
    all_txt = torch.cat([txt_emb, q_txt], dim=0)
    labels = torch.arange(img_emb.shape[0], device=img_emb.device)

    logits_i2t = img_emb@all_txt.T/temperature
    logits_t2i = txt_emb@all_img.T/temperature
    loss_i2t = F.cross_entropy(
        logits_i2t, labels, label_smoothing=label_smoothing)
    loss_t2i = F.cross_entropy(
        logits_t2i, labels, label_smoothing=label_smoothing)

    return (logits_t2i+logits_i2t)*0.5
