"""双塔模型的编码器加载 + 冻结/解冻控制。

图像编码器是 ConvNeXt-T（ImageNet-1k 权重），输出 768 维；
文本编码器是手写 BERT（bert-base-uncased 权重），输出 [B, L, 768]。

默认全部冻结（只训练投影层）。要微调时按「从后往前」解冻：

    unfreeze_convnext_last_stages(model.convnext, 1)   # 最后一个 stage + norm
    unfreeze_bert_last_layers(model.bert, 2)           # 最后 2 层 encoder

先冻结、临到第二阶段再解冻，比构造时就解冻更灵活，
因为两阶段训练需要换优化器（不同参数组给不同 lr）。
"""

import os

# 云端首次运行需要联网拉 bert-base-uncased；本地已有缓存时会直接用缓存
# （load_hf_weights 里先试 local_files_only=True）。想强制离线：HF_HUB_OFFLINE=1
os.environ.setdefault("HF_HUB_OFFLINE", "0")

import torch
from torch import nn
from .Convnext import ConvNeXt
from .DualTower import DualTowerModel
from .bert_model.BERT import BERT
from .bert_model.load_bert_weights import load_hf_weights


def freeze_all(module: nn.Module) -> None:
    """把整个模块的所有参数设为不可训练。"""
    for p in module.parameters():
        p.requires_grad = False


def unfreeze_convnext_last_stages(net: ConvNeXt, n_stages: int = 1) -> int:
    """解冻 ConvNeXt 最后 n_stages 个 stage，以及末尾的 norm。

    stage 之间的 downsample_layers 保持冻结：参数量小、对最终特征影响次要，
    少解冻一点能明显降低过拟合风险。

    Args:
        net: ConvNeXt 实例。
        n_stages: 解冻最后几个 stage（0~4），0 表示保持全冻结。
    Returns:
        本次解冻的参数个数。
    """
    freeze_all(net)
    if n_stages <= 0:
        return 0
    n_stages = min(n_stages, len(net.stages))
    for stage in list(net.stages)[-n_stages:]:
        for p in stage.parameters():
            p.requires_grad = True
    # norm 直接作用在输出上，跟着最后一个 stage 一起解冻
    for p in net.norm.parameters():
        p.requires_grad = True
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


def unfreeze_bert_last_layers(bert: BERT, n_layers: int = 2) -> int:
    """解冻 BERT 最后 n_layers 个 encoder 层（embedding 始终冻结）。

    embedding 里是 30522x768 的词表，解冻它既费显存又容易过拟合，
    微调时通常不动。

    Args:
        bert: 手写 BERT 实例。
        n_layers: 解冻最后几层，0 表示保持全冻结。
    Returns:
        本次解冻的参数个数。
    """
    freeze_all(bert)
    if n_layers <= 0:
        return 0
    n_layers = min(n_layers, len(bert.layers))
    for layer in list(bert.layers)[-n_layers:]:
        for p in layer.parameters():
            p.requires_grad = True
    return sum(p.numel() for p in bert.parameters() if p.requires_grad)


def load_convnext(weights_path, device=None):
    """加载本地权重的 ConvNeXt-T，改造成 768 维特征提取器并冻结。

    Args:
        weights_path: 本地权重文件路径（如 data/raw/convnext_tiny_1k_224_ema.pth）。
        device: 目标设备；None 表示留在 CPU（由调用方之后统一 .to(device)）。
    Returns:
        冻结且处于 eval 模式的 ConvNeXt-T，输出 [B, 768]。
    """
    net = ConvNeXt(out_class=1000)
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
    if "model" in ckpt:
        state = ckpt["model"]
    elif "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        state = ckpt
    net.load_state_dict(state, strict=True)
    net.head = nn.Identity()
    freeze_all(net)
    net.eval()
    if device is not None:
        net.to(device)
    return net


def load_bert(device=None, hf_local_dir=None):
    """加载手写 BERT 并载入 bert-base-uncased 预训练权重，冻结后作为 768 维文本编码器。

    Args:
        device: 目标设备；None 表示留在 CPU。
        hf_local_dir: 本地权重目录（含 config.json + model.safetensors）。
            为空时按 hf_local 的优先级自动查找：显式目录 → data/raw/bert-base-uncased/ →
            本机 HF 缓存 → 联网。
    Returns:
        冻结且处于 eval 模式的手写 BERT；输出完整序列，[B, L, 768]。
    """
    bert = BERT(30522, 768, 12, 12, 0.1)
    bert = load_hf_weights(bert, local_dir=hf_local_dir)
    freeze_all(bert)
    bert.eval()
    if device is not None:
        bert.to(device)
    return bert


def trainable_parameter_summary(model: nn.Module):
    """返回 (可训练参数量, 总参数量)，用于打印/记录。"""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def load_dual_tower(ckpt_path, convnext_weights, hf_local_dir=None, device=None):
    """从训练 checkpoint 重建一个纯推理用的双塔模型。

    投影层结构按 checkpoint 里实际的 key 自动识别：训练代码改过投影结构之后，
    老 checkpoint 的 key 会和新结构对不上（`proj_img.weight` vs `proj_img.0.weight`）。
    与其为了跑一次评估去改模型定义，不如让加载器认 key。

    Args:
        ckpt_path: save_checkpoint 产出的 .pt（内含 "model" 状态字典）。
        convnext_weights: ConvNeXt-T 官方权重（ckpt 里已有，但构造时仍需要它初始化）。
        hf_local_dir: BERT 本地权重目录，空则按 hf_local 的优先级自动找。
        device: 目标设备；None 表示留在 CPU。
    Returns:
        (model, meta)：eval 模式、requires_grad=False 的 DualTowerModel，
        meta 含 embed_dim / proj_mlp / epoch / 参数总量。
    """
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ck["model"] if "model" in ck else ck

    # 单层 Linear 的 key 是 proj_img.weight；MLP 的最后一层是 proj_img.3.weight
    proj_mlp = any(k.startswith("proj_img.0.") for k in state)
    last = "proj_img.3.weight" if proj_mlp else "proj_img.weight"
    if last not in state:
        raise KeyError(f"{ckpt_path} 里的投影层 key 既不是 MLP 也不是单层 Linear，"
                       f"现有 proj_img.* 键：{[k for k in state if k.startswith('proj_img')]}")
    embed_dim = int(state[last].shape[0])

    convnext = load_convnext(convnext_weights)
    bert = load_bert(hf_local_dir=hf_local_dir)
    model = DualTowerModel(convnext, bert, embed_dim=embed_dim, proj_mlp=proj_mlp)
    model.load_state_dict(state, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    if device is not None:
        model.to(device)

    n_total = sum(p.numel() for p in model.parameters())
    meta = {"embed_dim": embed_dim, "proj_mlp": proj_mlp, "n_params": n_total,
            "epoch": ck.get("epoch"), "best": ck.get("best")}
    return model, meta