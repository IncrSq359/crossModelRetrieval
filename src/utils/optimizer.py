import torch
import math
_DEEPEST = 10 ** 6  # 哨兵：表示「排在该塔所有层之后」，实际层号由调用方解析

def _layer_depth(name: str) -> int:
    """把参数名映射成「从浅到深」的整数序号，用于分层学习率衰减。

    BERT:     bert.layers.<i>                -> i
    ConvNeXt: convnext.downsample_layers.<i> -> 2i      （下采样在 stage i 之前）
              convnext.stages.<i>            -> 2i + 1
              convnext.norm                  -> _DEEPEST（跟随该塔最深层）
    其余（embedding 等）                      -> 0
    """
    nums = [int(t) for t in name.split(".") if t.isdigit()]
    if name.startswith("bert.layers.") and nums:
        return nums[0]
    if name.startswith("convnext.downsample_layers."):
        return 2 * (nums[0] if nums else 0)
    if name.startswith("convnext.stages."):
        return 2 * (nums[0] if nums else 0) + 1
    if name.startswith("convnext.norm"):
        return _DEEPEST
    return 0


def _tower_of(name: str) -> str:
    return "bert" if name.startswith("bert.") else "convnext"

def build_optimizer(model, args, lr_proj):
    """投影层用 lr_proj；两个编码器按「逐层衰减」给 lr_enc × decay^Δ。

    - 同一批参数绝不能出现在两个 group（PyTorch 会直接 ValueError）
    - 1 维参数（bias / LayerNorm 的 γ、β）一律不做 weight decay
      —— 投影层里的 LayerNorm 也属于此类，所以不能只按 "proj_" 前缀分类
    - 两个塔的层号各自归一化，不混在同一个尺度上比较
    """
    proj_decay, proj_nodecay = [], []
    entries = []          # (塔, 原始层号, 是否不做 wd, param)

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        no_decay = p.ndim == 1
        if name.startswith("proj_"):
            (proj_nodecay if no_decay else proj_decay).append(p)
            continue
        entries.append((_tower_of(name), _layer_depth(name), no_decay, p))

    # 第一遍：每个塔的最大「有限」层号（哨兵不参与）
    max_depth = {}
    for tower, depth, _, _ in entries:
        if depth < _DEEPEST:
            max_depth[tower] = max(max_depth.get(tower, depth), depth)

    # 第二遍：哨兵归到该塔最深层，再按 (塔, 层号, 是否 wd) 分桶
    buckets: dict[tuple[str, int], dict[str, list]] = {}
    for tower, depth, no_decay, p in entries:
        if depth >= _DEEPEST:
            depth = max_depth.get(tower, 0)
        slot = buckets.setdefault((tower, depth), {"decay": [], "nodecay": []})
        slot["nodecay" if no_decay else "decay"].append(p)

    groups = []
    if proj_decay:
        groups.append({"params": proj_decay, "lr": lr_proj,
                       "weight_decay": args.weight_decay})
    if proj_nodecay:
        groups.append({"params": proj_nodecay, "lr": lr_proj,
                       "weight_decay": 0.0})

    for (tower, depth) in sorted(buckets):
        lr = args.lr_enc * (args.layer_lr_decay ** (max_depth[tower] - depth))
        slot = buckets[(tower, depth)]
        if slot["decay"]:
            groups.append({"params": slot["decay"], "lr": lr,
                           "weight_decay": args.weight_decay})
        if slot["nodecay"]:
            groups.append({"params": slot["nodecay"], "lr": lr,
                           "weight_decay": 0.0})

    if not groups:
        raise SystemExit("[optimizer] 没有可训练参数")

    # 保险：确认没有参数被重复收集
    seen, dup = set(), 0
    for g in groups:
        for p in g["params"]:
            if id(p) in seen:
                dup += 1
            seen.add(id(p))
    if dup:
        raise SystemExit(f"[optimizer] 参数重复分组：{dup} 个")

    return torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)

def make_scheduler(opt, total_steps, warmup_steps):
    """线性 warmup + cosine 衰减，按优化器步计数。"""
    total_steps = max(1, total_steps)
    warmup_steps = max(1, min(warmup_steps, total_steps - 1))

    def fn(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(opt, fn)