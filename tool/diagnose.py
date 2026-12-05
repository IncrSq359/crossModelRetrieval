"""嵌入空间健康度诊断：定位到底是图像塔还是文本塔限制了检索。

不需要重新训练，读一个 checkpoint 就能跑。

用法（项目根目录）：

    python -m src.diagnose --ckpt output/dual_tower/best_20261130_061637_coco01.pt
    python -m src.diagnose --ckpt ... --max-images 2000
    python -m src.diagnose --ckpt ... --split test

为什么需要它
--------------------------------------------------------------------------
Recall@K 只告诉你"结果好不好"，不告诉你"为什么不好"。这个脚本量四件事：

  1. 平均两两余弦   —— 越大说明向量越挤（各向异性严重）
  2. 最近邻余弦     —— 每个向量和它最近的邻居有多像
  3. 有效秩         —— exp(归一化奇异值的熵)，512 维里真正用到了几维
                       远小于 embed_dim 就说明空间坍缩了
  4. 跨模态 margin  —— 正样本对余弦 − 随机对余弦，衡量对齐到底有多强

并且**同时**测量四个空间：
  原始图像特征 (ConvNeXt 768)  →  投影后图像 (embed_dim)
  原始文本特征 (mean‖CLS 1536) →  投影后文本 (embed_dim)

这样能区分"编码器本身就这样"和"投影层把它压塌了"。
如果图像侧有效秩明显低于文本侧，那 T2I 的瓶颈就在图像塔。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import CreateDataset, ImageListDataset, val_transform
from .model.model import load_bert, load_convnext
from .model.DualTower import DualTowerModel
from .utils.env_check import pick_device, pick_amp, resolve_workers
from .utils.hf_local import load_tokenizer
from .utils.layer_normalize import layer_norm

SRC_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_ROOT.parent
DATA_PATH = PROJECT_ROOT / "data"

DEFAULT_CONVNEXT = DATA_PATH / "raw" / "convnext_tiny_1k_224_ema.pth"
DEFAULT_FLICKR_CSV = DATA_PATH / "annotations" / "captions_flickr30k.csv"
DEFAULT_FLICKR_IMG = DATA_PATH / "raw" / "flickr30k" / "flickr30k-images"
DEFAULT_COCO_CSV = DATA_PATH / "annotations" / "captions_val2017.csv"
DEFAULT_COCO_IMG = DATA_PATH / "COCO2017" / "val2017"


# ---------------------------------------------------------------------------
# 指标
# ---------------------------------------------------------------------------
def space_stats(E: torch.Tensor) -> dict:
    """一个嵌入空间的几何指标。

    Args:
        E: [N, D] 嵌入矩阵（未归一化也可以）。
    Returns:
        含 mean_cos / nn_cos / eff_rank / dim 的字典。
    """
    E = F.normalize(E.double(), dim=-1)
    n = len(E)
    sim = E @ E.T
    off = sim[~torch.eye(n, dtype=torch.bool)]

    # 最近邻余弦：第 i 行最大的两个值里，第 2 个就是最近邻（第 1 个是自己）
    nn_cos = sim.topk(2, dim=1).values[:, 1].mean()

    # 有效秩 = exp(归一化奇异值的熵)，见 Roy & Vetterli (2007)
    # 上限是 D（各向同性），退化到很少几个方向时会明显掉下来
    C = E - E.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(C)
    p = sv / sv.sum()
    eff_rank = float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()))

    return {
        "dim": E.shape[1],
        "mean_cos": float(off.mean()),
        "nn_cos": float(nn_cos),
        "eff_rank": eff_rank,
    }


def rank_distribution(sim: torch.Tensor, gt: torch.Tensor) -> dict:
    """正确项在排序里的名次分布 —— 直接看尾部有多肥。

    Args:
        sim: [Q, N] 相似度矩阵。
        gt: [Q] 每个查询的正确项列号。
    Returns:
        含 mean_rank 与各档命中率的字典。
    """
    order = sim.argsort(dim=1, descending=True)
    rank = (order == gt[:, None]).float().argmax(dim=1) + 1  # 1-based
    n = sim.shape[1]
    return {
        "mean_rank": float(rank.float().mean()),
        "chance_rank": (n + 1) / 2,
        "R@1": float((rank <= 1).float().mean()),
        "R@5": float((rank <= 5).float().mean()),
        "R@10": float((rank <= 10).float().mean()),
        "R@50": float((rank <= 50).float().mean()),
    }


def rank_distribution_i2t(sim: torch.Tensor, gt_of_caption: torch.Tensor) -> dict:
    """图搜文的名次分布（**多正例**：每张图有自己的 5 条 caption）。

    Args:
        sim: [N_img, N_txt] 相似度矩阵。
        gt_of_caption: [N_txt] 每条 caption 属于哪张图。
    Returns:
        与 rank_distribution 同结构的字典；名次取"最好的那条正确 caption"。
    """
    order = sim.argsort(dim=1, descending=True)        # [N_img, N_txt]
    owner = gt_of_caption[order]                       # 每个位置上的 caption 属于哪张图
    is_self = owner == torch.arange(sim.shape[0])[:, None]
    rank = is_self.float().argmax(dim=1) + 1           # 1-based，第一条命中即止
    n = sim.shape[1]
    return {
        "mean_rank": float(rank.float().mean()),
        "chance_rank": (n + 1) / 2,
        "R@1": float((rank <= 1).float().mean()),
        "R@5": float((rank <= 5).float().mean()),
        "R@10": float((rank <= 10).float().mean()),
        "R@50": float((rank <= 50).float().mean()),
    }


def _proj_from_ckpt(sd: dict, prefix: str, embed_dim: int) -> torch.nn.Module:
    """按 checkpoint 的键名还原投影层结构。

    支持两种实现：
      单层 Linear    -> f"{prefix}.weight"        形状 (embed_dim, in_dim)
      Sequential MLP -> f"{prefix}.<i>.weight"    按索引排序还原，
                        二维参数视为 Linear（中间插 GELU），一维视为 LayerNorm。

    这样无论工作区当前是线性投影还是 MLP，都能诊断历史 checkpoint。
    """
    if f"{prefix}.weight" in sd:
        return torch.nn.Linear(sd[f"{prefix}.weight"].shape[1], embed_dim)

    idxs = sorted({int(k.split(".")[1]) for k in sd
                   if k.startswith(prefix + ".")
                   and len(k.split(".")) > 2 and k.split(".")[1].isdigit()})
    if not idxs:
        raise SystemExit(f"checkpoint 里找不到 {prefix}.* 的参数")

    mods = []
    last = len(idxs) - 1
    for pos, i in enumerate(idxs):
        w = sd[f"{prefix}.{i}.weight"]
        if w.dim() == 2:                       # Linear
            mods.append(torch.nn.Linear(w.shape[1], w.shape[0]))
            if pos != last:                    # 只在中间插激活，末尾不能插
                mods.append(torch.nn.GELU())
        else:                                  # 一维 = LayerNorm 的 γ
            mods.append(layer_norm(-1, w.shape[0]))
    return torch.nn.Sequential(*mods)


def _in_dim(mod: torch.nn.Module) -> int:
    for m in mod.modules():
        if isinstance(m, torch.nn.Linear):
            return m.in_features
    raise SystemExit("投影层里没有 Linear")


def print_space(name: str, s: dict, ref_rank: float | None = None) -> None:
    warn = ""
    # 有效秩不到 embed_dim 的 20% 就认为空间明显坍缩
    if s["eff_rank"] < 0.2 * s["dim"]:
        warn = "  <-- 坍缩"
    print(f"  {name:<26} D={s['dim']:<5d} 平均余弦 {s['mean_cos']:+.4f}  "
          f"最近邻 {s['nn_cos']:+.4f}  有效秩 {s['eff_rank']:6.1f} "
          f"({s['eff_rank']/s['dim']*100:4.1f}%){warn}")


def print_ranks(name: str, r: dict) -> None:
    print(f"  {name:<10} 平均名次 {r['mean_rank']:7.1f} (随机 {r['chance_rank']:.1f})   "
          f"R@1 {r['R@1']:.4f}  R@5 {r['R@5']:.4f}  R@10 {r['R@10']:.4f}  "
          f"R@50 {r['R@50']:.4f}")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
@torch.no_grad()
def diagnose(ckpt_path: Path, csv_path: Path, images_path: Path, args,
             device, amp_dtype, workers) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ck_args = ckpt.get("args", {}) or {}
    embed_dim = int(ckpt.get("embed_dim") or ck_args.get("embed_dim") or 256)
    print(f"[ckpt] {ckpt_path.name}")
    print(f"[ckpt] epoch={ckpt.get('epoch')} stage={ckpt.get('stage')} "
          f"best={ckpt.get('best')} embed_dim={embed_dim}")
    for key in ("unfreeze_conv_stages", "unfreeze_bert_layers", "epochs",
                "batch_size", "lr_enc", "weight_decay", "train_csv"):
        if key in ck_args:
            print(f"[ckpt]   {key} = {ck_args[key]}")

    # ---------- 模型 ----------
    # 投影层的输入宽度由 checkpoint 决定，而不是由工作区当前的源码决定：
    #   768  = 只用 masked mean
    #   1536 = mean ‖ CLS
    # 这样无论本地是哪个 readout 变体，都能正确复现被诊断的那一次训练。
    sd = ckpt["model"]
    img_proj = _proj_from_ckpt(sd, "proj_img", embed_dim)
    txt_proj = _proj_from_ckpt(sd, "proj_txt", embed_dim)
    img_in, txt_in = _in_dim(img_proj), _in_dim(txt_proj)
    readout = {768: "mean", 1536: "mean‖CLS", 2304: "mean‖CLS‖max"}.get(
        txt_in, f"{txt_in}d")
    print(f"[ckpt] readout = {readout}（proj_txt 输入 {txt_in} 维）")
    print(f"[ckpt] proj_img = {type(img_proj).__name__}"
          f"{'(' + str(len(img_proj)) + ' 层)' if isinstance(img_proj, torch.nn.Sequential) else ''}, "
          f"proj_txt = {type(txt_proj).__name__}"
          f"{'(' + str(len(txt_proj)) + ' 层)' if isinstance(txt_proj, torch.nn.Sequential) else ''}")

    model = DualTowerModel(load_convnext(str(DEFAULT_CONVNEXT)), load_bert(),
                           embed_dim=embed_dim)
    model.proj_img = img_proj
    model.proj_txt = txt_proj
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        raise SystemExit(f"权重不完整，缺少 {len(missing)} 个键，例如 {missing[:5]}")
    if unexpected:
        print(f"[ckpt][warn] 多余键 {len(unexpected)} 个，例如 {unexpected[:5]}")
    model.to(device).eval()

    # ---------- 数据 ----------
    tokenizer = load_tokenizer(None)
    ds = CreateDataset(str(csv_path), str(images_path), val_transform(), tokenizer,
                       maxLen=args.max_len, pretokenize=True)
    filenames = list(dict.fromkeys(r["filename"] for r in ds.rows))
    if args.split:
        keep = {r["filename"] for r in ds.rows if r["split"] == args.split}
        filenames = [f for f in filenames if f in keep]
        if not filenames:
            raise SystemExit(f"split={args.split} 里没有图片")
    filenames = filenames[: args.max_images]
    pos = {fn: i for i, fn in enumerate(filenames)}
    sel = [(i, r) for i, r in enumerate(ds.rows) if r["filename"] in pos]
    gt = torch.tensor([pos[r["filename"]] for _, r in sel], dtype=torch.long)
    print(f"[data] 候选池 {len(filenames)} 图 / {len(sel)} 条 caption"
          + (f"（split={args.split}）" if args.split else ""))

    def ctx():
        return torch.autocast(device_type=device.type, dtype=amp_dtype,
                              enabled=amp_dtype is not None)

    # ---------- 编码：同时拿原始特征和投影后嵌入 ----------
    img_ds = ImageListDataset(filenames, images_path, val_transform())
    loader = DataLoader(img_ds, batch_size=args.eval_batch_size, shuffle=False,
                        num_workers=workers, pin_memory=(device.type == "cuda"))
    img_raw, img_emb = [], []
    for batch in loader:
        batch = batch.to(device, non_blocking=True)
        with ctx():
            raw = model.convnext(batch).float()
            emb = F.normalize(model.proj_img(raw), dim=1).float()
        img_raw.append(raw.cpu())
        img_emb.append(emb.cpu())
    img_raw = torch.cat(img_raw)
    img_emb = torch.cat(img_emb)

    row_ids = [i for i, _ in sel]
    ids_all, mask_all = ds.input_ids[row_ids], ds.attention_mask[row_ids]
    txt_raw, txt_emb = [], []
    for s in range(0, ids_all.shape[0], args.eval_batch_size):
        ids = ids_all[s:s + args.eval_batch_size].to(device, non_blocking=True)
        msk = mask_all[s:s + args.eval_batch_size].to(device, non_blocking=True)
        with ctx():
            hidden = model.bert(ids, msk).float()
            mean = (hidden * msk.unsqueeze(-1)).sum(1) / msk.sum(1, keepdim=True)
            # 与 checkpoint 的 readout 保持一致
            raw = torch.cat((mean, hidden[:, 0, :]), dim=1) if txt_in >= 1536 else mean
            emb = F.normalize(model.proj_txt(raw), dim=1).float()
        txt_raw.append(raw.cpu())
        txt_emb.append(emb.cpu())
    txt_raw = torch.cat(txt_raw)
    txt_emb = torch.cat(txt_emb)

    # ---------- 几何健康度 ----------
    print("\n[1] 嵌入空间几何（各向异性/有效秩只取前 1000 个样本估计，足够稳定）")
    n_cmp = min(len(img_emb), len(txt_emb), 1000)
    s_img_raw = space_stats(img_raw[:n_cmp])
    s_img_emb = space_stats(img_emb[:n_cmp])
    s_txt_raw = space_stats(txt_raw[:n_cmp])
    s_txt_emb = space_stats(txt_emb[:n_cmp])
    print("  原始特征（未投影）:")
    print_space("  ConvNeXt (768)", s_img_raw)
    print_space("  BERT mean‖CLS", s_txt_raw)
    print("  投影后（实际用于检索）:")
    print_space("  image_emb", s_img_emb)
    print_space("  text_emb", s_txt_emb)

    # ---------- 检索名次分布 ----------
    print("\n[2] 检索名次分布")
    sim_t2i = txt_emb @ img_emb.T          # [Q, N]
    sim_i2t = img_emb @ txt_emb.T          # [N, Q]
    r_t2i = rank_distribution(sim_t2i, gt)
    r_i2t = rank_distribution_i2t(sim_i2t, gt)
    print_ranks("T2I", r_t2i)
    print_ranks("I2T", r_i2t)

    # ---------- 跨模态 margin ----------
    print("\n[3] 跨模态对齐强度")
    tn = F.normalize(txt_emb.double(), dim=-1)
    im = F.normalize(img_emb.double(), dim=-1)
    pos_cos = (tn * im[gt]).sum(-1).mean().item()
    # 随机配对：把图片打乱后按需循环取用，构造等长的「错配」样本
    perm = torch.randperm(len(im), generator=torch.Generator().manual_seed(args.seed))
    idx = perm[torch.arange(len(tn)) % len(im)]
    rnd_cos = (tn * im[idx]).sum(-1).mean().item()
    # 同一个 caption 的最佳错误图片 vs 正确图片，差距有多大
    correct_sim = sim_t2i.gather(1, gt[:, None]).squeeze(1)
    top1 = sim_t2i.topk(min(2, sim_t2i.shape[1]), dim=1)
    is_top1 = (top1.indices[:, 0] == gt)
    best_wrong = torch.where(is_top1, top1.values[:, 1], top1.values[:, 0])
    gap = correct_sim - best_wrong
    print(f"  正样本对余弦        {pos_cos:+.4f}")
    print(f"  随机对余弦          {rnd_cos:+.4f}   (margin {pos_cos - rnd_cos:+.4f})")
    print(f"  正确项 − 最强错误项  整体 {float(gap.mean()):+.4f}")
    if bool(is_top1.any()):
        print(f"    猜对时 {float(is_top1.float().mean()):6.1%}  平均 "
              f"{float(gap[is_top1].mean()):+.4f}  (赢多少)")
    if bool((~is_top1).any()):
        print(f"    猜错时 {float((~is_top1).float().mean()):6.1%}  平均 "
              f"{float(gap[~is_top1].mean()):+.4f}  (输多少)")

    return {
        "ckpt": ckpt_path.name,
        "n_images": len(filenames),
        "n_captions": len(sel),
        "img_raw": s_img_raw, "img_emb": s_img_emb,
        "txt_raw": s_txt_raw, "txt_emb": s_txt_emb,
        "t2i": r_t2i, "i2t": r_i2t,
        "margin": pos_cos - rnd_cos,
    }


def conclusions(res: dict) -> None:
    """把数字翻译成一句话结论。"""
    print("\n[诊断结论]")
    ir, tr = res["img_emb"]["eff_rank"], res["txt_emb"]["eff_rank"]
    i_nn, t_nn = res["img_emb"]["nn_cos"], res["txt_emb"]["nn_cos"]
    print(f"  图像有效秩 {ir:.1f} / 文本有效秩 {tr:.1f}   (比值 {ir/tr:.2f})")
    if ir < 0.7 * tr:
        print("  -> 图像侧更拥挤：T2I 的瓶颈在**图像塔**")
        print("     对策：解冻 ConvNeXt 更深 stage / 提高输入分辨率")
    elif tr < 0.7 * ir:
        print("  -> 文本侧更拥挤：瓶颈在**文本塔**")
        print("     对策：解冻全部 12 层 BERT + layer-wise LR decay")
    else:
        print("  -> 两塔拥挤程度接近，瓶颈是**对齐本身**（负例规模/数据量）")
        print("     对策：memory queue 扩大负例池")
    print(f"  图像最近邻余弦 {i_nn:.4f} / 文本 {t_nn:.4f}")
    if i_nn > 0.9:
        print("  -> 图像嵌入几乎都在同一个方向上，说明图像塔判别力不足")
    margin = res["margin"]
    print(f"  跨模态 margin {margin:+.4f}"
          + ("  -> 偏弱（<0.05），对齐质量不足" if margin < 0.05 else "  -> 尚可"))


def main(argv=None):
    p = argparse.ArgumentParser(description="双塔嵌入空间健康度诊断")
    p.add_argument("--ckpt", default=str(PROJECT_ROOT / "output" / "dual_tower" /
                                         "best_20261130_061637_coco01.pt"))
    p.add_argument("--csv", default=str(DEFAULT_FLICKR_CSV))
    p.add_argument("--images", default=str(DEFAULT_FLICKR_IMG))
    p.add_argument("--split", default="", help="只取某个 split，如 train/val/test")
    p.add_argument("--max-images", type=int, default=1000,
                   help="候选池图片数（caption 数约为它的 5 倍）")
    p.add_argument("--max-len", type=int, default=32)
    p.add_argument("--eval-batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=-1)
    p.add_argument("--amp", choices=["auto", "bf16", "fp16", "none"], default="auto")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--json-out", default="", help="把结果写成 JSON")
    args = p.parse_args(argv)

    device = pick_device(args.device)
    amp_dtype = pick_amp(args.amp, device)
    workers = resolve_workers(args.workers)
    print(f"[env] device={device} amp={amp_dtype} workers={workers}")

    res = diagnose(Path(args.ckpt), Path(args.csv), Path(args.images), args,
                   device, amp_dtype, workers)
    conclusions(res)

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[json] {args.json_out}")


if __name__ == "__main__":
    main()
