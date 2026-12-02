import torch
from torch.utils.data import DataLoader
from .data import val_transform, ImageListDataset
from .utils.recall import recall_i2t, recall_t2i, ndcg_i2t, ndcg_t2i


@torch.no_grad()
def evaluate(model, ds, images_path, batch_size, device, amp_dtype, workers, max_images=0):
    """在一个划分上算 T2I / I2T 的 Recall 与 NDCG（候选池 = 该划分的图片）。

    Args:
        ds: Dataset。只用它的 rows 和预编码好的 input_ids/attention_mask，
            不会调用 __getitem__，所以传 train 集也不会带入随机增广。
        images_path: 这个划分的图片目录。必须显式传：COCO 的 train/val 和
            Flickr30k 在不同目录下，共用一个 args.images 会取错图。
        max_images: 只用前 N 张图当候选池（0 表示全用）。
            两个数据集要横向比较时，必须让候选池大小一致——
            Recall@K 的绝对值完全由候选池大小决定。

    Returns:
        字典，键形如 "T2I@1" / "I2T@10" / "T2I-NDCG@10"，外加
        "n_images" / "n_captions" 两个规模字段。
    """
    model.eval()
    indexed = list(enumerate(ds.rows))
    # dict.fromkeys 保序去重：候选池的图片顺序在这里固定，pos 映射也基于它
    filenames = list(dict.fromkeys(r["filename"] for _, r in indexed))
    if max_images:
        filenames = filenames[:max_images]
    pos = {fn: i for i, fn in enumerate(filenames)}     #key:图片名,val:图片序号
    sel = [(i, r) for i, r in indexed if r["filename"] in pos]      #被选入测试集的行,i为行号
    gt = torch.tensor([pos[r["filename"]] for _, r in sel], dtype=torch.long)   #测试集每行对应的图片序号

    def autocast_ctx():
        return torch.autocast(device_type=device.type, dtype=amp_dtype,
                              enabled=amp_dtype is not None)

    # ---------- 图库 ----------
    img_ds = ImageListDataset(filenames, images_path, val_transform())
    img_loader = DataLoader(
        img_ds, batch_size=batch_size, shuffle=False,
        num_workers=workers, pin_memory=(device.type == "cuda"),
    )
    img_embs = []
    for images in img_loader:
        images = images.to(device, non_blocking=True)
        with autocast_ctx():
            img_embs.append(model.encode_image(images).float())
    img_embs = torch.cat(img_embs, dim=0)

    # ---------- 查询（该划分的全部 caption） ----------
    if ds.input_ids is not None:
        row_ids = [i for i, _ in sel]
        ids_all = ds.input_ids[row_ids]
        mask_all = ds.attention_mask[row_ids]
    else:
        enc = ds.tokenizer(
            [r["caption"] for _, r in sel], padding="max_length", truncation=True,
            max_length=ds.maxLen, return_tensors="pt",
        )
        ids_all, mask_all = enc["input_ids"], enc["attention_mask"]

    txt_embs = []
    for s in range(0, ids_all.shape[0], batch_size):
        ids = ids_all[s: s + batch_size].to(device, non_blocking=True)
        msk = mask_all[s: s + batch_size].to(device, non_blocking=True)
        with autocast_ctx():
            txt_embs.append(model.encode_text(ids, msk).float())
    txt_embs = torch.cat(txt_embs, dim=0)

    # 指标计算放 CPU：5000 张 gallery 时矩阵约 500MB，搬一趟比来回切设备省心
    sim = (txt_embs @ img_embs.T).cpu()
    gt = gt.to(sim.device)
    n_img = sim.shape[1]
    metrics = {"n_images": n_img, "n_captions": sim.shape[0]}
    for k in (1, 5, 10):
        if k > n_img:  # 候选池太小（比如 --limit-val）时跳过过大的 k
            continue
        metrics[f"T2I@{k}"] = recall_t2i(sim, gt, k)
        metrics[f"I2T@{k}"] = recall_i2t(sim, gt, k)
    if n_img >= 10:
        metrics["T2I-NDCG@10"] = ndcg_t2i(sim, gt, 10)
        metrics["I2T-NDCG@10"] = ndcg_i2t(sim, gt, 10)
    return metrics
