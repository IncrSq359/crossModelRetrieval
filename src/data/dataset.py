import csv
import os
import random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from torchcodec.decoders import decode_jpeg
import torch
from torch import nn
from torch.utils.data import Dataset, Sampler
from torchvision.transforms import v2 as transforms
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class CreateDataset(Dataset):
    def __init__(self, csv_path, images_path, transform, tokenizer, maxLen=32, pretokenize=False):
        """
        Args:
            csv_path: 标注 CSV 路径。
            images_path: 图片目录。
            transform: 图像预处理流水线。
            tokenizer: BertTokenizer。
            maxLen: token 序列长度。
            pretokenize: True 时在构造阶段一次性把全部 caption 编码成张量。
                COCO train2017 有 59 万条 caption，预编码约 300MB，但能省掉
                每个 epoch 在 worker 里重复 tokenize 的开销。
        """
        self.transform = transform
        self.tokenizer = tokenizer
        self.maxLen = maxLen
        self.images_path = Path(images_path)
        self.rows = []
        self.size = 0
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.rows.append(row)
                self.size += 1
        self.input_ids = None
        self.attention_mask = None
        if pretokenize:
            self._pretokenize()

    def _pretokenize(self, chunk=8192):
        """预编码全部 caption"""
        if not self.rows:
            return
        ids, masks = [], []
        for start in range(0, len(self.rows), chunk):
            texts = [r["caption"] for r in self.rows[start:start+chunk]]
            enc = self.tokenizer(
                texts,
                padding="max_length",
                truncation=True,
                max_length=self.maxLen,
                return_tensors="pt",
            )
            ids.append(enc["input_ids"])
            masks.append(enc["attention_mask"])
        self.input_ids = torch.cat(ids, dim=0)
        self.attention_mask = torch.cat(masks, dim=0)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image_path = self.images_path/row["filename"]
        image = decode_jpeg(image_path, mode="RGB", device="cuda")
        image = self.transform(image)
        if self.input_ids is not None:
            return image, self.input_ids[index], self.attention_mask[index], str(image_path)
        encoded = self.tokenizer(
            row["caption"],
            padding="max_length",
            truncation=True,
            max_length=self.maxLen,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"][0]
        attention_mask = encoded["attention_mask"][0]
        return image, input_ids, attention_mask, str(image_path)


class ImageListDataset(Dataset):
    """只读图片的轻量数据集：评估/提特征时用，不做 tokenize。

    Args:
        filenames: 图片文件名列表。
        images_dir: 图片所在目录。
        transform: 预处理流水线（评估时应使用确定性的 get_image_transform）。
    """

    def __init__(self, filenames, images_dir, transform):
        self.filenames = list(filenames)
        self.images_dir = Path(images_dir)
        self.transform = transform

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        path = self.images_dir/self.filenames[idx]
        image = decode_jpeg(path, mode="RGB", device="cpu")
        return self.transform(image)


@torch.no_grad()
def load_Image_List(root, names, transform, device, thread=4):
    img_paths = [root/name for name in names]
    if thread <= 1 or len(img_paths) <= 1:
        imgs = decode_jpeg(img_paths, mode="RGB", device=device)
        if isinstance(imgs, torch.Tensor):
            imgs = [imgs]
    else:
        size = (len(img_paths)+thread-1)//thread
        chunks = [img_paths[i:i+size]for i in range(0, len(img_paths), size)]
        with ThreadPoolExecutor(len(chunks)) as ex:
            outs = list(ex.map(lambda c: decode_jpeg(
                c, mode="RGB", device=device), chunks))
        imgs = [img for o in outs for img in o]
    trans1 = transforms.Compose([transforms.Resize(256),
                                 transforms.CenterCrop(224)])
    sta = torch.stack([trans1(img) for img in imgs])
    sta = sta.float().div_(255.0)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (sta-mean.to(sta.device))/std.to(sta.device)


class BatchSampler(Sampler):
    """每个 batch 内图片不重复的批采样器

        这个采样器保证一个 batch 里每张图最多出现一次\n
        防止一个batch内出现同一张图的多条 caption

    """

    def __init__(self, rows, batch_size, seed=0, dropLast=False, passes=1):
        """
        Args:
            rows: [dataset].rows，每项含 "filename"
            batch_size: 每个 batch 的图片数
            seed: 随机种子
            dropLast: 是否丢掉最后一个不足 batch_size 的batch
            passes: 每个 epoch 遍历几遍 caption
        """
        groups = {}
        for idx, row in enumerate(rows):
            groups.setdefault(row["filename"], []).append(idx)
        self.groups = list(groups.values())
        self.batch_size = batch_size
        self.seed = seed
        self.dropLast = dropLast
        self.passes = max(1, int(passes))
        self.epoch = 0

    def set_epoch(self, epoch):
        """每个 epoch 换一次洗牌，结果由 (seed, epoch) 唯一确定。"""
        self.epoch = epoch

    # 兼容旧名字
    setEpoch = set_epoch

    def __len__(self):
        # 注意必须乘 passes：它决定 batches_per_epoch，进而决定 warmup 步数和
        # cosine 周期。漏乘会让 LR 调度提前衰减完，后面几遍在极低 lr 下白跑。
        if self.dropLast:
            perPass = len(self.groups)//self.batch_size
        else:
            perPass = (len(self.groups)+self.batch_size-1)//self.batch_size
        return self.passes*perPass

    def __iter__(self):
        randGen = random.Random(self.seed+self.epoch)
        # 每张图的 caption 各生成一个随机排列，第 i 遍取排列里的第 i 条
        perms = [randGen.sample(group, len(group)) for group in self.groups]
        for i in range(self.passes):
            order = list(range(len(self.groups)))
            randGen.shuffle(order)
            batch = []
            for j in order:
                group = perms[j]
                batch.append(group[i % len(group)])
                if len(batch) == self.batch_size:
                    yield batch
                    batch = []
            if batch and not self.dropLast:
                yield batch


def train_transform(scale_min=0.6, flipP=0.5):
    """构建训练用的随机增广流水线

        随机裁剪缩放 + 水平翻转
        不做颜色抖动——颜色在图文检索里本身是有效线索

    Returns:
        torchvision.transforms.Compose 流水线
    """
    return transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(scale_min, 1.0)),
        transforms.RandomHorizontalFlip(flipP),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])


def val_transform():
    """构建标准的图像预处理流水线。

    依次执行：缩放到短边256 → 中心裁剪224×224 → 转成张量 →
    按 ImageNet 的均值/标准差做归一化。归一化后的数据分布
    与 Convnext 训练时一致。

    Returns:
        torchvision.transforms.Compose 流水线；调用时传入 PIL 图像即可得到张量。
    """
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return transform


def make_one_caption_batches(dataset, batch_size, seed):
    rng = random.Random(seed)
    groups = {}
    for idx, row in enumerate(dataset.rows):
        groups.setdefault(row["filename"], []).append(idx)
    chosen = [rng.choice(indices) for indices in groups.values()]
    rng.shuffle(chosen)
    batches = []
    for start in range(0, len(chosen), batch_size):
        batch = chosen[start:start+batch_size]
        if len(batch) == batch_size:
            batches.append(batch)
    return batches


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_PATH = os.path.join(PROJECT_ROOT, "output",
                        "features", "image_features.pth")
TXT_PATH = os.path.join(PROJECT_ROOT, "output",
                        "features", "text_features_v2.pth")


def load_data(img_path=IMG_PATH, txt_path=TXT_PATH):
    """加载缓存特征，并建好训练 / 评估要用的索引。

    Args:
        img_path: 图像特征文件路径。
        txt_path: 文本特征文件路径。
    Returns:
        字典，键为：
            img_feat: 图像特征 [31014, 768]。
            txt_feat: 文本特征 [155070, 1536]（masked mean 与 CLS 拼接）。
            caption_rows_of: 图像行号 -> 该图 5 条 caption 的行号列表。
            train_img_rows: 训练集图像行号列表（29000 个）。
            val_img_rows: 验证集图像行号列表（1014 个）。
    """
    img_data = torch.load(img_path, map_location="cpu")
    txt_data = torch.load(txt_path, map_location="cpu")

    # 文件名 -> 图像特征行号
    img_index = {fn: i for i, fn in enumerate(img_data["filenames"])}

    # 图像行号 -> 该图 5 条 caption 的行号
    caption_rows_of = {}
    for txt_row, fn in enumerate(txt_data["filenames"]):
        img_row = img_index[fn]  # 这条 caption 属于哪张图
        caption_rows_of.setdefault(img_row, []).append(txt_row)

    splits = img_data["splits"]
    train_img_rows = [i for i, s in enumerate(splits) if s == "train"]
    val_img_rows = [i for i, s in enumerate(splits) if s == "val"]

    txt_mean = txt_data["mean"]
    txt_cls = txt_data["cls"]
    txt_filenames = txt_data["filenames"]
    if txt_mean.shape[0] != len(txt_filenames) or txt_cls.shape[0] != len(
        txt_filenames
    ):
        raise ValueError(
            "Text feature rows must match caption metadata: "
            f"mean={txt_mean.shape[0]}, cls={txt_cls.shape[0]}, "
            f"filenames={len(txt_filenames)}"
        )
    if txt_mean.shape != txt_cls.shape:
        raise ValueError(
            f"Mean and CLS feature shapes must match, got "
            f"{tuple(txt_mean.shape)} and {tuple(txt_cls.shape)}"
        )
    txt_feat = torch.cat((txt_mean, txt_cls), dim=1)

    return {
        "img_feat": img_data["features"],
        "txt_feat": txt_feat,
        "caption_rows_of": caption_rows_of,
        "train_img_rows": train_img_rows,
        "val_img_rows": val_img_rows,
    }


def load_projection(path: str):
    """加载训练好的投影层权重。

    Args:
        path: projection_flickr30k.pth 的路径。

    Returns:
        (proj_img, proj_txt)：两个载入了权重的 nn.Linear。
    """
    ckpt = torch.load(path, map_location="cpu")

    proj_img = nn.Linear(
        ckpt["proj_img"]["weight"].shape[1], ckpt["embed_dim"])
    proj_txt = nn.Linear(
        ckpt["proj_txt"]["weight"].shape[1], ckpt["embed_dim"])

    proj_img.load_state_dict(ckpt["proj_img"])
    proj_txt.load_state_dict(ckpt["proj_txt"])

    return proj_img, proj_txt
