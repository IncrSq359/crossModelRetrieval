import csv
import os
import random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from torchcodec.decoders import decode_jpeg
import torch
from torch import nn
from torch.utils.data import Dataset, Sampler
from torchvision.transforms import v2 as transforms
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# JPEG 的文件头是 FF D8 FF；PNG 是 89 50 4E 47（"<0x89>PNG"）
_JPEG_MAGIC = b"\xff\xd8"


def decode_image_rgb(path):
    """把图片解码成 uint8 [C, H, W]（RGB），兼容「扩展名是 .jpg 但内容不是 JPEG」的文件。

    这里按文件头两字节分派：JPEG 走 torchcodec，其余走 Pillow
    非 JPEG 占比通常在 1% 以下，fallback 的开销可以忽略

    返回张量 [C, H, W]
    """
    with open(path, "rb") as f:
        head = f.read(2)
    if head == _JPEG_MAGIC:
        return decode_jpeg(path, mode="RGB", device="cpu")
    with Image.open(path) as im:              # PNG / GIF / BMP / WEBP 都走这里
        arr = np.array(im.convert("RGB"))     # [H, W, C]
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()   # -> [C, H, W]


def _decode_batch(paths, device):
    """批量解码；若这一批里混进了非 JPEG 文件，退化为逐张解码再搬设备。"""
    try:
        imgs = decode_jpeg(paths, mode="RGB", device=device)
        return [imgs] if isinstance(imgs, torch.Tensor) else list(imgs)
    except RuntimeError:
        return [decode_image_rgb(p).to(device) for p in paths]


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
        # CPU 解码：worker 子进程里没有 CUDA 上下文；且要兼容「.jpg 扩展名 + 非 JPEG 内容」
        image = decode_image_rgb(image_path)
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
        image = decode_image_rgb(path)
        return self.transform(image)


@torch.no_grad()
def load_Image_List(root, names, transform, device, thread=4):
    img_paths = [root/name for name in names]
    if thread <= 1 or len(img_paths) <= 1:
        imgs = _decode_batch(img_paths, device)
    else:
        size = (len(img_paths)+thread-1)//thread
        chunks = [img_paths[i:i+size]for i in range(0, len(img_paths), size)]
        with ThreadPoolExecutor(len(chunks)) as ex:
            outs = list(ex.map(lambda c: _decode_batch(c, device), chunks))
        imgs = [img for o in outs for img in o]
    trans1 = transforms.Compose([transforms.Resize(256),
                                 transforms.CenterCrop(224)])
    sta = torch.stack([trans1(img) for img in imgs])
    sta = sta.float().div_(255.0)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (sta-mean.to(sta.device))/std.to(sta.device)

def read_rows(csv_path):
    """读标注 CSV，返回每行一个 dict。"""
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))
    
def gallery_filenames(rows, limit=0):
    """按出现顺序去重得到图库图片清单；limit=0 表示全量。"""
    names = list(dict.fromkeys(r["filename"] for r in rows))
    return names[:limit] if limit else names

def sample_query_rows(rows, n, filenames, seed=0):
    """从图库内的行里抽样 n 条 caption 作查询

    Args:
        rows: read_rows 的返回值
        n: 抽样条数；0 表示全部
        filenames: 图库图片名，用于筛掉不在图库里的行
        seed: 抽样种子
    """
    keep = set(filenames)
    cand = [r for r in rows if r["filename"] in keep]
    if 0 < n < len(cand):
        return random.Random(seed).sample(cand, n)
    return cand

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
