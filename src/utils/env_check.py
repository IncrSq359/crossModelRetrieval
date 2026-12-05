import torch
from pathlib import Path
import shutil
import os
import warnings
import importlib.util
def describe_env(device):
    """打印并校验运行环境；显卡/显存/磁盘有问题时给出能直接照做的提示。"""
    print(f"[env] torch {torch.__version__} cuda {torch.version.cuda}")
    print(f"[env] device={device}")
    if device.type != "cuda":
        print("[env][warn] 没检测到 CUDA，将在 CPU 上训练")
        return
    props = torch.cuda.get_device_properties(0)
    cap = torch.cuda.get_device_capability(0)
    print(f"[env] gpu={props.name} {props.total_memory / 2**30:.1f}GB sm_{cap[0]}{cap[1]}")
    try:
        probe = torch.randn(128, 128, device=device)
        (probe @ probe).sum().item()
    except RuntimeError as exc:
        raise SystemExit(
            f"CUDA kernel 启动失败：{exc}\n"
        )
        
def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def check_disk(path: Path, need_gb: float = 6.0):
    """checkpoint 约 0.8GB/份（model+optimizer），空间不够时提前告警。"""
    try:
        free_gb = shutil.disk_usage(path).free / 2**30
    except OSError:
        return
    print(f"[env] {path} 可用空间 {free_gb:.1f}GB")
    if free_gb < need_gb:
        print(f"[env][warn] 可用空间不足 {need_gb}GB，checkpoint 可能写不下")
        
def pick_amp(choice: str, device: torch.device):
    """返回 autocast 的 dtype；None 表示关闭混合精度。"""
    if choice == "none" or device.type != "cuda":
        return None
    if choice == "auto":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return {"bf16": torch.bfloat16, "fp16": torch.float16}[choice]

def autocast_ctx(device: torch.device, amp_dtype):
    """统一的 autocast 上下文；amp_dtype=None 时相当于空操作。"""
    return torch.autocast(device_type=device.type, dtype=amp_dtype,
                          enabled=amp_dtype is not None)


def check_inputs(args):
    """开跑前把缺失的输入一次性列全，并给出可直接照做的补救命令。

    data/ 下的大文件都在 .gitignore 里，换机器 / 上云时必须单独准备。
    不预检的话，会在加载权重或第一个 batch 才抛一个很深的 FileNotFoundError。
    """
    problems = []

    weights = Path(args.convnext_weights)
    if not weights.is_file():
        problems.append(
            f"缺少 ConvNeXt 权重: {weights}\n"
        )

    for label, csv_path in (
        ("训练集标注", args.train_csv),
        ("COCO val 标注", args.val_coco_csv),
        ("Flickr30k 标注", args.val_flickr_csv),
    ):
        p = Path(csv_path)
        if not p.is_file():
            extra = ""
            if "2017" in p.name:
                extra = f"\n     可由 JSON 生成：python -m src.data.prepare_COCO"
            problems.append(f"缺少{label}: {p}{extra}")

    for label, img_dir in (
        ("COCO 训练集图片", args.train_images),
        ("COCO val 图片", args.val_coco_images),
        ("Flickr30k 图片", args.val_flickr_images),
    ):
        d = Path(img_dir)
        if not d.is_dir():
            problems.append(f"缺少{label}目录: {d}")
        elif not any(d.iterdir()):
            problems.append(f"{label}目录是空的: {d}")

    if problems:
        raise SystemExit(
            "[输入检查失败]\n  - " + "\n  - ".join(problems)
            + "\n\ndata/ 下的大文件不入库，需要单独上传或下载。"
        )
    print("[data] 权重 / 标注 / 图片都在位")


def resolve_workers(n: int) -> int:
    if n >= 0:
        return n
    if os.name == "nt":
        return 0
    return min(8, os.cpu_count() or 1)

def check_backend(backend,torch_quant):
    if backend !="auto":
        if backend == "tensorrt" and torch_quant:
            print("[warn] torchao 量化与 TensorRT 不兼容，本次改用 eager")
            backend = "eager"
        return backend
    try:
        import torch_tensorrt
        if torch_quant is False:
            backend = "tensorrt"
        else:
            print("[warn] torchao 量化与 TensorRT 不兼容，本次改用 eager")
            backend = "eager"
    except:
        warnings.warn("未检测到 torch_tensorrt")
        backend = "eager"
    return backend