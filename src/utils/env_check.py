import torch
from pathlib import Path
import shutil
import os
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

def check_inputs(args):
    """开跑前把缺失的输入一次性列全。

    data/raw/ 与 data/annotations/ 里的大文件都在 .gitignore 中，
    换机器/上云时必须单独上传或下载，否则会在加载权重时抛一个很深的
    FileNotFoundError，看不出到底缺什么。
    """
    problems = []
    weights = Path(args.convnext_weights)
    if not weights.is_file():
        problems.append(
            f"缺少 ConvNeXt 权重: {weights}\n"
        )
    csv_path = Path(args.csv)
    if not csv_path.is_file():
        problems.append(f"缺少标注文件: {csv_path}")
    images = Path(args.images)
    if not images.is_dir():
        problems.append(f"缺少图片目录: {images}")
    elif not any(images.iterdir()):
        problems.append(f"图片目录是空的: {images}")
    if problems:
        raise SystemExit(
            "[输入检查失败]\n  - " + "\n  - ".join(problems)
            + "\n\ndata/raw/ 和 data/annotations/ 不入库，需要单独上传或下载。"
        )
    print(f"[data] 权重/标注/图片都在位: {weights.name}, {csv_path.name}, {images.name}/")
    
def resolve_workers(n: int) -> int:
    if n >= 0:
        return n
    if os.name == "nt":
        return 0
    return min(8, os.cpu_count() or 1)
