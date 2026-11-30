"""HuggingFace 资源的本地优先加载（避免每次训练都碰网络）。

优先顺序（找到即用，不会继续往下走）：
  1. 显式指定的本地目录（--hf-local-dir）
  2. 项目默认目录  data/raw/bert-base-uncased/
  3. 本机 HF 缓存  local_files_only=True（绝不联网）
  4. 联网下载（仅在前三步都失败时尝试，失败则给出补救命令）

在**能联网的机器**上导出一次，然后把整个目录传到云端，之后云端完全离线：
    python -m src.utils.hf_local export
    # 产出 data/raw/bert-base-uncased/，含 config.json / model.safetensors /
    # tokenizer.json / vocab.txt / tokenizer_config.json
"""

from __future__ import annotations

import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCAL_DIR = PROJECT_ROOT / "data" / "raw" / "bert-base-uncased"

HF_NAME = "bert-base-uncased"

# fast tokenizer 只需要 tokenizer.json；vocab.txt 给 slow 版本兜底
TOKENIZER_FILES = ("tokenizer.json",)
TOKENIZER_OPTIONAL = ("vocab.txt", "tokenizer_config.json", "special_tokens_map.json")
WEIGHT_FILES = ("config.json", "model.safetensors")


def _has(path: Path, names) -> bool:
    return all((path / n).is_file() for n in names)


def _resolve_dir(explicit, needs) -> Path | None:
    """在「显式目录 → 项目默认目录」里找第一个满足条件且文件齐全的。"""
    for cand in (explicit, DEFAULT_LOCAL_DIR):
        if not cand:
            continue
        p = Path(cand)
        if _has(p, needs):
            return p
    return None


def resolve_tokenizer_dir(explicit=None) -> Path | None:
    return _resolve_dir(explicit, TOKENIZER_FILES)


def resolve_weights_dir(explicit=None) -> Path | None:
    return _resolve_dir(explicit, WEIGHT_FILES)


def _offline_hint(name: str) -> str:
    return (
        f"\n[离线加载 {name} 失败]\n"
        "按下面任一方式处理：\n"
        "  1) 在能联网的机器上导出成本地目录，再把目录传到这台机器：\n"
        "         python -m src.utils.hf_local export\n"
        f"     然后把 data/raw/bert-base-uncased/ 放到项目的同一位置，\n"
        f"     或训练时指定： --hf-local-dir /path/to/bert-base-uncased\n"
        "  2) 直接用本机 HF 缓存（先在有网时下载过一次）：\n"
        f"         huggingface-cli download {name}\n"
        "  3) 用国内镜像联网下载：\n"
        "         export HF_ENDPOINT=https://hf-mirror.com\n"
    )


def load_tokenizer(local_dir=None, name: str = HF_NAME, use_fast: bool = True):
    """加载 tokenizer，本地优先。"""
    from transformers import AutoTokenizer

    d = resolve_tokenizer_dir(local_dir)
    if d is not None:
        print(f"[hf] tokenizer <- 本地目录 {d}")
        return AutoTokenizer.from_pretrained(str(d), use_fast=use_fast)

    try:
        tok = AutoTokenizer.from_pretrained(name, use_fast=use_fast,
                                            local_files_only=True)
        print(f"[hf] tokenizer <- 本机 HF 缓存（离线）")
        return tok
    except Exception:
        pass

    try:
        tok = AutoTokenizer.from_pretrained(name, use_fast=use_fast)
        print(f"[hf] tokenizer <- 在线下载")
        return tok
    except Exception as exc:  # noqa: BLE001 - 网络/鉴权/磁盘都归这里
        raise SystemExit(f"{type(exc).__name__}: {exc}" + _offline_hint(name)) from exc


def load_pretrained_model(local_dir=None, name: str = HF_NAME):
    """返回已加载的 BertModel，本地优先。"""
    from transformers import BertModel

    d = resolve_weights_dir(local_dir)
    if d is not None:
        print(f"[hf] {name} 权重 <- 本地目录 {d}")
        return BertModel.from_pretrained(str(d))

    try:
        m = BertModel.from_pretrained(name, local_files_only=True)
        print(f"[hf] {name} 权重 <- 本机 HF 缓存（离线）")
        return m
    except Exception:
        pass

    try:
        m = BertModel.from_pretrained(name)
        print(f"[hf] {name} 权重 <- 在线下载")
        return m
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"{type(exc).__name__}: {exc}" + _offline_hint(name)) from exc


def export(out_dir=None, name: str = HF_NAME) -> Path:
    """把本机 HF 缓存里的 tokenizer + 权重复制成一个自包含目录。"""
    from transformers.utils import cached_file

    out = Path(out_dir or DEFAULT_LOCAL_DIR)
    try:
        out.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise SystemExit(
            f"[export] 无法创建 {out}：{exc}\n"
            "        换个可写位置，或手工复制（在能联网的机器上）：\n"
            f"            python -m src.utils.hf_local export --out ./bert-base-uncased\n"
            "        然后把这个目录传到云端，训练时指定 --hf-local-dir。"
        ) from exc
    print(f"[export] {name} -> {out}")

    names = list(WEIGHT_FILES) + list(TOKENIZER_FILES) + list(TOKENIZER_OPTIONAL)
    total = 0
    for fname in names:
        dst = out / fname
        if dst.is_file():
            print(f"  已存在 {fname}  ({dst.stat().st_size/1e6:.1f} MB)")
            total += dst.stat().st_size
            continue
        try:
            src = cached_file(name, fname, local_files_only=True)
        except Exception:
            print(f"  跳过   {fname}（缓存里没有，通常不影响）")
            continue
        shutil.copy2(src, dst)
        total += dst.stat().st_size
        print(f"  复制   {fname}  ({dst.stat().st_size/1e6:.1f} MB)")

    need = [n for n in list(WEIGHT_FILES) + list(TOKENIZER_FILES)
            if not (out / n).is_file()]
    if need:
        raise SystemExit(
            f"[export] 不完整，缺少 {need}\n"
            f"        先在能联网的机器上跑一次：huggingface-cli download {name}"
        )
    print(f"[export] 完成，共 {total/1e6:.1f} MB。把整个目录传到云端即可完全离线。")
    return out


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="HuggingFace 资源本地化")
    p.add_argument("action", choices=["export", "check"])
    p.add_argument("--out", default="")
    p.add_argument("--name", default=HF_NAME)
    a = p.parse_args()

    if a.action == "export":
        export(a.out or None, a.name)
    else:
        for label, r in (("tokenizer", resolve_tokenizer_dir(a.out or None)),
                         ("weights", resolve_weights_dir(a.out or None))):
            print(f"{label}: {r if r else '未找到本地目录（会回退到缓存/网络）'}")
