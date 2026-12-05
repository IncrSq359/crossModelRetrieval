#!/usr/bin/env bash
# ============================================================================
# 在云平台（Linux）创建 / 修复本项目的 conda 环境。
#
#   bash scripts/setup_env.sh                    # 新建或更新（推荐）
#   FORCE_TORCH=1 bash scripts/setup_env.sh      # 环境已损坏：先彻底清 torch 再重装
#   CUDA_TAG=cu128 bash scripts/setup_env.sh     # 驱动只支持 CUDA 12.x 时
#   NO_TORCHAO=1 bash scripts/setup_env.sh       # 不做 int8 量化推理，跳过 torchao
#   ENV_NAME=cmr WITH_HNSW=1 bash scripts/setup_env.sh
#
# 为什么 torch / torchvision / torchao 要单独处理
# ----------------------------------------------------------------------------
# 1) RTX 50 系是 sm_120，必须用 cu128 / cu130 的 wheel，不能装 PyPI 默认版本。
# 2) torchao 强绑定 torch 版本。若让它自由解析依赖，pip 有可能把 torch 换成
#    它"认为"匹配的版本，同时引入 nvidia-nccl-* 之类的包 —— 直接破坏环境。
#    所以脚本先装 torch，再用 --no-deps 装 torchao，并**校验 torch 版本没被改**。
# 3) conda 和 pip 混装 torch 会把旧版 libtorch*.so / libnccl.so.2 留在
#    $CONDA_PREFIX/lib 里，被动态链接器优先加载，报：
#        undefined symbol: ncclGetPeerDeviceLeInfo
#    同理，conda 和 pip 共享 site-packages 下的 .py 文件，用 conda remove 清理
#    pip 装的 torch 会删坏它（报 torch has no attribute 'version'）。
#    → 本脚本结尾会把这两类问题都检测出来。
# ============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

ENV_NAME="${ENV_NAME:-cmr}"
CUDA_TAG="${CUDA_TAG:-cu130}"
TORCH_INDEX="https://download.pytorch.org/whl/${CUDA_TAG}"
WITH_HNSW="${WITH_HNSW:-0}"
FORCE_TORCH="${FORCE_TORCH:-0}"
if [ "${NO_TORCHAO:-0}" = "1" ]; then WITH_TORCHAO=0; else WITH_TORCHAO=1; fi

say()  { printf '\n==> %s\n' "$*"; }
ok()   { printf '    [ok]   %s\n' "$*"; }
warn() { printf '    [warn] %s\n' "$*"; }
die()  { printf '\n[错误] %s\n' "$*" >&2; exit 1; }

echo "==> 项目目录 : $ROOT"
echo "==> 环境名   : $ENV_NAME"
echo "==> torch 索引: $TORCH_INDEX"
echo "==> torchao  : $([ "$WITH_TORCHAO" = "1" ] && echo 启用 || echo 跳过)"
echo "==> 强制重装 torch: $FORCE_TORCH"

# ---------------------------------------------------------------------------
# 1. conda
# ---------------------------------------------------------------------------
if ! command -v conda >/dev/null 2>&1; then
  for p in "$HOME/miniconda3" "$HOME/anaconda3" "/opt/conda"; do
    if [ -f "$p/etc/profile.d/conda.sh" ]; then
      # shellcheck disable=SC1090
      . "$p/etc/profile.d/conda.sh"
      break
    fi
  done
fi
command -v conda >/dev/null 2>&1 || cat >&2 <<'EOF'

[错误] 找不到 conda。先装一个 Miniconda（不需要 root）：

  curl -fsSL -o /tmp/miniconda.sh \
    https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
  bash /tmp/miniconda.sh -b -p "$HOME/miniconda3"
  eval "$("$HOME/miniconda3/bin/conda" shell.bash hook)"
  "$HOME/miniconda3/bin/conda" init bash

然后再跑一次： bash scripts/setup_env.sh
EOF
command -v conda >/dev/null 2>&1 || exit 1
eval "$(conda shell.bash hook)"

# ---------------------------------------------------------------------------
# 2. 创建 / 更新环境
# ---------------------------------------------------------------------------
# 注意：这里不用 `... | grep -q` 的组合。set -o pipefail 下 grep -q 命中后立刻退出，
# 上游 awk 会收到 SIGPIPE，整条管道返回非 0 —— 会把"环境已存在"误判成"不存在"，
# 进而对已存在的环境再执行 conda env create 而失败。让 awk 读完所有输入再给退出码。
if conda env list 2>/dev/null \
   | awk -v n="$ENV_NAME" '$1==n{found=1} END{exit !found}'; then
  say "环境 $ENV_NAME 已存在，更新 python/pip（不加 --prune，避免误删已装的包）"
  conda env update -n "$ENV_NAME" -f environment.yml
else
  say "创建环境 $ENV_NAME"
  conda env create -n "$ENV_NAME" -f environment.yml
fi
conda activate "$ENV_NAME"

say "解释器信息"
python -V
pip -V
echo "    CONDA_PREFIX = $CONDA_PREFIX"
[ -n "${CONDA_PREFIX:-}" ] || die "conda activate 失败，CONDA_PREFIX 为空"

# ---------------------------------------------------------------------------
# 3. 清理残缺的 torch 安装（只在 FORCE_TORCH=1 时）
#    必须绕开 pip uninstall：dist-info 的 RECORD 已被弄乱，
#    pip 会删到不存在的文件然后抛 OSError: No such file or directory
# ---------------------------------------------------------------------------
clean_torch() {
  local sp
  sp="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
  [ -n "$sp" ] || die "拿不到 site-packages 路径"
  case "$sp" in
    "$CONDA_PREFIX"/lib/python*/site-packages) : ;;
    *) die "site-packages 路径异常，拒绝执行删除：$sp" ;;
  esac

  say "清理残缺的 torch 安装"
  echo "    site-packages = $sp"
  rm -rf "$sp"/torch "$sp"/torchgen "$sp"/functorch "$sp"/nvidia
  rm -rf "$sp"/torch-*.dist-info "$sp"/torchvision-*.dist-info "$sp"/torchao-*.dist-info
  # conda 侧共享库残留
  rm -f "$CONDA_PREFIX"/lib/libtorch*.so "$CONDA_PREFIX"/lib/libc10*.so \
        "$CONDA_PREFIX"/lib/libnccl.so* 2>/dev/null || true
  if ls -d "$sp"/torch* >/dev/null 2>&1; then
    die "$sp 下仍有 torch 残留，请手工检查"
  fi
  ok "残留已清除"
}

# ---------------------------------------------------------------------------
# 4. torch / torchvision
# ---------------------------------------------------------------------------
install_torch() {
  say "安装 torch / torchvision（$CUDA_TAG）"

  if [ "$FORCE_TORCH" = "1" ]; then
    clean_torch
    pip install --no-cache-dir --ignore-installed --no-deps \
      --index-url "$TORCH_INDEX" torch \
      || die "torch 安装失败（强制模式）"
  else
    if ! pip install --no-cache-dir --index-url "$TORCH_INDEX" torch; then
      die "torch 安装失败。
      若报 'No such file or directory: .../torch/lib/...' 或
      'torch has no attribute version'，说明环境里有残缺的 torch，
      用强制模式重跑：  FORCE_TORCH=1 bash scripts/setup_env.sh"
    fi
  fi

  pip install --no-cache-dir --index-url "$TORCH_INDEX" torchvision \
    || die "torchvision 安装失败"
  ok "torch $(python -c 'import torch;print(torch.__version__)')"
}

# ---------------------------------------------------------------------------
# 5. torchao（必须在 torch 之后，且不得改掉 torch 版本）
# ---------------------------------------------------------------------------
install_torchao() {
  if [ "$WITH_TORCHAO" != "1" ]; then
    warn "按 NO_TORCHAO=1 跳过 torchao"
    return 0
  fi
  say "安装 torchao"

  local before after
  before="$(python -c 'import torch;print(torch.__version__)')"

  # 先试 --no-deps：torchao 的运行期依赖基本只有 torch 本身，
  # 让它自由解析依赖反而可能把 torch / nvidia-nccl-* 换掉（这正是上次环境被毁的原因）
  if pip install --no-cache-dir --no-deps torchao >/dev/null 2>&1; then
    ok "torchao 已安装（--no-deps）"
  else
    warn "--no-deps 装不上，改用常规安装（会检查 torch 是否被换掉）"
    pip install --no-cache-dir torchao || die "torchao 安装失败"
  fi

  after="$(python -c 'import torch;print(torch.__version__)' 2>/dev/null || echo BROKEN)"
  if [ "$before" != "$after" ]; then
    die "装 torchao 之后 torch 从 $before 变成了 $after —— 版本被 pip 换掉了。
      恢复：
        pip uninstall -y torchao
        pip install --no-cache-dir --ignore-installed --no-deps \\
          --index-url $TORCH_INDEX torch
        pip install --no-cache-dir --no-deps torchao"
  fi
  ok "torch 版本未变动：$after"
}

# ---------------------------------------------------------------------------
# 6. 其余依赖
# ---------------------------------------------------------------------------
install_rest() {
  say "安装其余依赖（requirements-linux.txt）"
  pip install --no-cache-dir -r requirements-linux.txt
  ok "依赖装完"
}

# ---------------------------------------------------------------------------
# 7. 健康检查
# ---------------------------------------------------------------------------
health_check() {
  say "环境健康检查"
  _CHECK_TORCHAO="$WITH_TORCHAO" python - "$CONDA_PREFIX" <<'PY'
import os
import sys

prefix = sys.argv[1]
problems, warns = [], []

# ---------- 1) conda 侧共享库残留（会让旧 NCCL 抢先加载） ----------
libdir = os.path.join(prefix, "lib")
residue = []
if os.path.isdir(libdir):
    for fn in sorted(os.listdir(libdir)):
        if ".so" not in fn:
            continue
        if fn.startswith(("libtorch", "libc10", "libnccl", "libcudnn")):
            residue.append(fn)
if residue:
    problems.append(
        "$CONDA_PREFIX/lib 下存在 conda 侧的库，会被优先于 torch 自带的版本加载，\n"
        "           典型症状是 'undefined symbol: ncclGetPeerDeviceLeInfo'：\n           "
        + ", ".join(residue)
        + "\n           修复：  FORCE_TORCH=1 bash scripts/setup_env.sh"
    )
else:
    print("  [ok]   $CONDA_PREFIX/lib 无 libtorch/libnccl 残留")

# ---------- 2) torch 可导入且完整 ----------
try:
    import torch
except Exception as exc:  # noqa: BLE001
    print(f"  [FAIL] import torch 失败：{type(exc).__name__}: {exc}")
    print("         确认装的是 cu130 / cu128 的 wheel（RTX 50 系需要 sm_120 构建）")
    sys.exit(1)

ver = getattr(torch, "__version__", "MISSING")
cudart = getattr(getattr(torch, "version", None), "cuda", "MISSING")
if not hasattr(torch, "version"):
    problems.append(
        "torch.version 不可访问 —— 安装残缺（conda 与 pip 混装的典型症状）。\n"
        "           修复：  FORCE_TORCH=1 bash scripts/setup_env.sh"
    )
    print(f"  [FAIL] torch {ver} 可导入，但 torch.version 缺失")
else:
    print(f"  [ok]   torch {ver} | cuda runtime {cudart}")

# ---------- 3) GPU ----------
if not torch.cuda.is_available():
    problems.append(
        "torch.cuda.is_available() = False。确认驱动正常、装的是 CUDA 版 torch；\n"
        "           运行 nvidia-smi 看驱动版本，CUDA 13.x 需要较新的驱动"
    )
else:
    try:
        prop = torch.cuda.get_device_properties(0)
        cap = torch.cuda.get_device_capability(0)
        print(f"  [ok]   gpu {prop.name} {prop.total_memory / 2**30:.1f}GB "
              f"sm_{cap[0]}{cap[1]}")
        if cap[0] * 10 + cap[1] >= 120 and int(torch.__version__.split(".")[1]) < 7:
            warns.append("sm_120 的卡建议 torch >= 2.7")
    except Exception as exc:  # noqa: BLE001
        problems.append(f"读取 GPU 属性失败：{type(exc).__name__}: {exc}")

    try:
        print(f"  [ok]   nccl {'.'.join(map(str, torch.cuda.nccl.version()))}")
        print(f"  [ok]   bf16 supported {torch.cuda.is_bf16_supported()}")
    except Exception as exc:  # noqa: BLE001
        warns.append(f"读不到 nccl / bf16 信息：{type(exc).__name__}: {exc}"
                     "（单卡训练不影响）")

    # 真跑一次 kernel：架构不匹配的 wheel 能过 is_available()，
    # 但会在第一个算子处报 "no kernel image is available"
    try:
        a = torch.randn(512, 512, device="cuda")
        good = float((a @ a).sum()) != 0.0
        if good:
            print("  [ok]   cuda matmul")
        else:
            problems.append("CUDA matmul 返回 0，kernel 没有真正跑起来")
        import torch.nn.functional as F
        with torch.autocast("cuda", dtype=torch.bfloat16):
            F.layer_norm(a, (512,))
        print("  [ok]   autocast bf16")
    except Exception as exc:  # noqa: BLE001
        problems.append(f"GPU 算子探测失败：{type(exc).__name__}: {exc}")

# ---------- 4) 其余包 ----------
try:
    import transformers
    print(f"  [ok]   transformers {transformers.__version__}")
except Exception as exc:  # noqa: BLE001
    problems.append(f"transformers 导入失败：{type(exc).__name__}: {exc}")

try:
    import faiss
    print(f"  [ok]   faiss {getattr(faiss, '__version__', '?')}")
except ImportError:
    warns.append("faiss 未安装（只影响 HNSW 对比实验，训练不必需）")

# ---------- 5) torchao + 具体 API ----------
if os.environ.get("_CHECK_TORCHAO") == "1":
    try:
        import torchao
        tv = getattr(torchao, "__version__", "?")
        try:
            from torchao.quantization import (  # noqa: F401
                Int8WeightOnlyConfig, quantize_,
            )
            print(f"  [ok]   torchao {tv}（quantize_ / Int8WeightOnlyConfig 可用）")
        except Exception as exc:  # noqa: BLE001
            problems.append(
                f"torchao {tv} 已安装但 API 不匹配：{type(exc).__name__}: {exc}\n"
                f"           torch={ver}  torchao={tv}\n"
                "           torchao 强绑定 torch 版本，换一个匹配的版本：\n"
                "             pip index versions torchao\n"
                "             pip install --no-cache-dir --no-deps 'torchao==<匹配版本>'"
            )
    except ImportError:
        warns.append("torchao 未安装（eval.py 的 int8 量化会失败）")

# ---------- 汇总 ----------
print()
for m in warns:
    print(f"  [warn] {m}")
if problems:
    print()
    for m in problems:
        print(f"  [FAIL] {m}")
    sys.exit(1)
print("  全部检查通过")
PY
}

# ---------------------------------------------------------------------------
# 8. pip 依赖一致性
# ---------------------------------------------------------------------------
check_pip() {
  say "pip check（依赖一致性）"
  local out
  out="$(pip check 2>&1 || true)"
  # 用 [[ ]] 做子串匹配，避免 `... | grep -q` 在 pipefail 下因 SIGPIPE 误判
  if [ -z "$out" ] || [[ "$out" == *"No broken requirements"* ]]; then
    ok "无冲突"
  else
    printf '%s\n' "$out" | sed 's/^/    /'
    warn "存在版本冲突（见上）。若与 torchao 有关，改用 --no-deps 安装它"
  fi
}

# ---------------------------------------------------------------------------
# 9. 执行
# ---------------------------------------------------------------------------
install_torch
install_torchao
install_rest
check_pip

if health_check; then
  :
else
  cat <<'EOF'

[环境自检未通过]
上面 [FAIL] 开头的条目必须解决。最常见的两类：

  1) $CONDA_PREFIX/lib 下有 conda 侧的 libtorch*/libnccl*
     ->  FORCE_TORCH=1 bash scripts/setup_env.sh

  2) torch 安装残缺（缺 torch.version / 缺 torch/lib）
     ->  同上

实在修不动就直接重建（最省时间）：
  conda deactivate && conda env remove -n cmr -y
  bash scripts/setup_env.sh
EOF
  exit 1
fi

# ---------------------------------------------------------------------------
# 10. 可选：编译 C++ HNSW 扩展
# ---------------------------------------------------------------------------
if [ "$WITH_HNSW" = "1" ]; then
  say "编译 hnsw_cpp"
  if cmake -S . -B build -DPython3_EXECUTABLE="$(command -v python)" \
       && cmake --build build -j "$(nproc 2>/dev/null || echo 4)"; then
    ok "生成 src/ANN/hnsw_cpp*.so"
  else
    warn "hnsw_cpp 编译失败；训练双塔不需要它，可稍后再处理"
  fi
fi

cat <<EOF

============================================================
完成。后续步骤：

  conda activate $ENV_NAME
  bash scripts/train.sh smoke      # 1 分钟验证训练链路
  bash scripts/train.sh            # 正式训练（Linux 默认 cloud-5090 预设）

跑之前确认这些文件在位（数据不入库，需要自己上传）：
  data/annotations/captions_flickr30k.csv
  data/annotations/captions_train2017.csv / captions_val2017.csv
  data/raw/flickr30k/flickr30k-images/
  data/COCO2017/train2017/  data/COCO2017/val2017/
  data/raw/convnext_tiny_1k_224_ema.pth

BERT 权重优先从本地目录读，不联网：
  data/raw/bert-base-uncased/          （用 python -m src.utils.hf_local export 导出）
  没准备时会退回本机 HF 缓存，再退回联网。

以后环境出问题，先跑这一条定位：
  bash scripts/setup_env.sh       # 已存在的环境只会走"检查 + 补装"路径
============================================================
EOF
