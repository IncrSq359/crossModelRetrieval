"""编码器推理后端：eager / torch.compile / TensorRT。

只替换 DualTowerModel 里的 convnext 与 bert 两个塔，对外接口不变。
TensorRT 需要额外安装 torch-tensorrt；缺失时 auto 回退到 eager
"""

import copy
import torch

QUANT_CFG = {"int8": "INT8_WEIGHT_ONLY_CFG", "fp8": "FP8_DEFAULT_CFG"}

def trt_input(min_shape, opt_shape, max_shape, dtype):
    """构造 torch_tensorrt.Input 的动态形状规格。"""
    import torch_tensorrt
    return torch_tensorrt.Input(min_shape=min_shape, opt_shape=opt_shape,
                                max_shape=max_shape, dtype=dtype)


def trt_compile(module, inputs):
    """编译TensorRT engine"""
    import torch_tensorrt
    return torch_tensorrt.compile(module, ir="dynamo", inputs=inputs,
                                  enabled_precisions={torch.float32, torch.bfloat16})

def disable_constant_fold():
    """摘掉 torch_tensorrt 的 constant_fold pass。

    它会求值 torch.ops.tensorrt.quantize_op，而该 op 依赖 ModelOpt 的 CUDA 扩展；
    本环境（py3.13 + CUDA13）没有预编译扩展，求值即崩。这个 pass 只是编译期优化，
    跳过它没有功能损失。
    """
    from torch_tensorrt.dynamo.lowering.passes import ATEN_POST_LOWERING_PASSES as A
    names = [getattr(p, "__name__", str(p)) for p in A.passes]
    if "constant_fold" in names:
        A.remove_pass_with_index(names.index("constant_fold"))


def trt_compile_quantized(module, inputs, calib, kind="int8"):
    """ModelOpt PTQ + TensorRT 编译。

    Args:
        calib: 校准批列表
        kind: int8 | fp8。
    """
    import modelopt.torch.quantization as mtq
    import torch_tensorrt
    from modelopt.torch.quantization.utils import export_torch_mode
    cfg = getattr(mtq, QUANT_CFG[kind], None)
    if cfg is None:
        raise RuntimeError(f"当前 modelopt 没有 {QUANT_CFG[kind]}")

    disable_constant_fold()

    def calibrate(m):
        m.eval()
        with torch.no_grad():
            for x in calib:
                m(x)
    with export_torch_mode():
        qmod = mtq.quantize(module, cfg, forward_loop=calibrate)
        prec = torch.int8 if kind == "int8" else torch.float8_e4m3fn
        return torch_tensorrt.compile(qmod, ir="dynamo", inputs=inputs,
                                      enabled_precisions={prec})


def build_backend(model, backend, seq_len=32, image_size=224, max_batch=64, trt_quant="none", calib=None):
    """就地替换两个塔的推理实现。

    Args:
        model: DualTowerModel。
        backend: auto | eager | compile | tensorrt。auto 有 TensorRT 就用，否则 eager。
        seq_len: 文本固定序列长度（训练即为 32，固定长度才适合 TensorRT）。
        image_size: 图像边长。
        max_batch: TensorRT 动态批上限。
    Returns:
        同一个 model 对象。
    """
    if backend == "eager":
        return model

    if backend == "tensorrt":
        opt = min(max_batch, 32)
        img_spec = trt_input(
            (1, 3, image_size, image_size), (opt, 3, image_size, image_size),
            (max_batch, 3, image_size, image_size), torch.float32)
        if trt_quant != "none":
            if not calib:
                raise RuntimeError("--trt-quant 需要校准数据")
            model.convnext = trt_compile_quantized(model.convnext, [img_spec],
                                                   calib, trt_quant)
        else:
            model.convnext = trt_compile(model.convnext, [img_spec])
        ids = trt_input((1, seq_len), (opt, seq_len),
                        (max_batch, seq_len), torch.int64)
        mask = trt_input((1, seq_len), (opt, seq_len),
                         (max_batch, seq_len), torch.int64)
        model.bert = trt_compile(model.bert, [ids, mask])
        return model

    raise ValueError(f"未知 backend: {backend}")


def quantize(model, inplace=True):
    """torchao int8 weight-only 量化

    只覆盖 nn.Linear，Conv2d 与词嵌入表保持 fp32
    Args:
        model: DualTowerModel
        inplace: True 就地修改，False 先深拷贝
    Returns:
        量化后的模型。
    """
    from torchao.quantization import Int8WeightOnlyConfig, quantize_

    target = model if inplace else copy.deepcopy(model)
    quantize_(target, Int8WeightOnlyConfig())
    return target
