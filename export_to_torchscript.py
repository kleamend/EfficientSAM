"""
EfficientSAM TorchScript 模型导出脚本

功能概述：
    将训练好的 EfficientSAM PyTorch 模型序列化为 TorchScript 格式（.pt）。
    TorchScript 是一种可序列化的 PyTorch 模型表示方式，可以在没有
    Python 依赖的环境（如 C++ 部署、移动端）下加载并执行。

依赖：
    - torch.jit.script：把 Python 定义的 nn.Module 编译为 TorchScript。
    - zipfile：用于解压 >100MB 的权重压缩包。
"""

import torch                                     # PyTorch 深度学习框架
# 导入不同尺寸 EfficientSAM 模型的构建函数
from efficient_sam.build_efficient_sam import build_efficient_sam_vitt, build_efficient_sam_vits
# from squeeze_sam.build_squeeze_sam import build_squeeze_sam
import zipfile                                   # 用于解压模型权重 zip 包
import os                                        # 操作系统接口（本脚本未直接使用，但为通用导入）

# ── Efficient SAM (VIT-tiny) ─────────────────────────────────────────────
# VIT-tiny 权重文件较小（<100MB），可以直接读取
# torch.jit.script 把 nn.Module 转换为 TorchScript 形式，再保存为 .pt 文件
torch.jit.save(torch.jit.script(build_efficient_sam_vitt()), "torchscripted_model/efficient_sam_vitt_torchscript.pt")

# ── Efficient SAM (VIT-small) ────────────────────────────────────────────
# 由于 VIT-small 权重文件 >100MB，仓库中以 zip 格式存储
# 这里先解压得到 efficient_sam_vits.pt
with zipfile.ZipFile("weights/efficient_sam_vits.pt.zip", 'r') as zip_ref:
    zip_ref.extractall("weights")
# 同样转为 TorchScript 形式并保存
torch.jit.save(torch.jit.script(build_efficient_sam_vits()), "torchscripted_model/efficient_sam_vits_torchscript.pt")

# ── Squeeze SAM (UNET) ──────────────────────────────────────────────────
# SqueezeSAM 是基于 UNet 的轻量级分割模型，目前已被注释掉
# torch.jit.save(torch.jit.script(build_squeeze_sam()), "torchscripted_model/squeeze_sam_torchscript.pt")
