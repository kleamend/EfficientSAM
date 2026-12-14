# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

"""
efficient_sam 包初始化模块

功能概述：
    包级入口，从子模块 build_efficient_sam 中导出常用的模型构建函数，
    使得用户可以通过 `from efficient_sam import build_efficient_sam_vitt`
    这种简洁方式直接拿到模型构建器，而无需关心其所在的子模块。

对外暴露的接口：
    - build_efficient_sam_vitt: 构建以 ViT-Tiny 为骨干网络的轻量级 EfficientSAM
    - build_efficient_sam_vits: 构建以 ViT-Small 为骨干网络的高精度 EfficientSAM
"""

# 从 build_efficient_sam 子模块导入模型构建函数并对外暴露
from .build_efficient_sam import (
    build_efficient_sam_vitt,   # ViT-Tiny 版本，速度更快
    build_efficient_sam_vits,   # ViT-Small 版本，精度更高
)
