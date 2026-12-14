# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
EfficientSAM 模型构建器模块

功能概述：
    提供两种预设的 EfficientSAM 模型构建函数：
        - build_efficient_sam_vitt: ViT-Tiny 编码器
        - build_efficient_sam_vits: ViT-Small 编码器
    二者只在图像编码器的 patch_embed_dim 和 num_heads 上有区别，
    解码器部分完全相同。
"""

# 从 efficient_sam 模块中导入通用构建函数
from .efficient_sam import build_efficient_sam

def build_efficient_sam_vitt():
    """
    构建 EfficientSAM-Ti（基于 ViT-Tiny）模型。

    返回:
      一个已经设置为 eval() 模式的 EfficientSam 实例
    """
    return build_efficient_sam(
        encoder_patch_embed_dim=192,    # patch 嵌入维度（ViT-Tiny 较小）
        encoder_num_heads=3,            # 注意力头数（192/3=64 维/头）
        checkpoint="weights/efficient_sam_vitt.pt",   # 预训练权重路径
    ).eval()                            # 切换为评估模式（禁用 dropout 等）()


def build_efficient_sam_vits():
    """
    构建 EfficientSAM-S（基于 ViT-Small）模型。

    返回:
      一个已经设置为 eval() 模式的 EfficientSam 实例
    """
    return build_efficient_sam(
        encoder_patch_embed_dim=384,    # patch 嵌入维度（ViT-Small 较大）
        encoder_num_heads=6,            # 注意力头数（384/6=64 维/头）
        checkpoint="weights/efficient_sam_vits.pt",   # 预训练权重路径
    ).eval()
