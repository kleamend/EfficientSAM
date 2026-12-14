# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
EfficientSAM 图像编码器模块

功能概述：
    实现基于 Vision Transformer (ViT) 的图像编码器：
        - PatchEmbed: 用卷积把图片切分为 patch 并做线性嵌入
        - Attention:  多头自注意力
        - Mlp:        Transformer 中的 MLP 块
        - Block:      Transformer 基本块（自注意力 + MLP + 残差 + LayerNorm）
        - LayerNorm2d: 2D 特征图上的 LayerNorm
        - ImageEncoderViT: 完整的 ViT 图像编码器（patch 嵌入 + 多层 Block + neck）
"""

import math
from typing import List, Optional, Tuple, Type

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── 2D 特征图上的 LayerNorm ─────────────────────────────────────────────
class LayerNorm2d(nn.Module):
    """
    对 (B, C, H, W) 形状的特征图按通道做 LayerNorm。
    等价于 nn.GroupNorm(num_groups=1, num_channels=C)。
    """
    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        # 可学习的缩放（gamma）和偏移（beta）
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        # 数值稳定项
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 沿通道维度求均值和方差（keepdim 保留维度便于广播）
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        # 标准化
        x = (x - u) / torch.sqrt(s + self.eps)
        # 应用可学习的缩放和偏移
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x


# ── Patch 嵌入 ──────────────────────────────────────────────────────────
class PatchEmbed(nn.Module):
    """
    把 2D 图片切分为不重叠的 patch 并做线性嵌入。
    实现方式：使用 kernel=stride=patch_size 的 2D 卷积。
    """

    def __init__(
        self,
        img_size,
        patch_size,
        in_chans,
        embed_dim,
    ):
        super().__init__()
        # 用一个大卷积核一次完成"切分+线性投影"
        self.proj = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=(patch_size, patch_size),
            stride=(patch_size, patch_size),
            bias=True,
        )

    def forward(self, x):
        B, C, H, W = x.shape
        # 卷积后输出形状为 (B, embed_dim, H/p, W/p)
        x = self.proj(x)
        return x


# ── 多头自注意力 ──────────────────────────────────────────────────────
class Attention(nn.Module):
    """
    标准的多头自注意力实现（qkv 合并为一个 Linear）。
    """
    def __init__(
        self,
        dim,
        num_heads,
        qkv_bias,
        qk_scale=None,
    ):
        super().__init__()
        self.num_heads = num_heads
        # 每个注意力头的通道数
        head_dim = dim // num_heads
        # 注意力分数的缩放系数（默认 1/sqrt(head_dim)）
        self.scale = qk_scale or head_dim**-0.5
        # qkv 合并投影
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        # 输出投影
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        # 一次性计算 qkv，再拆分为多头：(B, 3, num_heads, N, head_dim)
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        # 分别取出 q、k、v
        q, k, v = (
            qkv[0],
            qkv[1],
            qkv[2],
        )
        # 注意力分数：Q @ K^T / sqrt(d)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        # 沿最后一维做 softmax 得到注意力权重
        attn = attn.softmax(dim=-1)
        # 注意力加权求和
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        # 输出投影
        x = self.proj(x)
        return x


# ── Transformer 中的 MLP ───────────────────────────────────────────────
class Mlp(nn.Module):
    """
    Transformer Block 中使用的两层 MLP：Linear -> Act -> Linear。
    """
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
    ):
        super().__init__()
        # 输出维度默认等于输入维度
        out_features = out_features or in_features
        # 隐藏维度默认等于输入维度
        hidden_features = hidden_features or in_features
        # 第一层把维度升到 hidden_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        # 激活函数
        self.act = act_layer()
        # 第二层把维度降回 out_features
        self.fc2 = nn.Linear(hidden_features, out_features)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x


# ── Transformer Block（自注意力 + MLP） ───────────────────────────────
class Block(nn.Module):
    """
    标准 ViT Block：LayerNorm -> Self-Attention -> 残差 -> LayerNorm -> MLP -> 残差
    """
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        act_layer=nn.GELU,
    ):
        super().__init__()
        # 注意力之前的 LayerNorm
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        # 多头自注意力
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
        )
        # MLP 之前的 LayerNorm
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        # MLP 隐藏维度
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
        )

    def forward(self, x):
        # 第一个残差连接：自注意力
        x = x + self.attn(self.norm1(x))
        # 第二个残差连接：MLP
        x = x + self.mlp(self.norm2(x))
        return x


# ── 绝对位置编码处理函数 ──────────────────────────────────────────────
@torch.jit.export
def get_abs_pos(
    abs_pos: torch.Tensor, has_cls_token: bool, hw: List[int]
) -> torch.Tensor:
    """
    计算/调整绝对位置编码。
    支持从预训练尺寸（通常是 224）调整到当前输入尺寸。
    如果位置编码的尺寸不匹配，则用双三次插值重采样。

    参数:
      abs_pos:      绝对位置编码，形状 (1, num_position, C)
      has_cls_token:是否在第一个位置放置了 cls token 的位置编码
      hw:           当前输入图像的 (H, W)（patch 数量）

    返回:
      处理后的位置编码，形状 (1, H, W, C)
    """
    h = hw[0]
    w = hw[1]
    if has_cls_token:
        # 去掉 cls token 的位置编码（保留 patch 部分）
        abs_pos = abs_pos[:, 1:]
    xy_num = abs_pos.shape[1]
    size = int(math.sqrt(xy_num))
    # 校验：位置编码的 token 数量必须是完全平方数
    assert size * size == xy_num

    if size != h or size != w:
        # 位置编码尺寸不匹配 -> 用双三次插值重采样
        new_abs_pos = F.interpolate(
            abs_pos.reshape(1, size, size, -1).permute(0, 3, 1, 2),
            size=(h, w),
            mode="bicubic",
            align_corners=False,
        )
        return new_abs_pos.permute(0, 2, 3, 1)
    else:
        # 尺寸匹配 -> 直接 reshape
        return abs_pos.reshape(1, h, w, -1)


# ════════════════════════════════════════════════════════════════════════════════
#   图像编码器主类：ImageEncoderViT
# ════════════════════════════════════════════════════════════════════════════════

class ImageEncoderViT(nn.Module):
    """
    EfficientSAM 的图像编码器：基于 ViT 把 2D 图片编码为特征嵌入。

    主要组件：
        - patch_embed: 把图片切分为 patch 并做线性嵌入
        - pos_embed:   绝对位置编码（从预训练 224 尺寸初始化，可插值到任意尺寸）
        - blocks:      N 个 Transformer Block
        - neck:        简单的卷积 + LayerNorm 用于调整通道数与空间尺寸
    """
    def __init__(
        self,
        img_size: int,
        patch_size: int,
        in_chans: int,
        patch_embed_dim: int,
        normalization_type: str,
        depth: int,
        num_heads: int,
        mlp_ratio: float,
        neck_dims: List[int],
        act_layer: Type[nn.Module],
    ) -> None:
        """
        参数:
          img_size:        输入图片尺寸（固定方形）
          patch_size:      patch 大小
          in_chans:        输入图片通道数（一般 3）
          patch_embed_dim: patch 嵌入维度
          normalization_type: 归一化类型（实现中只使用 layer_norm）
          depth:           Transformer Block 数量
          num_heads:       注意力头数
          mlp_ratio:       MLP 隐藏维度 / 嵌入维度的比例
          neck_dims:       编码器 neck 的通道维度列表
          act_layer:       激活函数类
        """
        super().__init__()

        self.img_size = img_size
        # 特征图空间尺寸：img_size // patch_size
        self.image_embedding_size = img_size // ((patch_size if patch_size > 0 else 1))
        # neck 输出的最终通道数
        self.transformer_output_dim = ([patch_embed_dim] + neck_dims)[-1]
        # 是否使用 cls token（与预训练权重结构对齐）
        self.pretrain_use_cls_token = True
        pretrain_img_size = 224
        # patch 嵌入层
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, patch_embed_dim)
        # 用预训练尺寸（224）初始化绝对位置编码，之后可以通过插值适配任意尺寸
        num_patches = (pretrain_img_size // patch_size) * (
            pretrain_img_size // patch_size
        )
        # +1 是为了预留 cls token 位置
        num_positions = num_patches + 1
        self.pos_embed = nn.Parameter(torch.zeros(1, num_positions, patch_embed_dim))
        # 多层 Transformer Block
        self.blocks = nn.ModuleList()
        for i in range(depth):
            vit_block = Block(patch_embed_dim, num_heads, mlp_ratio, True)
            self.blocks.append(vit_block)
        # neck：1x1 卷积调整通道 + 3x3 卷积细化特征 + LayerNorm
        self.neck = nn.Sequential(
            nn.Conv2d(
                patch_embed_dim,
                neck_dims[0],
                kernel_size=1,
                bias=False,
            ),
            LayerNorm2d(neck_dims[0]),
            nn.Conv2d(
                neck_dims[0],
                neck_dims[0],
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            LayerNorm2d(neck_dims[0]),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向推理：图片 -> 图像嵌入。

        参数:
          x: 输入图片 [B, 3, img_size, img_size]

        返回:
          图像嵌入 [B, neck_dims[-1], image_embedding_size, image_embedding_size]
        """
        # 校验输入尺寸
        assert (
            x.shape[2] == self.img_size and x.shape[3] == self.img_size
        ), "input image size must match self.img_size"
        # 1) Patch 嵌入：[B, 3, H, W] -> [B, embed_dim, H/p, W/p]
        x = self.patch_embed(x)
        # 2) 调整维度顺序为 [B, H/p, W/p, embed_dim] 便于后续作为序列处理
        x = x.permute(0, 2, 3, 1)
        # 3) 加上绝对位置编码（必要时插值到当前尺寸）
        x = x + get_abs_pos(
            self.pos_embed, self.pretrain_use_cls_token, [x.shape[1], x.shape[2]]
        )
        num_patches = x.shape[1]
        assert x.shape[2] == num_patches
        # 4) 把空间维度展平为 token 序列：[B, H/p, W/p, C] -> [B, H/p*W/p, C]
        x = x.reshape(x.shape[0], num_patches * num_patches, x.shape[3])
        # 5) 依次通过多层 Transformer Block
        for blk in self.blocks:
            x = blk(x)
        # 6) 恢复为 2D 特征图并送入 neck
        x = x.reshape(x.shape[0], num_patches, num_patches, x.shape[2])
        x = self.neck(x.permute(0, 3, 1, 2))
        return x
