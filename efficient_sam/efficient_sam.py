# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
EfficientSAM 主模型模块

功能概述：
    定义 EfficientSam 顶层模型类，将图像编码器、提示编码器、掩码解码器组合起来，
    提供端到端的"图片+提示 -> 掩码"接口。
    同时提供 build_efficient_sam 工厂函数，用于快速构造模型实例。

数据流：
    ┌────────────┐    ┌────────────────┐    ┌──────────────┐
    │   图片 BxCxHxW │ -> │  ImageEncoder  │ -> │ 图像嵌入     │
    └────────────┘    └────────────────┘    └──────┬───────┘
                                                   │
    ┌────────────────┐    ┌──────────────┐         │
    │ 点+标签提示    │ -> │ PromptEncoder│ -> 稀疏嵌入 ─┐
    └────────────────┘    └──────────────┘             │
                                                   ├──> MaskDecoder -> 掩码 + IoU
                                          位置编码 ──┘
"""

import math
from typing import Any, List, Tuple, Type

import torch
import torch.nn.functional as F

from torch import nn, Tensor

# 导入解码器和编码器子模块
from .efficient_sam_decoder import MaskDecoder, PromptEncoder
from .efficient_sam_encoder import ImageEncoderViT
from .two_way_transformer import TwoWayAttentionBlock, TwoWayTransformer


# ════════════════════════════════════════════════════════════════════════════════
#   EfficientSam 顶层模型
# ════════════════════════════════════════════════════════════════════════════════

class EfficientSam(nn.Module):
    """
    EfficientSAM 顶层模型类。

    设计意图：
        将 SAM（Segment Anything Model）的"图像编码 -> 提示编码 -> 掩码解码"三段式
        流水线封装到一个 nn.Module 中，对外提供简洁的 forward 接口。
        同时支持 TorchScript（@torch.jit.export）以便序列化为 .pt 文件部署。

    核心组件：
        - image_encoder:  ViT 图像编码器，提取图像嵌入
        - prompt_encoder:提示编码器，把点/框提示编码为稀疏嵌入
        - mask_decoder:   基于 Two-Way Transformer 的掩码解码器
    """
    # 类别属性：mask 阈值和图像格式
    mask_threshold: float = 0.0
    image_format: str = "RGB"

    def __init__(
        self,
        image_encoder: ImageEncoderViT,
        prompt_encoder: PromptEncoder,
        decoder_max_num_input_points: int,
        mask_decoder: MaskDecoder,
        pixel_mean: List[float] = [0.485, 0.456, 0.406],
        pixel_std: List[float] = [0.229, 0.224, 0.225],
    ) -> None:
        """
        初始化 EfficientSam。

        参数:
          image_encoder:              图像编码器实例
          prompt_encoder:             提示编码器实例
          decoder_max_num_input_points: 解码器支持的最多提示点数量（多余的会截断，不足的会填充）
          mask_decoder:               掩码解码器实例
          pixel_mean:                 像素均值（ImageNet 统计），用于输入归一化
          pixel_std:                  像素标准差，用于输入归一化
        """
        super().__init__()
        # 保存各子模块
        self.image_encoder = image_encoder
        self.prompt_encoder = prompt_encoder
        self.decoder_max_num_input_points = decoder_max_num_input_points
        self.mask_decoder = mask_decoder
        # 将像素均值/方差注册为 buffer（会自动跟随模型移动到 GPU，但不会被优化器更新）
        # 形状 [1, 3, 1, 1] 便于和 [B, 3, H, W] 的图片广播相减/除
        self.register_buffer(
            "pixel_mean", torch.Tensor(pixel_mean).view(1, 3, 1, 1), False
        )
        self.register_buffer(
            "pixel_std", torch.Tensor(pixel_std).view(1, 3, 1, 1), False
        )

    @torch.jit.export
    def predict_masks(
        self,
        image_embeddings: torch.Tensor,
        batched_points: torch.Tensor,
        batched_point_labels: torch.Tensor,
        multimask_output: bool,
        input_h: int,
        input_w: int,
        output_h: int = -1,
        output_w: int = -1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        基于图像嵌入和提示预测掩码。本函数只运行解码器部分，不重复计算图像嵌入。

        参数:
          image_embeddings:    图像嵌入 [B, C, H, W] 或 [B*max_num_queries, C, H, W]
          batched_points:      提示点坐标 [B, max_num_queries, num_pts, 2]
          batched_point_labels:提示点标签 [B, max_num_queries, num_pts]
          multimask_output:    是否返回多个候选掩码
          input_h/input_w:     原始输入图尺寸（用于坐标缩放）
          output_h/output_w:   输出掩码的目标尺寸，<=0 时保持低分辨率

        返回:
          output_masks:        预测的掩码张量
          iou_predictions:     每个掩码的 IoU 预测分数
        """
        batch_size, max_num_queries, num_pts, _ = batched_points.shape
        num_pts = batched_points.shape[2]
        # 把提示点从原始图像坐标缩放到编码器内部尺寸
        rescaled_batched_points = self.get_rescaled_pts(batched_points, input_h, input_w)

        # 提示点数量对齐到 decoder_max_num_input_points
        if num_pts > self.decoder_max_num_input_points:
            # 超出最大支持数量 -> 截断
            rescaled_batched_points = rescaled_batched_points[
                :, :, : self.decoder_max_num_input_points, :
            ]
            batched_point_labels = batched_point_labels[
                :, :, : self.decoder_max_num_input_points
            ]
        elif num_pts < self.decoder_max_num_input_points:
            # 不足最大数量 -> 用 -1 填充（prompt_encoder 会用 invalid_points embedding 处理）
            rescaled_batched_points = F.pad(
                rescaled_batched_points,
                (0, 0, 0, self.decoder_max_num_input_points - num_pts),
                value=-1.0,
            )
            batched_point_labels = F.pad(
                batched_point_labels,
                (0, self.decoder_max_num_input_points - num_pts),
                value=-1.0,
            )

        # 通过提示编码器得到稀疏提示嵌入
        sparse_embeddings = self.prompt_encoder(
            rescaled_batched_points.reshape(
                batch_size * max_num_queries, self.decoder_max_num_input_points, 2
            ),
            batched_point_labels.reshape(
                batch_size * max_num_queries, self.decoder_max_num_input_points
            ),
        )
        # 恢复形状 [B, max_num_queries, ...]
        sparse_embeddings = sparse_embeddings.view(
            batch_size,
            max_num_queries,
            sparse_embeddings.shape[1],
            sparse_embeddings.shape[2],
        )
        # 调用掩码解码器得到低分辨率 mask 和 IoU 预测
        low_res_masks, iou_predictions = self.mask_decoder(
            image_embeddings,
            self.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            multimask_output=multimask_output,
        )
        _, num_predictions, low_res_size, _ = low_res_masks.shape

        # 如果指定了 output_h/output_w，则使用双三次插值上采样到目标尺寸
        if output_w > 0 and output_h > 0:
            output_masks = F.interpolate(
                low_res_masks, (output_h, output_w), mode="bicubic"
            )
            output_masks = torch.reshape(
                output_masks,
                (batch_size, max_num_queries, num_predictions, output_h, output_w),
            )
        else:
            # 保持低分辨率结果
            output_masks = torch.reshape(
                low_res_masks,
                (
                    batch_size,
                    max_num_queries,
                    num_predictions,
                    low_res_size,
                    low_res_size,
                ),
            )
        iou_predictions = torch.reshape(
            iou_predictions, (batch_size, max_num_queries, num_predictions)
        )
        return output_masks, iou_predictions

    def get_rescaled_pts(self, batched_points: torch.Tensor, input_h: int, input_w: int):
        """
        将提示点从原始图片坐标缩放到编码器内部尺寸 (img_size x img_size)。
        对于坐标为 -1 的特殊点（占位符），保持为 -1，便于 prompt_encoder 识别。
        """
        return torch.stack(
            [
                # x 方向：>=0 的坐标才缩放，否则保留 -1
                torch.where(
                    batched_points[..., 0] >= 0,
                    batched_points[..., 0] * self.image_encoder.img_size / input_w,
                    -1.0,
                ),
                # y 方向：>=0 的坐标才缩放，否则保留 -1
                torch.where(
                    batched_points[..., 1] >= 0,
                    batched_points[..., 1] * self.image_encoder.img_size / input_h,
                    -1.0,
                ),
            ],
            dim=-1,
        )

    @torch.jit.export
    def get_image_embeddings(self, batched_images) -> torch.Tensor:
        """
        仅运行图像编码器部分，提取图片嵌入。
        一般在交互式分割场景中，编码一次后再多次调用解码器。

        参数:
          batched_images: 输入图片 [B, 3, H, W]

        返回:
          图像嵌入张量（具体形状由 ImageEncoderViT 决定）
        """
        # 预处理：缩放到编码器期望的尺寸并做归一化
        batched_images = self.preprocess(batched_images)
        return self.image_encoder(batched_images)

    def forward(
        self,
        batched_images: torch.Tensor,
        batched_points: torch.Tensor,
        batched_point_labels: torch.Tensor,
        scale_to_original_image_size: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        端到端前向推理：图片+提示 -> 掩码+IoU。

        参数:
          batched_images:               输入图片 [B, 3, H, W]
          batched_points:               提示点坐标 [B, num_queries, max_num_pts, 2]
          batched_point_labels:         提示点标签 [B, num_queries, max_num_pts]
          scale_to_original_image_size: 是否把输出掩码上采样到原图尺寸

        返回:
          (output_masks, iou_predictions)
        """
        # 取出原始图片尺寸
        batch_size, _, input_h, input_w = batched_images.shape
        # 1) 提取图像嵌入
        image_embeddings = self.get_image_embeddings(batched_images)
        # 2) 调用解码器进行预测
        return self.predict_masks(
            image_embeddings,
            batched_points,
            batched_point_labels,
            multimask_output=True,
            input_h=input_h,
            input_w=input_w,
            output_h=input_h if scale_to_original_image_size else -1,
            output_w=input_w if scale_to_original_image_size else -1,
        )

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        """
        输入图片预处理：
            1) 缩放到编码器要求的固定方形尺寸
            2) 用 ImageNet 均值/方差做归一化
        """
        # 如果尺寸不一致，使用双线性插值缩放到 img_size x img_size
        if (
            x.shape[2] != self.image_encoder.img_size
            or x.shape[3] != self.image_encoder.img_size
        ):
            x = F.interpolate(
                x,
                (self.image_encoder.img_size, self.image_encoder.img_size),
                mode="bilinear",
            )
        # 减均值除以标准差
        return (x - self.pixel_mean) / self.pixel_std


# ── 工厂函数：构造 EfficientSam 模型实例 ──────────────────────────────
def build_efficient_sam(encoder_patch_embed_dim, encoder_num_heads, checkpoint=None):
    """
    构建一个 EfficientSam 模型实例（包含图像编码器、提示编码器、掩码解码器），
    并可选地加载预训练权重。

    参数:
      encoder_patch_embed_dim: ViT 中 patch 嵌入维度（192 或 384）
      encoder_num_heads:      ViT 注意力头数（3 或 6）
      checkpoint:             预训练权重文件路径（可为 None）

    返回:
      一个完成权重加载并处于 eval() 模式的 EfficientSam 实例
    """
    # ── 模型超参数 ──────────────────────────────────────────────────
    img_size = 1024                          # 编码器输入图片尺寸（固定方形）
    encoder_patch_size = 16                  # ViT 的 patch 尺寸
    encoder_depth = 12                       # ViT 编码器的 Transformer 层数
    encoder_mlp_ratio = 4.0                  # MLP 隐藏维度 / 嵌入维度的比例
    encoder_neck_dims = [256, 256]           # 编码器 neck（输出层）的通道维度
    decoder_max_num_input_points = 6         # 解码器一次最多支持的提示点数
    decoder_transformer_depth = 2            # Two-Way Transformer 层数
    decoder_transformer_mlp_dim = 2048       # Transformer 内 MLP 隐藏维度
    decoder_num_heads = 8                    # Transformer 注意力头数
    decoder_upscaling_layer_dims = [64, 32]  # 解码器上采样层通道数（最终 mask 维度）
    num_multimask_outputs = 3                # 多 mask 输出数量
    iou_head_depth = 3                       # IoU 预测头 MLP 深度
    iou_head_hidden_dim = 256                # IoU 预测头隐藏维度
    activation = "gelu"                      # 激活函数类型
    normalization_type = "layer_norm"        # 归一化类型
    normalize_before_activation = False      # 是否在激活前做归一化

    # 校验激活函数并映射到对应 nn.Module 类
    assert activation == "relu" or activation == "gelu"
    if activation == "relu":
        activation_fn = nn.ReLU
    else:
        activation_fn = nn.GELU

    # ── 构建图像编码器 ──────────────────────────────────────────────
    image_encoder = ImageEncoderViT(
        img_size=img_size,
        patch_size=encoder_patch_size,
        in_chans=3,
        patch_embed_dim=encoder_patch_embed_dim,
        normalization_type=normalization_type,
        depth=encoder_depth,
        num_heads=encoder_num_heads,
        mlp_ratio=encoder_mlp_ratio,
        neck_dims=encoder_neck_dims,
        act_layer=activation_fn,
    )

    # 获取编码器输出的特征图尺寸和通道数，用于下游模块
    image_embedding_size = image_encoder.image_embedding_size
    encoder_transformer_output_dim = image_encoder.transformer_output_dim

    # ── 组合成完整的 EfficientSam 模型 ──────────────────────────────
    sam = EfficientSam(
        image_encoder=image_encoder,
        prompt_encoder=PromptEncoder(
            embed_dim=encoder_transformer_output_dim,
            image_embedding_size=(image_embedding_size, image_embedding_size),
            input_image_size=(img_size, img_size),
        ),
        decoder_max_num_input_points=decoder_max_num_input_points,
        mask_decoder=MaskDecoder(
            transformer_dim=encoder_transformer_output_dim,
            transformer=TwoWayTransformer(
                depth=decoder_transformer_depth,
                embedding_dim=encoder_transformer_output_dim,
                num_heads=decoder_num_heads,
                mlp_dim=decoder_transformer_mlp_dim,
                activation=activation_fn,
                normalize_before_activation=normalize_before_activation,
            ),
            num_multimask_outputs=num_multimask_outputs,
            activation=activation_fn,
            normalization_type=normalization_type,
            normalize_before_activation=normalize_before_activation,
            iou_head_depth=iou_head_depth - 1,
            iou_head_hidden_dim=iou_head_hidden_dim,
            upscaling_layer_dims=decoder_upscaling_layer_dims,
        ),
        pixel_mean=[0.485, 0.456, 0.406],
        pixel_std=[0.229, 0.224, 0.225],
    )
    # ── 加载预训练权重（如果提供） ──────────────────────────────────
    if checkpoint is not None:
        with open(checkpoint, "rb") as f:
            # map_location="cpu" 避免在没 GPU 时加载失败
            state_dict = torch.load(f, map_location="cpu")
        # 权重文件中以 "model" 为键保存的字典才是实际的状态字典
        sam.load_state_dict(state_dict["model"])
    return sam
