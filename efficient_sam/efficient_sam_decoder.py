# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
EfficientSAM 提示编码器与掩码解码器模块

功能概述：
    1) PromptEncoder: 把点/框等用户提示编码为与图像嵌入同维度的稀疏嵌入
    2) PositionEmbeddingRandom: 随机频率位置编码（与 SAM 一致）
    3) MaskDecoder: 基于 Two-Way Transformer 的掩码解码器，输出预测掩码与 IoU 分数
"""

from typing import List, Tuple, Type

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# 复用解码器内的 MLP 块
from .mlp import MLPBlock


# ════════════════════════════════════════════════════════════════════════════════
#   提示编码器（PromptEncoder）
# ════════════════════════════════════════════════════════════════════════════════

class PromptEncoder(nn.Module):
    """
    把用户提示（点、bbox 等）编码为与图像嵌入同维度的稀疏嵌入。
    目前该实现只支持点提示，但保留了 bbox 等的扩展能力。
    """
    def __init__(
        self,
        embed_dim: int,
        image_embedding_size: Tuple[int, int],
        input_image_size: Tuple[int, int],
    ) -> None:
        """
        参数:
          embed_dim:           提示嵌入维度（应与图像嵌入维度一致）
          image_embedding_size: 图像嵌入的空间尺寸 (H_e, W_e)
          input_image_size:    编码器输入图片的尺寸 (H, W)（提示点坐标所在坐标系）
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.input_image_size = input_image_size
        self.image_embedding_size = image_embedding_size
        # 随机频率位置编码（输出维度 = embed_dim // 2）
        self.pe_layer = PositionEmbeddingRandom(embed_dim // 2)
        # 各种类型提示的"语义嵌入"
        self.invalid_points = nn.Embedding(1, embed_dim)            # 无效/填充点（label=-1）
        self.point_embeddings = nn.Embedding(1, embed_dim)          # 普通前景点（label=1）
        self.bbox_top_left_embeddings = nn.Embedding(1, embed_dim)  # bbox 左上角点（label=2）
        self.bbox_bottom_right_embeddings = nn.Embedding(1, embed_dim)  # bbox 右下角点（label=3）

    def get_dense_pe(self) -> torch.Tensor:
        """
        返回与图像嵌入空间尺寸一致的"密集位置编码"。
        解码器中的 cross-attention 会把它加到图像嵌入上。
        """
        return self.pe_layer(self.image_embedding_size).unsqueeze(0)

    def _embed_points(
        self,
        points: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        把点提示编码为 embed_dim 维的嵌入向量。

        参数:
          points: 坐标 [B, N, 2]（x, y）
          labels: 标签 [B, N]，1=前景点、0=背景点、-1=填充点、2/3=bbox 角点

        返回:
          嵌入向量 [B, N, embed_dim]
        """
        # 把点从像素坐标系下整数坐标平移到像素中心
        points = points + 0.5
        # 通过位置编码层把 (x, y) 坐标转为位置特征
        point_embedding = self.pe_layer.forward_with_coords(
            points, self.input_image_size
        )
        # 依据 label 的不同值分别累加对应的语义嵌入
        invalid_label_ids = torch.eq(labels, -1)[:,:,None]              # 填充点
        point_label_ids = torch.eq(labels, 1)[:,:,None]                # 前景点
        topleft_label_ids = torch.eq(labels, 2)[:,:,None]              # bbox 左上
        bottomright_label_ids = torch.eq(labels, 3)[:,:,None]          # bbox 右下
        # 累加各语义嵌入（每种 label 只激活一种 embedding）
        point_embedding = point_embedding + self.invalid_points.weight[:,None,:] * invalid_label_ids
        point_embedding = point_embedding + self.point_embeddings.weight[:,None,:] * point_label_ids
        point_embedding = point_embedding + self.bbox_top_left_embeddings.weight[:,None,:] * topleft_label_ids
        point_embedding = point_embedding + self.bbox_bottom_right_embeddings.weight[:,None,:] * bottomright_label_ids
        return point_embedding

    def forward(
        self,
        coords,
        labels,
    ) -> torch.Tensor:
        """
        提示编码器的统一入口，目前只调用 _embed_points。

        参数:
          coords: 坐标 [B, N, 2]
          labels: 标签 [B, N]

        返回:
          稀疏提示嵌入 [B, N, embed_dim]
        """
        return self._embed_points(coords, labels)


# ════════════════════════════════════════════════════════════════════════════════
#   随机频率位置编码
# ════════════════════════════════════════════════════════════════════════════════

class PositionEmbeddingRandom(nn.Module):
    """
    使用随机空间频率生成位置编码（参考 SAM 的实现）。

    原理：
        对每个 (x, y) 坐标，先用一组固定的高斯随机矩阵投影到 C/2 维，
        再拼接 sin/cos 编码得到 C 维位置特征。
    """

    def __init__(self, num_pos_feats: int) -> None:
        """
        参数:
          num_pos_feats: 编码特征维度的一半（最终输出维度是 2 * num_pos_feats）
        """
        super().__init__()
        # 2 行 num_pos_feats 列的固定高斯随机矩阵，作为 buffer 保存（不参与训练）
        self.register_buffer(
            "positional_encoding_gaussian_matrix", torch.randn((2, num_pos_feats))
        )

    def _pe_encoding(self, coords: torch.Tensor) -> torch.Tensor:
        """
        对 [0,1] 范围归一化的坐标做正弦/余弦位置编码。
        输入 coords 形状为 d_1 x ... x d_n x 2。
        """
        # 将 [0,1] 映射到 [-1,1]，让 sin/cos 能完整覆盖一个周期
        coords = 2 * coords - 1
        # 线性投影到 num_pos_feats 维
        coords = coords @ self.positional_encoding_gaussian_matrix
        # 乘以 2π 还原为周期函数的标准形式
        coords = 2 * np.pi * coords
        # 拼接 sin 和 cos，输出维度翻倍
        return torch.cat([torch.sin(coords), torch.cos(coords)], dim=-1)

    def forward(self, size: Tuple[int, int]) -> torch.Tensor:
        """
        为一个 h x w 的网格生成位置编码。
        返回形状 (C, H, W)，其中 C = 2 * num_pos_feats。
        """
        h, w = size
        device = self.positional_encoding_gaussian_matrix.device
        # 构造一个全 1 的网格作为累加起点
        grid = torch.ones([h, w], device=device, dtype=torch.float32)
        # cumsum-0.5 得到每个像素中心坐标（y 方向）
        y_embed = grid.cumsum(dim=0) - 0.5
        # cumsum-0.5 得到每个像素中心坐标（x 方向）
        x_embed = grid.cumsum(dim=1) - 0.5
        # 归一化到 [0,1]
        y_embed = y_embed / h
        x_embed = x_embed / w

        # 对 (x, y) 坐标做位置编码
        pe = self._pe_encoding(torch.stack([x_embed, y_embed], dim=-1))
        # 调整维度顺序为 (C, H, W)
        return pe.permute(2, 0, 1)

    def forward_with_coords(
        self, coords_input: torch.Tensor, image_size: Tuple[int, int]
    ) -> torch.Tensor:
        """
        对未归一化的坐标做位置编码。
        会先把坐标除以 image_size 归一化到 [0,1]，再调用 _pe_encoding。
        """
        coords = coords_input.clone()
        # x 坐标除以图像宽度进行归一化
        coords[:, :, 0] = coords[:, :, 0] / image_size[1]
        # y 坐标除以图像高度进行归一化
        coords[:, :, 1] = coords[:, :, 1] / image_size[0]
        return self._pe_encoding(coords.to(torch.float))


# ════════════════════════════════════════════════════════════════════════════════
#   掩码解码器（MaskDecoder）
# ════════════════════════════════════════════════════════════════════════════════

class MaskDecoder(nn.Module):
    """
    掩码解码器：基于 Two-Way Transformer 把"图像嵌入 + 提示嵌入"解码为预测掩码与 IoU 分数。

    关键设计：
        - 引入 iou_token 和 mask_tokens 作为"输出查询"
        - 图像嵌入和提示嵌入通过 Two-Way Transformer 相互交换信息
        - mask token 经过一个超网络 MLP 生成权重，再与上采样后的图像嵌入相乘得到最终 mask
        - iou token 通过一个 MLP 预测每个 mask 的质量分数
    """
    def __init__(
        self,
        *,
        transformer_dim: int,
        transformer: nn.Module,
        num_multimask_outputs: int,
        activation: Type[nn.Module],
        normalization_type: str,
        normalize_before_activation: bool,
        iou_head_depth: int,
        iou_head_hidden_dim: int,
        upscaling_layer_dims: List[int],
    ) -> None:
        """
        参数:
          transformer_dim:        Transformer 的通道维度
          transformer:            Two-Way Transformer 实例
          num_multimask_outputs:  多 mask 输出的数量
          activation:             激活函数类
          iou_head_depth:         IoU 预测头 MLP 深度
          iou_head_hidden_dim:    IoU 预测头 MLP 隐藏维度
          upscaling_layer_dims:   掩码上采样层通道数列表
        """
        super().__init__()
        self.transformer_dim = transformer_dim
        self.transformer = transformer

        self.num_multimask_outputs = num_multimask_outputs

        # iou token 和 mask tokens 是可学习的"输出查询"
        self.iou_token = nn.Embedding(1, transformer_dim)
        if num_multimask_outputs > 1:
            # 多 mask 模式：包含 num_multimask_outputs 个 mask token + 1 个单 mask token
            self.num_mask_tokens = num_multimask_outputs + 1
        else:
            # 单 mask 模式：只有 1 个 mask token
            self.num_mask_tokens = 1
        self.mask_tokens = nn.Embedding(self.num_mask_tokens, transformer_dim)
        output_dim_after_upscaling = transformer_dim

        # 构建掩码上采样层（反卷积 + 归一化 + 激活）
        self.final_output_upscaling_layers = nn.ModuleList([])
        for idx, layer_dims in enumerate(upscaling_layer_dims):
            self.final_output_upscaling_layers.append(
                nn.Sequential(
                    # 转置卷积实现 2 倍上采样
                    nn.ConvTranspose2d(
                        output_dim_after_upscaling,
                        layer_dims,
                        kernel_size=2,
                        stride=2,
                    ),
                    # 最后一层不做归一化（与 SAM 实现保持一致）
                    nn.GroupNorm(1, layer_dims)
                    if idx < len(upscaling_layer_dims) - 1
                    else nn.Identity(),
                    activation(),
                )
            )
            output_dim_after_upscaling = layer_dims

        # 超网络 MLP 列表：把每个 mask token 映射为上采样后图像嵌入通道数
        self.output_hypernetworks_mlps = nn.ModuleList(
            [
                MLPBlock(
                    input_dim=transformer_dim,
                    hidden_dim=transformer_dim,
                    output_dim=output_dim_after_upscaling,
                    num_layers=2,
                    act=activation,
                )
                for i in range(self.num_mask_tokens)
            ]
        )

        # IoU 预测头：把 iou token 映射为每个 mask 的 IoU 预测
        self.iou_prediction_head = MLPBlock(
            input_dim=transformer_dim,
            hidden_dim=iou_head_hidden_dim,
            output_dim=self.num_mask_tokens,
            num_layers=iou_head_depth,
            act=activation,
        )

    def forward(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        sparse_prompt_embeddings: torch.Tensor,
        multimask_output: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        掩码解码器前向推理。

        参数:
          image_embeddings:        图像嵌入 [B, C, H, W] 或 [B*max_num_queries, C, H, W]
          image_pe:               图像位置编码，与 image_embeddings 形状可广播
          sparse_prompt_embeddings: 提示嵌入 [B, max_num_queries, ...]
          multimask_output:       是否返回多个候选掩码

        返回:
          (masks, iou_pred)
        """
        (
            batch_size,
            max_num_queries,
            sparse_embed_dim_1,
            sparse_embed_dim_2,
        ) = sparse_prompt_embeddings.shape

        (
            _,
            image_embed_dim_c,
            image_embed_dim_h,
            image_embed_dim_w,
        ) = image_embeddings.shape

        # ── 把图像嵌入按"查询数"复制到 batch 维度 ─────────────────────
        # 因为不同查询共享同一张图，所以图像嵌入要重复 max_num_queries 次
        image_embeddings_tiled = torch.tile(
            image_embeddings[:, None, :, :, :], [1, max_num_queries, 1, 1, 1]
        ).view(
            batch_size * max_num_queries,
            image_embed_dim_c,
            image_embed_dim_h,
            image_embed_dim_w,
        )
        sparse_prompt_embeddings = sparse_prompt_embeddings.reshape(
            batch_size * max_num_queries, sparse_embed_dim_1, sparse_embed_dim_2
        )
        masks, iou_pred = self.predict_masks(
            image_embeddings=image_embeddings_tiled,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse_prompt_embeddings,
        )
        # 根据 multimask_output 决定是否丢掉单 mask token（第 0 个）
        if multimask_output and self.num_multimask_outputs > 1:
            return masks[:, 1:, :], iou_pred[:, 1:]
        else:
            return masks[:, :1, :], iou_pred[:, :1]

    def predict_masks(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        sparse_prompt_embeddings: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        实际计算掩码与 IoU 的内部函数。
        """
        # 1) 拼接"输出 token"：iou_token + mask_tokens
        output_tokens = torch.cat(
            [self.iou_token.weight, self.mask_tokens.weight], dim=0
        )
        # 扩展到 batch 维度：[B, num_tokens, C]
        output_tokens = output_tokens.unsqueeze(0).expand(
            sparse_prompt_embeddings.size(0), -1, -1
        )
        # 与提示嵌入拼接成完整的输入 token 序列
        tokens = torch.cat((output_tokens, sparse_prompt_embeddings), dim=1)
        # 把图像位置编码 repeat 到每个样本（与 token 数量无关）
        pos_src = torch.repeat_interleave(image_pe, tokens.shape[0], dim=0)
        b, c, h, w = image_embeddings.shape
        # 2) 通过 Two-Way Transformer
        hs, src = self.transformer(image_embeddings, pos_src, tokens)
        # 取出 iou token 和 mask tokens 的输出
        iou_token_out = hs[:, 0, :]
        mask_tokens_out = hs[:, 1 : (1 + self.num_mask_tokens), :]

        # 3) 把"图像嵌入"上采样到与最终 mask 接近的分辨率
        # src 是 Transformer 的图像端输出，形状 (B, HW, C) -> 调整回 (B, C, H, W)
        upscaled_embedding = src.transpose(1, 2).view(b, c, h, w)
        for upscaling_layer in self.final_output_upscaling_layers:
            upscaled_embedding = upscaling_layer(upscaled_embedding)

        # 4) 超网络：用每个 mask token 预测一组权重（通道维度），与上采样后的图像嵌入相乘
        hyper_in_list: List[torch.Tensor] = []
        for i, output_hypernetworks_mlp in enumerate(self.output_hypernetworks_mlps):
            hyper_in_list.append(output_hypernetworks_mlp(mask_tokens_out[:, i, :]))
        hyper_in = torch.stack(hyper_in_list, dim=1)  # [B, num_mask_tokens, C']
        b, c, h, w = upscaled_embedding.shape
        # 把图像嵌入展平为 (B, C', H*W)，与超网络输出 (B, num_tokens, C') 相乘
        masks = (hyper_in @ upscaled_embedding.view(b, c, h * w)).view(b, -1, h, w)

        # 5) IoU 预测：用 iou token 输出预测每个 mask 的质量分数
        iou_pred = self.iou_prediction_head(iou_token_out)
        return masks, iou_pred
