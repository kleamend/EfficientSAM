"""
Two-Way Transformer 模块

功能概述：
    实现 SAM 掩码解码器中关键的 Two-Way Transformer：
        - TwoWayTransformer:     包含 depth 层 TwoWayAttentionBlock 和最后一层"token->image"注意力
        - TwoWayAttentionBlock:  单层块，包含 4 个子层：自注意力、token->image 交叉注意力、MLP、image->token 交叉注意力
        - AttentionForTwoWayAttentionBlock: 支持下采样的多头注意力层

    设计思想：
        让稀疏的"输出 token"（如 iou_token、mask_tokens）和稠密的"图像嵌入"反复互相交换信息，
        最终 token 端学到 mask 与质量预测所需的全局信息，图像端学到与 prompt 相关的特征。
"""

import math
from typing import Tuple, Type
import torch
from torch import nn, Tensor
# 复用通用 MLP 块
from .mlp import MLPBlock


# ════════════════════════════════════════════════════════════════════════════════
#   TwoWayTransformer（顶层模块）
# ════════════════════════════════════════════════════════════════════════════════

class TwoWayTransformer(nn.Module):
    """
    双向注意力 Transformer。

    组成：
        - depth 层 TwoWayAttentionBlock
        - 1 层"token -> image"的最终注意力
        - 1 层 LayerNorm
    """

    def __init__(
        self,
        depth: int,
        embedding_dim: int,
        num_heads: int,
        mlp_dim: int,
        activation: Type[nn.Module],
        normalize_before_activation: bool,
        attention_downsample_rate: int = 2,
    ) -> None:
        """
        参数:
          depth:                    TwoWayAttentionBlock 的层数
          embedding_dim:            输入嵌入的通道维度
          num_heads:                多头注意力的头数
          mlp_dim:                  MLP 块的隐藏维度
          activation:               MLP 块的激活函数类
          normalize_before_activation: 是否在激活前归一化（本实现中保留该参数，未使用）
          attention_downsample_rate: 注意力中内部维度相对于 embedding_dim 的下采样率
        """
        super().__init__()
        self.depth = depth
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.mlp_dim = mlp_dim
        self.layers = nn.ModuleList()

        # 构建 depth 层 TwoWayAttentionBlock
        for i in range(depth):
            curr_layer = TwoWayAttentionBlock(
                embedding_dim=embedding_dim,
                num_heads=num_heads,
                mlp_dim=mlp_dim,
                activation=activation,
                normalize_before_activation=normalize_before_activation,
                attention_downsample_rate=attention_downsample_rate,
                # 第一层跳过 PE 以兼容 SAM 原实现
                skip_first_layer_pe=(i == 0),
            )
            self.layers.append(curr_layer)

        # 最后一层"token -> image"注意力，让 token 端再从图像端获取信息
        self.final_attn_token_to_image = AttentionForTwoWayAttentionBlock(
            embedding_dim,
            num_heads,
            downsample_rate=attention_downsample_rate,
        )
        # 最终的 LayerNorm
        self.norm_final_attn = nn.LayerNorm(embedding_dim)

    def forward(
        self,
        image_embedding: Tensor,
        image_pe: Tensor,
        point_embedding: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """
        前向推理。

        参数:
          image_embedding: 图像嵌入 [B, embedding_dim, h, w]
          image_pe:        图像位置编码，与 image_embedding 形状可广播
          point_embedding: 点/token 嵌入 [B, N_points, embedding_dim]

        返回:
          (queries, keys)
            queries: 处理后的 token 嵌入 [B, N_tokens, embedding_dim]
            keys:    处理后的图像嵌入 [B, H*W, embedding_dim]
        """
        # 把图像嵌入从 (B, C, H, W) 展平为 (B, H*W, C) 序列形式
        bs, c, h, w = image_embedding.shape
        image_embedding = image_embedding.flatten(2).permute(0, 2, 1)
        image_pe = image_pe.flatten(2).permute(0, 2, 1)

        # 准备 queries / keys
        queries = point_embedding
        keys = image_embedding

        # 依次通过 depth 层 TwoWayAttentionBlock
        for idx, layer in enumerate(self.layers):
            queries, keys = layer(
                queries=queries,
                keys=keys,
                query_pe=point_embedding,
                key_pe=image_pe,
            )

        # 最后一层：token 端再 attend 到图像端
        q = queries + point_embedding
        k = keys + image_pe
        attn_out = self.final_attn_token_to_image(q=q, k=k, v=keys)
        queries = queries + attn_out
        queries = self.norm_final_attn(queries)
        return queries, keys


# ════════════════════════════════════════════════════════════════════════════════
#   TwoWayAttentionBlock（单层块）
# ════════════════════════════════════════════════════════════════════════════════

class TwoWayAttentionBlock(nn.Module):
    """
    双向注意力 Transformer 的单层块，包含 4 个子层：
        1) token 端自注意力
        2) token -> image 交叉注意力
        3) token 端 MLP
        4) image -> token 交叉注意力
    """

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        mlp_dim: int,
        activation: Type[nn.Module],
        normalize_before_activation: bool,
        attention_downsample_rate: int = 2,
        skip_first_layer_pe: bool = False,
    ) -> None:
        """
        参数:
          embedding_dim:        嵌入维度
          num_heads:            注意力头数
          mlp_dim:              MLP 隐藏维度
          activation:           MLP 激活函数
          normalize_before_activation: 保留参数，未使用
          attention_downsample_rate: 交叉注意力的下采样率
          skip_first_layer_pe:  是否在第一层跳过 PE
        """
        super().__init__()
        # 1) token 端自注意力
        self.self_attn = AttentionForTwoWayAttentionBlock(embedding_dim, num_heads)
        self.norm1 = nn.LayerNorm(embedding_dim)

        # 2) token -> image 交叉注意力（下采样维度）
        self.cross_attn_token_to_image = AttentionForTwoWayAttentionBlock(
            embedding_dim,
            num_heads,
            downsample_rate=attention_downsample_rate,
        )
        self.norm2 = nn.LayerNorm(embedding_dim)

        # 3) token 端 MLP
        self.mlp = MLPBlock(
            embedding_dim,
            mlp_dim,
            embedding_dim,
            1,                       # 1 个隐藏层（即只有一个 Linear+Act）
            activation,
        )

        self.norm3 = nn.LayerNorm(embedding_dim)

        # 4) image -> token 交叉注意力（下采样维度）
        self.norm4 = nn.LayerNorm(embedding_dim)
        self.cross_attn_image_to_token = AttentionForTwoWayAttentionBlock(
            embedding_dim,
            num_heads,
            downsample_rate=attention_downsample_rate,
        )

        # 是否跳过第一层 PE 的标志位
        self.skip_first_layer_pe = skip_first_layer_pe

    def forward(
        self, queries: Tensor, keys: Tensor, query_pe: Tensor, key_pe: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """
        单层块的前向推理。
        依次执行：自注意力 -> 交叉注意力(token->image) -> MLP -> 交叉注意力(image->token)
        """
        # ── 1) 自注意力（仅 token 端） ─────────────────────────────────
        # 跳过 PE 时直接把 queries 作为 qkv
        if not self.skip_first_layer_pe:
            queries = queries + query_pe
        attn_out = self.self_attn(q=queries, k=queries, v=queries)
        queries = queries + attn_out
        queries = self.norm1(queries)

        # ── 2) 交叉注意力：token -> image ──────────────────────────────
        q = queries + query_pe
        k = keys + key_pe
        attn_out = self.cross_attn_token_to_image(q=q, k=k, v=keys)
        queries = queries + attn_out
        queries = self.norm2(queries)

        # ── 3) token 端 MLP ──────────────────────────────────────────
        mlp_out = self.mlp(queries)
        queries = queries + mlp_out
        queries = self.norm3(queries)

        # ── 4) 交叉注意力：image -> token ─────────────────────────────
        # 注意：这里 q 用 keys（即 image 端），k 用 queries（即 token 端）
        q = queries + query_pe
        k = keys + key_pe
        attn_out = self.cross_attn_image_to_token(q=k, k=q, v=queries)
        keys = keys + attn_out
        keys = self.norm4(keys)

        return queries, keys


# ════════════════════════════════════════════════════════════════════════════════
#   AttentionForTwoWayAttentionBlock（带下采样的注意力层）
# ════════════════════════════════════════════════════════════════════════════════

class AttentionForTwoWayAttentionBlock(nn.Module):
    """
    支持下采样的多头注意力层。
    内部维度 = embedding_dim // downsample_rate，从而减少计算量。
    """

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        downsample_rate: int = 1,
    ) -> None:
        """
        参数:
          embedding_dim:    输入/输出维度
          num_heads:        注意力头数（必须能整除 internal_dim）
          downsample_rate:  q/k/v 内部维度的下采样率
        """
        super().__init__()
        self.embedding_dim = embedding_dim
        # 内部维度（下采样后）
        self.internal_dim = embedding_dim // downsample_rate
        self.num_heads = num_heads
        # 校验：num_heads 必须能整除 internal_dim
        assert (
            self.internal_dim % num_heads == 0
        ), "num_heads must divide embedding_dim."
        # 每个头的通道数
        self.c_per_head = self.internal_dim / num_heads
        # 缩放系数 1/sqrt(c_per_head)
        self.inv_sqrt_c_per_head = 1.0 / math.sqrt(self.c_per_head)

        # q/k/v 投影到下采样后的内部维度
        self.q_proj = nn.Linear(embedding_dim, self.internal_dim)
        self.k_proj = nn.Linear(embedding_dim, self.internal_dim)
        self.v_proj = nn.Linear(embedding_dim, self.internal_dim)
        # 输出投影回 embedding_dim
        self.out_proj = nn.Linear(self.internal_dim, embedding_dim)
        # 参数初始化
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """
        自定义参数初始化。
        与 PyTorch 默认的 MultiheadAttention 不同：这里把 q/k/v 拆成 3 个独立 Linear，
        所以 fan_out 也按 3*internal_dim 估算，使用 Xavier uniform。
        """
        # The fan_out is incorrect, but matches pytorch's initialization
        # for which qkv is a single 3*embedding_dim x embedding_dim matrix
        fan_in = self.embedding_dim
        fan_out = 3 * self.internal_dim
        # Xavier uniform with our custom fan_out
        bnd = math.sqrt(6 / (fan_in + fan_out))
        nn.init.uniform_(self.q_proj.weight, -bnd, bnd)
        nn.init.uniform_(self.k_proj.weight, -bnd, bnd)
        nn.init.uniform_(self.v_proj.weight, -bnd, bnd)
        # out_proj.weight 保持 PyTorch 默认初始化，与 nn.MultiheadAttention 一致
        nn.init.zeros_(self.q_proj.bias)
        nn.init.zeros_(self.k_proj.bias)
        nn.init.zeros_(self.v_proj.bias)
        nn.init.zeros_(self.out_proj.bias)

    def _separate_heads(self, x: Tensor, num_heads: int) -> Tensor:
        """
        把 (B, N, C) 的张量拆分为多头形式 (B, num_heads, N, c_per_head)。
        """
        b, n, c = x.shape
        x = x.reshape(b, n, num_heads, c // num_heads)
        return x.transpose(1, 2)  # B x N_heads x N_tokens x C_per_head

    def _recombine_heads(self, x: Tensor) -> Tensor:
        """
        把多头形式 (B, num_heads, N, c_per_head) 合并回 (B, N, C)。
        """
        b, n_heads, n_tokens, c_per_head = x.shape
        x = x.transpose(1, 2)
        return x.reshape(b, n_tokens, n_heads * c_per_head)  # B x N_tokens x C

    def forward(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        """
        标准的多头注意力前向推理。
        支持交叉注意力（q 来自一个序列，k/v 来自另一个序列）。
        """
        # ── 输入投影 ───────────────────────────────────────────────
        q = self.q_proj(q)
        k = self.k_proj(k)
        v = self.v_proj(v)

        # ── 拆分为多头 ─────────────────────────────────────────────
        q = self._separate_heads(q, self.num_heads)
        k = self._separate_heads(k, self.num_heads)
        v = self._separate_heads(v, self.num_heads)

        # ── 注意力计算 ─────────────────────────────────────────────
        _, _, _, c_per_head = q.shape
        # Q @ K^T：得到 (B, num_heads, N_q, N_k)
        attn = q @ k.permute(0, 1, 3, 2)  # B x N_heads x N_tokens x N_tokens
        # 缩放
        attn = attn * self.inv_sqrt_c_per_head
        # softmax 得到注意力权重
        attn = torch.softmax(attn, dim=-1)
        # 加权求和
        out = attn @ v
        # ── 合并多头 + 输出投影 ────────────────────────────────────
        out = self._recombine_heads(out)
        out = self.out_proj(out)
        return out
