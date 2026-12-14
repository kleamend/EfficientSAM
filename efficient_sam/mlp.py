"""
通用 MLP 块模块

功能概述：
    提供一个可堆叠的、隐藏层维度可配置的多层感知机（MLP）。
    本实现被 SAM 的 mask decoder 复用：例如 IoU 预测头和 mask 超网络都使用本类。

参考实现：
    https://github.com/facebookresearch/MaskFormer/blob/main/mask_former/modeling/transformer/transformer_predictor.py
"""

from typing import Type

from torch import nn


class MLPBlock(nn.Module):
    """
    简单的多层感知机（MLP）。

    结构：
        [Linear -> Activation] x (num_layers - 1) -> Linear

    特点：
        - 隐藏层维度统一为 hidden_dim
        - 最后一层把维度映射到 output_dim
        - 激活函数可配置
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int,
        act: Type[nn.Module],
    ) -> None:
        """
        参数:
          input_dim:   输入特征维度
          hidden_dim:  隐藏层维度
          output_dim:  输出特征维度
          num_layers:  MLP 总层数（包含最后一层映射到 output_dim 的 Linear）
          act:         激活函数类（如 nn.GELU、nn.ReLU）
        """
        super().__init__()
        self.num_layers = num_layers
        # 隐藏层维度列表：[hidden_dim, hidden_dim, ..., hidden_dim] 共 num_layers-1 个
        h = [hidden_dim] * (num_layers - 1)
        # 输入维度 + (num_layers-1) 个隐藏维度
        input_dims = [input_dim] + h
        # 输出维度：所有隐藏层都映射到 hidden_dim
        output_dims = [hidden_dim] * num_layers
        # 构建每一层（Linear + 激活）
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Linear(n, k), act())
            for n, k in zip(input_dims, output_dims)
        )
        # 最后一层：从 hidden_dim 映射到 output_dim（不带激活）
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        """
        前向推理：依次通过 num_layers 个 Linear+激活，最后再经过输出 Linear。
        """
        for layer in self.layers:
            x = layer(x)
        return self.fc(x)
