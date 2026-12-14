# Onnx export code is from [labelme annotation tool](https://github.com/labelmeai/efficient-sam). Huge thanks to Kentaro Wada.

"""
EfficientSAM ONNX 模型包装模块

功能概述：
    提供与 ONNX 导出兼容的 EfficientSAM 模型包装类。
    原 EfficientSam 模型的 forward 接口不适合直接 ONNX 导出（例如 forward 涉及
    TorchScript 注解、条件分支、动态属性等），因此本模块定义了三个新的 nn.Module
    子类：
        - OnnxEfficientSam:          端到端模型（编码器+解码器）
        - OnnxEfficientSamEncoder:   仅编码器
        - OnnxEfficientSamDecoder:   仅解码器
    这些子类对外提供简洁的 forward 接口，便于 torch.onnx.export 跟踪。
"""

import torch
import torch.nn.functional as F


# ── 端到端（编码器+解码器）的 ONNX 包装类 ──────────────────────────────
class OnnxEfficientSam(torch.nn.Module):
    """
    将原 EfficientSam 模型包装为 ONNX 友好的端到端模型。

    设计要点：
        1) 把 forward 拆成"提取图像嵌入 -> 预测 mask"两阶段
        2) 显式处理 num_pts 与 decoder_max_num_input_points 的对齐（截断/填充）
        3) 输出包含上采样到原图尺寸的 mask、IoU 预测和低分辨率 mask
    """
    def __init__(self, model):
        """
        参数:
          model: 训练好的 EfficientSam 实例
        """
        super().__init__()
        self.model = model

    # 暴露原模型的关键属性，便于后续模块调用
    @property
    def decoder_max_num_input_points(self):
        return self.model.decoder_max_num_input_points

    @property
    def image_encoder(self):
        return self.model.image_encoder

    @property
    def get_image_embeddings(self):
        return self.model.get_image_embeddings

    @property
    def prompt_encoder(self):
        return self.model.prompt_encoder

    @property
    def mask_decoder(self):
        return self.model.mask_decoder

    def forward(
        self,
        batched_images: torch.Tensor,
        batched_points: torch.Tensor,
        batched_point_labels: torch.Tensor,
    ):
        """
        端到端推理：图片 -> mask+IoU。

        参数:
          batched_images:     [B, 3, H, W] 输入图片（已归一化到 0~1）
          batched_points:     [B, max_num_queries, num_pts, 2] 点击点坐标
          batched_point_labels:[B, max_num_queries, num_pts]   点击点标签

        返回:
          output_masks:       [B, max_num_queries, num_predictions, H, W] 上采样后的 mask
          iou_predictions:    [B, max_num_queries, num_predictions]      IoU 预测
          low_res_masks:      低分辨率的 mask 预测
        """
        # 取输入图片的高、宽
        batch_size, _, input_h, input_w = batched_images.shape
        # 第一步：图像编码器提取特征嵌入
        image_embeddings = self.get_image_embeddings(batched_images)
        # 第二步：基于嵌入与提示预测 mask，输出尺寸与原图一致
        return self.predict_masks(
            image_embeddings,
            batched_points,
            batched_point_labels,
            multimask_output=True,
            input_h=input_h,
            input_w=input_w,
            output_h=input_h,
            output_w=input_w,
        )

    def get_rescaled_pts(
        self, batched_points: torch.Tensor, input_h: int, input_w: int
    ):
        """
        将原始图片坐标系的点击点缩放到编码器内部固定尺寸（img_size）。
        返回的坐标可直接输入 prompt_encoder。
        """
        return torch.stack(
            [
                # x 方向缩放
                batched_points[..., 0] * self.image_encoder.img_size / input_w,
                # y 方向缩放
                batched_points[..., 1] * self.image_encoder.img_size / input_h,
            ],
            dim=-1,
        )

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
    ):
        """
        核心预测函数：处理提示点 -> 调用编码后的特征 -> 输出 mask。

        参数:
          image_embeddings:  编码器输出 [B, C, H_e, W_e]
          batched_points:    原始坐标提示点 [B, max_num_queries, num_pts, 2]
          batched_point_labels: 提示点标签 [B, max_num_queries, num_pts]
          multimask_output:  是否输出多个候选 mask
          input_h/input_w:   原始输入图尺寸
          output_h/output_w: 输出 mask 目标尺寸，<=0 时不进行上采样
        """
        batch_size, max_num_queries, num_pts, _ = batched_points.shape
        num_pts = batched_points.shape[2]
        # 1) 提示点坐标缩放到编码器内部尺寸
        rescaled_batched_points = self.get_rescaled_pts(
            batched_points, input_h, input_w
        )

        # 2) 提示点数量对齐：模型只支持固定数量的输入点
        if num_pts > self.decoder_max_num_input_points:
            # 提示点过多 -> 截断
            rescaled_batched_points = rescaled_batched_points[
                :, :, : self.decoder_max_num_input_points, :
            ]
            batched_point_labels = batched_point_labels[
                :, :, : self.decoder_max_num_input_points
            ]
        elif num_pts < self.decoder_max_num_input_points:
            # 提示点不足 -> 用 -1 填充（prompt_encoder 会用 invalid_points embedding 处理）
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

        # 3) 提示编码：得到稀疏提示嵌入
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
        # 4) 调用掩码解码器得到低分辨率 mask 和 IoU 预测
        low_res_masks, iou_predictions = self.mask_decoder(
            image_embeddings,
            self.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            multimask_output=multimask_output,
        )
        _, num_predictions, low_res_size, _ = low_res_masks.shape

        # 5) 视情况对 mask 上采样到原图尺寸
        if output_w > 0 and output_h > 0:
            # 使用双线性插值（相比 bicubic 在 ONNX 中更高效）
            output_masks = F.interpolate(
                low_res_masks,
                (output_h, output_w),
                # 注意："bicubic" 在 ONNX 上效率较低
                mode="bilinear",
            )
            output_masks = torch.reshape(
                output_masks,
                (batch_size, max_num_queries, num_predictions, output_h, output_w),
            )
        else:
            # 不上采样，保留低分辨率结果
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
        # 6) 重塑 IoU 预测形状
        iou_predictions = torch.reshape(
            iou_predictions, (batch_size, max_num_queries, num_predictions)
        )
        return output_masks, iou_predictions, low_res_masks


# ── 仅编码器的 ONNX 包装类 ─────────────────────────────────────────────
class OnnxEfficientSamEncoder(OnnxEfficientSam):
    """
    只导出图像编码器：图片 -> 图像嵌入。
    常用于"先编码、后多次提示"的交互式场景，能避免重复编码。
    """
    def forward(self, batched_images: torch.Tensor):
        # 直接复用原模型的 get_image_embeddings 函数
        return self.model.get_image_embeddings(batched_images)


# ── 仅解码器的 ONNX 包装类 ─────────────────────────────────────────────
class OnnxEfficientSamDecoder(OnnxEfficientSam):
    """
    只导出掩码解码器：图像嵌入+提示 -> mask+IoU。
    与编码器配合使用，实现"编码一次、解码多次"的交互式分割流程。
    """
    def forward(
        self, image_embeddings, batched_points, batched_point_labels, orig_im_size
    ):
        """
        参数:
          image_embeddings:    编码器输出 [B, C, H_e, W_e]
          batched_points:      提示点坐标
          batched_point_labels: 提示点标签
          orig_im_size:        原始图片尺寸 [H, W]，用于输出 mask 上采样
        """
        return self.predict_masks(
            image_embeddings=image_embeddings,
            batched_points=batched_points,
            batched_point_labels=batched_point_labels,
            multimask_output=True,
            # 提示点坐标系是原图，所以输入尺寸就是原图尺寸
            input_h=orig_im_size[0],
            input_w=orig_im_size[1],
            # 同时也按原图尺寸输出
            output_h=orig_im_size[0],
            output_w=orig_im_size[1],
        )
