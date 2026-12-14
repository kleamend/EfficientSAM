# ONNX export code is from [labelme annotation tool](https://github.com/labelmeai/efficient-sam). Huge thanks to Kentaro Wada.

"""
EfficientSAM ONNX 模型导出脚本

功能概述：
    将训练好的 EfficientSAM PyTorch 模型转换为 ONNX 格式，
    以便在 ONNX Runtime、TensorRT、OpenVINO 等高性能推理引擎中部署。
    同时导出 3 种形式的 ONNX 模型：
        1) 端到端：编码器+解码器合并（适用于一次性推理）
        2) 仅编码器（提取图像嵌入，可被多次复用）
        3) 仅解码器（基于图像嵌入响应不同提示，交互式分割常用）
"""

import onnxruntime                              # ONNX 推理引擎（用于导出后立即验证）
import torch                                     # PyTorch 深度学习框架

# 导入 EfficientSAM 不同尺寸的模型构建函数
from efficient_sam.build_efficient_sam import build_efficient_sam_vits
from efficient_sam.build_efficient_sam import build_efficient_sam_vitt

# 导入 onnx 包装的模型定义（见 onnx_models.py）
import onnx_models


# ── ONNX 通用导出函数 ────────────────────────────────────────────────────
def export_onnx(onnx_model, output, dynamic_axes, dummy_inputs, output_names):
    """
    通用 ONNX 导出逻辑，并立即使用 ONNX Runtime 验证导出的模型。

    参数:
      onnx_model:    待导出的 PyTorch 模型（通常为 onnx_models 中的包装类）
      output:        导出文件路径
      dynamic_axes:  描述动态维度的字典，例如 {"batched_images": {0: "batch", 2: "height", 3: "width"}}
      dummy_inputs:  假输入字典，键为输入名，值为示例 Tensor
      output_names:  导出模型输出节点的名称列表
    """
    # 以二进制写模式打开目标文件
    with open(output, "wb") as f:
        print(f"Exporting onnx model to {output}...")
        # 调用 PyTorch 官方 ONNX 导出接口
        # - export_params=True：将训练参数一并序列化
        # - opset_version=17：使用较新的 ONNX 算子集，支持更多算子
        # - do_constant_folding=True：常量折叠优化，提升推理速度
        torch.onnx.export(
            onnx_model,
            tuple(dummy_inputs.values()),
            f,
            export_params=True,
            verbose=False,
            opset_version=17,
            do_constant_folding=True,
            input_names=list(dummy_inputs.keys()),
            output_names=output_names,
            dynamic_axes=dynamic_axes,
        )

    # ── 加载刚导出的 ONNX 模型进行验证 ─────────────────────────────────
    inference_session = onnxruntime.InferenceSession(output)
    # 用 dummy_inputs 跑一次推理，验证模型结构是否正确
    output = inference_session.run(
        output_names=output_names,
        input_feed={k: v.numpy() for k, v in dummy_inputs.items()},
    )
    print(output_names)                       # 打印输出节点名称
    print([output_i.shape for output_i in output])  # 打印各输出张量的形状


# ── 导出端到端（编码器+解码器）的 EfficientSAM 模型 ─────────────────────
def export_onnx_esam(model, output):
    """
    将整个 EfficientSAM 模型（编码器+解码器）导出为单个 ONNX 文件。

    输入/输出维度说明：
      - batched_images:        [B, 3, H, W]
      - batched_point_coords:  [B, 1, N_points, 2]
      - batched_point_labels:  [B, 1, N_points]
      - output_masks:          [B, 1, num_predictions, H, W]
      - iou_predictions:       [B, 1, num_predictions]
    """
    # 用 OnnxEfficientSam 包装原模型，使其 forward 接口与 ONNX 一致
    onnx_model = onnx_models.OnnxEfficientSam(model=model)
    # 动态维度配置：batch、height、width、num_points 都可以变化
    dynamic_axes = {
        "batched_images": {0: "batch", 2: "height", 3: "width"},
        "batched_point_coords": {2: "num_points"},
        "batched_point_labels": {2: "num_points"},
    }
    # 构造 1920x1080 假输入，5 个提示点
    dummy_inputs = {
        "batched_images": torch.randn(1, 3, 1080, 1920, dtype=torch.float),
        "batched_point_coords": torch.randint(
            low=0, high=1080, size=(1, 1, 5, 2), dtype=torch.float
        ),
        "batched_point_labels": torch.randint(
            low=0, high=4, size=(1, 1, 5), dtype=torch.float
        ),
    }
    output_names = ["output_masks", "iou_predictions"]
    # 调用通用导出函数
    export_onnx(
        onnx_model=onnx_model,
        output=output,
        dynamic_axes=dynamic_axes,
        dummy_inputs=dummy_inputs,
        output_names=output_names,
    )


# ── 导出仅编码器的 EfficientSAM 模型 ───────────────────────────────────
def export_onnx_esam_encoder(model, output):
    """
    仅导出图像编码器部分：输入图片 -> 图像嵌入。
    适合只关心图片特征抽取、不需要交互式分割的场景。
    """
    onnx_model = onnx_models.OnnxEfficientSamEncoder(model=model)
    dynamic_axes = {
        "batched_images": {0: "batch", 2: "height", 3: "width"},
    }
    dummy_inputs = {
        "batched_images": torch.randn(1, 3, 1080, 1920, dtype=torch.float),
    }
    output_names = ["image_embeddings"]
    export_onnx(
        onnx_model=onnx_model,
        output=output,
        dynamic_axes=dynamic_axes,
        dummy_inputs=dummy_inputs,
        output_names=output_names,
    )


# ── 导出仅解码器的 EfficientSAM 模型 ───────────────────────────────────
def export_onnx_esam_decoder(model, output):
    """
    仅导出掩码解码器部分：图像嵌入+提示 -> 预测 mask+IoU。
    适合交互式分割：一图多次提示时无需重新计算编码器。
    """
    onnx_model = onnx_models.OnnxEfficientSamDecoder(model=model)
    dynamic_axes = {
        "image_embeddings": {0: "batch"},
        "batched_point_coords": {2: "num_points"},
        "batched_point_labels": {2: "num_points"},
    }
    # 编码器输出特征图尺寸 64x64，通道数 256
    dummy_inputs = {
        "image_embeddings": torch.randn(1, 256, 64, 64, dtype=torch.float),
        "batched_point_coords": torch.randint(
            low=0, high=1080, size=(1, 1, 5, 2), dtype=torch.float
        ),
        "batched_point_labels": torch.randint(
            low=0, high=4, size=(1, 1, 5), dtype=torch.float
        ),
        # 原图尺寸，用于上采样
        "orig_im_size": torch.tensor([1080, 1920], dtype=torch.long),
    }
    output_names = ["output_masks", "iou_predictions"]
    export_onnx(
        onnx_model=onnx_model,
        output=output,
        dynamic_axes=dynamic_axes,
        dummy_inputs=dummy_inputs,
        output_names=output_names,
    )


# ── 主函数：导出两个尺寸的 EfficientSAM 模型 ───────────────────────────
def main():
    # ── VIT-Tiny（更小、更快） ─────────────────────────────────────────
    # 端到端
    export_onnx_esam(
        model=build_efficient_sam_vitt(),
        output="weights/efficient_sam_vitt.onnx",
    )
    # 仅编码器
    export_onnx_esam_encoder(
        model=build_efficient_sam_vitt(),
        output="weights/efficient_sam_vitt_encoder.onnx",
    )
    # 仅解码器
    export_onnx_esam_decoder(
        model=build_efficient_sam_vitt(),
        output="weights/efficient_sam_vitt_decoder.onnx",
    )

    # ── VIT-Small（更大、更准） ────────────────────────────────────────
    # 端到端
    export_onnx_esam(
        model=build_efficient_sam_vits(),
        output="weights/efficient_sam_vits.onnx",
    )
    # 仅编码器
    export_onnx_esam_encoder(
        model=build_efficient_sam_vits(),
        output="weights/efficient_sam_vits_encoder.onnx",
    )
    # 仅解码器
    export_onnx_esam_decoder(
        model=build_efficient_sam_vits(),
        output="weights/efficient_sam_vits_decoder.onnx",
    )


# 脚本入口
if __name__ == "__main__":
    main()
