# Onnx export code is from [labelme annotation tool](https://github.com/labelmeai/efficient-sam). Huge thanks to Kentaro Wada.

"""
EfficientSAM ONNX 推理示例

功能概述：
    本脚本演示如何加载已导出为 ONNX 格式的 EfficientSAM 模型，
    并对图片执行交互式分割。ONNX 格式的模型可以脱离 PyTorch 部署，
    便于在 C++/C#/移动端等环境中运行。

数据流：
    ┌────────────────┐    ONNX Runtime     ┌──────────────────┐
    │ 输入图片+提示  │ ─────────────────→  │  efficient_sam   │
    └────────────────┘                      │     _vitt.onnx   │
                                           └────────┬─────────┘
                                                    │ 预测 mask
                                                    ▼
                                           阈值二值化 + imgviz 保存
"""

import numpy as np                  # 数值计算
import torch                         # 仅为兼容部分类型标注，可选依赖

import imgviz                       # 用于保存可视化结果（带 colormap 的 mask）
import onnxruntime                  # ONNX 推理引擎
import time                          # 用于测量编码/解码耗时
from PIL import Image                # 用于读取输入图片


# ── 使用 ONNX 模型进行推理 ───────────────────────────────────────────────
def predict_onnx(input_image, input_points, input_labels):
    """
    调用导出的 ONNX 模型进行预测并保存二值化掩码图。

    支持两种推理模式：
        1) 端到端模式：直接加载完整模型（编码器+解码器合一的 efficient_sam_vitt.onnx）
        2) 拆分模式：分别加载编码器和解码器（efficient_sam_vitt_encoder.onnx + efficient_sam_vitt_decoder.onnx）

    参数:
      input_image:  输入图片，形状 [1, 3, H, W]，已归一化到 0~1
      input_points: 点击点坐标，形状 [1, num_queries, num_points, 2]
      input_labels: 点击点标签，形状 [1, num_queries, num_points]
    """
    if 0:
        # ── 端到端 ONNX 推理（被 if 0 关闭，仅作参考） ─────────────────
        # 直接加载编码器+解码器合并的 ONNX 模型，一次性完成推理
        inference_session = onnxruntime.InferenceSession(
            "weights/efficient_sam_vitt.onnx"
        )
        (
            predicted_logits,
            predicted_iou,
            predicted_lowres_logits,
        ) = inference_session.run(
            output_names=None,
            input_feed={
                "batched_images": input_image,
                "batched_point_coords": input_points,
                "batched_point_labels": input_labels,
            },
        )
    else:
        # ── 拆分 ONNX 推理（编码器、解码器分别加载） ─────────────────
        # 先加载并运行编码器，从图片中提取图像嵌入（image embeddings）
        # 由于一张图片只需编码一次，编码结果可以反复用于不同的提示，
        # 拆分推理在实际应用中通常更快、更节省资源。
        inference_session = onnxruntime.InferenceSession(
            "weights/efficient_sam_vitt_encoder.onnx"
        )
        t_start = time.time()
        # 编码器只接受 batched_images 一个输入，输出图像嵌入
        image_embeddings, = inference_session.run(
            output_names=None,
            input_feed={
                "batched_images": input_image,
            },
        )
        # 打印编码器单次推理耗时，便于性能调优
        print("encoder time", time.time() - t_start)

        # 接着加载并运行解码器，将图像嵌入和提示作为输入，输出 mask
        inference_session = onnxruntime.InferenceSession(
            "weights/efficient_sam_vitt_decoder.onnx"
        )
        t_start = time.time()
        (
            predicted_logits,
            predicted_iou,
            predicted_lowres_logits,
        ) = inference_session.run(
            output_names=None,
            input_feed={
                "image_embeddings": image_embeddings,
                "batched_point_coords": input_points,
                "batched_point_labels": input_labels,
                # 原始图像尺寸，int64 类型，解码器需要它来把低分辨率 mask 上采样
                "orig_im_size": np.array(input_image.shape[2:], dtype=np.int64),
            },
        )
        # 打印解码器单次推理耗时
        print("decoder time", time.time() - t_start)
    # 取第一个 mask（batch=0, query=0, candidate=0），以阈值 0 得到二值化结果
    mask = predicted_logits[0, 0, 0, :, :] >= 0
    # 使用 imgviz 将二值 mask 存为带颜色的 PNG 图片
    imgviz.io.imsave(f"figs/examples/dogs_onnx_mask.png", mask)


# ── 主函数：构造输入并触发推理 ──────────────────────────────────────────
def main():
    # 读取示例图片为 numpy 数组（H x W x C，uint8）
    image = np.array(Image.open("figs/examples/dogs.jpg"))

    # 预处理：
    # 1) 转置为 (C, H, W) 格式
    # 2) 增加 batch 维度
    # 3) 转为 float32 并除以 255 归一化到 [0, 1]
    input_image = image.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    # 构造两个前景点 (580,350)、(650,350)
    # 形状说明：[batch_size, num_queries, num_points, 2] -> [1, 1, 2, 2]
    input_points = np.array([[[[580, 350], [650, 350]]]], dtype=np.float32)
    # 对应标签：均为 1（前景正样本点）
    # 形状说明：[batch_size, num_queries, num_points] -> [1, 1, 2]
    input_labels = np.array([[[1, 1]]], dtype=np.float32)

    # 调用 ONNX 推理并保存结果
    predict_onnx(input_image, input_points, input_labels)


# 脚本入口保护
if __name__ == "__main__":
    main()
