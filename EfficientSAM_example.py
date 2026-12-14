# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

"""
EfficientSAM 模型推理示例

功能概述：
    本脚本演示如何使用 EfficientSAM 模型对图片进行交互式分割（prompt-based segmentation）。
    支持两种模型变体：
        - EfficientSAM-Ti（VIT-Tiny）：以 ViT-Tiny 作为图像编码器，速度更快
        - EfficientSAM-S（VIT-Small）：以 ViT-Small 作为图像编码器，精度更高

数据流：
    输入图片 ──→ 图像编码器 ──→ 图像嵌入(image_embeddings) ──┐
                                                             │
    点击坐标 (x,y) + 标签(正/负点) ──→ 提示编码器 ──→ 提示嵌入 ──┴──→ 掩码解码器
                                                                                │
                                                                       预测掩码 + IoU 分数
"""

# 从 efficient_sam 包中导入不同尺寸模型的构建函数
from efficient_sam.build_efficient_sam import build_efficient_sam_vitt, build_efficient_sam_vits
# from squeeze_sam.build_squeeze_sam import build_squeeze_sam

# 导入图像处理和深度学习相关依赖库
from PIL import Image                          # 用于读取和保存图片
from torchvision import transforms             # 提供 ToTensor 等常用图像变换
import torch                                   # PyTorch 深度学习框架
import numpy as np                             # 数值计算库
import zipfile                                 # 用于解压模型权重 zip 包


# 用一个字典统一存放不同变体的模型，方便后续循环处理
models = {}

# ── 构建 EfficientSAM-Ti（VIT-Tiny）模型 ──────────────────────────────────
# 加载 ViT-Tiny 编码器的轻量级模型，权重文件较小，可以直接读取
models['efficientsam_ti'] = build_efficient_sam_vitt()

# ── 构建 EfficientSAM-S（VIT-Small）模型 ──────────────────────────────────
# 由于 VIT-Small 的权重文件大于 100MB，仓库中以 zip 格式存储
# 此处先解压得到 efficient_sam_vits.pt，再加载模型
with zipfile.ZipFile("weights/efficient_sam_vits.pt.zip", 'r') as zip_ref:
    zip_ref.extractall("weights")
# 构建 EfficientSAM-S 模型
models['efficientsam_s'] = build_efficient_sam_vits()

# 以下为可选的 SqueezeSAM 模型（基于 UNet 的轻量级分割模型），目前已注释掉
# models['squeeze_sam'] = build_squeeze_sam()

# ── 加载输入图片 ────────────────────────────────────────────────────────
# 使用 PIL 读取图片，再转成 numpy 数组，便于后续可视化保存
sample_image_np = np.array(Image.open("figs/examples/dogs.jpg"))
# 将 numpy 数组（H x W x C，uint8）转换为 PyTorch 张量（C x H x W，float32，0~1）
sample_image_tensor = transforms.ToTensor()(sample_image_np)

# ── 构造提示（prompt）输入 ───────────────────────────────────────────────
# 在图中目标物体上指定若干个 (x, y) 坐标点作为正样本提示
# input_points 的形状含义：[batch=1, num_queries=1, num_points=2, 坐标维度=2]
# 这里给出两个点 (580,350) 和 (650,350)，提示模型在这两个位置之间存在目标
input_points = torch.tensor([[[[580, 350], [650, 350]]]])
# 对应每个点的标签：1 表示正样本（前景点），0 表示负样本（背景点）
# 这里两个点都为 1，即都是前景点
input_labels = torch.tensor([[[1, 1]]])

# ── 对两个模型分别执行推理 ────────────────────────────────────────────────
for model_name, model in models.items():
    print('Running inference using ', model_name)
    # 调用模型进行一次前向推理
    # sample_image_tensor[None, ...] 在最前面增加 batch 维度
    # 返回两个张量：
    #   - predicted_logits: 预测的掩码 logits，形状 [B, num_queries, num_masks, H, W]
    #   - predicted_iou: 预测的 IoU 分数，形状 [B, num_queries, num_masks]
    predicted_logits, predicted_iou = model(
        sample_image_tensor[None, ...],
        input_points,
        input_labels,
    )
    # 对 IoU 分数从大到小排序，得到排序后的索引
    sorted_ids = torch.argsort(predicted_iou, dim=-1, descending=True)
    # 沿着 dim=2（mask 维度）按排序索引重新排列 IoU 分数
    predicted_iou = torch.take_along_dim(predicted_iou, sorted_ids, dim=2)
    # 同样按照 IoU 排序顺序重新排列掩码 logits（需要扩展维度以对齐）
    predicted_logits = torch.take_along_dim(
        predicted_logits, sorted_ids[..., None, None], dim=2
    )
    # 此时掩码已经按照预测的 IoU 分数从大到小排序好了
    # 输出的维度说明：
    #   - 第 0 维：batch size（本例中只有 1 张图）
    #   - 第 1 维：生成的 mask 查询数量（本例中为 1）
    #   - 第 2 维：模型输出的候选 mask 数量
    #   - 第 3、4 维：原始输入图像的高和宽
    # 此示例仅取最靠前（IoU 最高）的那个 mask
    # 通过阈值 0 将 logits 划分为二值掩码：>= 0 的位置为前景（True）
    mask = torch.ge(predicted_logits[0, 0, 0, :, :], 0).cpu().detach().numpy()
    # 把二值掩码广播到 3 通道，与原图逐像素相乘，得到只保留目标区域的图像
    masked_image_np = sample_image_np.copy().astype(np.uint8) * mask[:,:,None]
    # 将可视化结果保存为 PNG 图片，文件名区分不同的模型
    Image.fromarray(masked_image_np).save(f"figs/examples/dogs_{model_name}_mask.png")
