#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
使用VadCLIP预训练模型从原始CLIP特征中提取增强特征

功能：
1. 加载VadCLIP预训练模型（CLIPVAD）
2. 读取原始CLIP特征文件（.npy）
3. 处理长视频（超过256帧的分段处理）
4. 使用encode_video提取增强特征
5. 保存增强特征为新的.npy文件

使用方法：
    python extract_enhanced_features.py \
        --video_name "v=0yHBkMBE8r4__#1_label_B1-0-0" \
        --feature_dir "features/test/XDTestClipFeatures" \
        --model_path "model/model_xd.pth" \
        --output_dir "features/enhanced"
"""

import argparse
import os
import sys
import glob
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

# 添加项目路径
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.model import CLIPVAD
from src.utils.tools import get_prompt_text


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='使用VadCLIP提取增强特征')

    # 输入输出参数
    parser.add_argument('--video_name', type=str, required=True,
                       help='视频名称（不包含.npy后缀）')
    parser.add_argument('--feature_dir', type=str,
                       default='features/test/XDTestClipFeatures',
                       help='原始CLIP特征文件目录')
    parser.add_argument('--output_dir', type=str,
                       default='features/enhanced',
                       help='增强特征输出目录')

    # 模型参数
    parser.add_argument('--model_path', type=str,
                       default='model/model_xd.pth',
                       help='VadCLIP预训练模型权重路径')
    parser.add_argument('--device', type=str,
                       default='auto',
                       help='计算设备 (cuda/cpu/auto)')

    # 模型架构参数（与xd_option.py保持一致）
    parser.add_argument('--classes_num', type=int, default=7,
                       help='类别数 (XD: 7, UCF: 14)')
    parser.add_argument('--embed_dim', type=int, default=512,
                       help='嵌入维度')
    parser.add_argument('--visual_length', type=int, default=256,
                       help='最大视觉序列长度')
    parser.add_argument('--visual_width', type=int, default=512,
                       help='视觉特征维度')
    parser.add_argument('--visual_head', type=int, default=1,
                       help='注意力头数 (XD: 1, UCF: 2)')
    parser.add_argument('--visual_layers', type=int, default=1,
                       help='Transformer层数 (XD: 1, UCF: 2)')
    parser.add_argument('--attn_window', type=int, default=64,
                       help='注意力窗口大小 (XD: 64, UCF: 8)')
    parser.add_argument('--prompt_prefix', type=int, default=10,
                       help='文本提示前缀长度')
    parser.add_argument('--prompt_postfix', type=int, default=10,
                       help='文本提示后缀长度')

    return parser.parse_args()


def load_vadclip_model(args):
    """
    加载VadCLIP预训练模型

    Args:
        args: 命令行参数

    Returns:
        model: 加载好的CLIPVAD模型
        device: 计算设备
    """
    # 确定计算设备
    if args.device == 'auto':
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print(f"使用设备: {device}")

    # 创建CLIPVAD模型
    print("创建CLIPVAD模型...")
    model = CLIPVAD(
        num_class=args.classes_num,
        embed_dim=args.embed_dim,
        visual_length=args.visual_length,
        visual_width=args.visual_width,
        visual_head=args.visual_head,
        visual_layers=args.visual_layers,
        attn_window=args.attn_window,
        prompt_prefix=args.prompt_prefix,
        prompt_postfix=args.prompt_postfix,
        device=device
    )

    # 加载预训练权重
    print(f"加载模型权重: {args.model_path}")
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"模型文件不存在: {args.model_path}")

    model_param = torch.load(args.model_path, map_location=device)
    model.load_state_dict(model_param)

    # 设置为评估模式
    model.to(device)
    model.eval()

    print("模型加载完成！")

    return model, device


def load_raw_clip_features(video_name, feature_dir):
    """
    加载原始CLIP特征文件

    文件命名规则:
    - 单个片段: video_name__0.npy
    - 多个片段: video_name__0.npy, video_name__1.npy, ...

    Args:
        video_name: 视频名称（如 "v=0yHBkMBE8r4__#1_label_B1-0-0"）
        feature_dir: 特征文件目录

    Returns:
        features: 拼接后的特征数组 [N, 512]
        num_segments: 片段数量
    """
    # 构建搜索模式
    search_pattern = os.path.join(feature_dir, f"{video_name}__*.npy")
    feature_files = sorted(glob.glob(search_pattern))

    if not feature_files:
        raise FileNotFoundError(f"找不到特征文件: {search_pattern}")

    print(f"找到 {len(feature_files)} 个特征文件片段:")
    for f in feature_files:
        print(f"  - {os.path.basename(f)}")

    # 加载并拼接所有片段
    features_list = []
    for feat_file in feature_files:
        feat = np.load(feat_file)
        # 确保是2D数组 [n_frames, 512]
        if len(feat.shape) == 1:
            feat = feat.reshape(1, -1)
        features_list.append(feat)
        print(f"  加载 {os.path.basename(feat_file)}: shape={feat.shape}")

    # 拼接所有特征
    features = np.vstack(features_list)
    print(f"\n[信息] 合并后的特征 shape: {features.shape}")
    print(f"[信息] 总帧数: {features.shape[0]}")

    return features, len(feature_files)


def split_long_sequence(features, max_length=256):
    """
    将长序列分割成多个固定长度的片段

    分割策略（与xd_test.py保持一致）:
    - 如果总长度 <= max_length: 不分割
    - 如果总长度 > max_length: 分成多个片段，每个片段长度不超过max_length

    Args:
        features: 输入特征 [N, 512]
        max_length: 最大序列长度（默认256）

    Returns:
        segments: 分割后的特征列表，每个元素shape为 [min(N, max_length), 512]
        lengths: 每个片段的实际长度列表
    """
    total_length = features.shape[0]

    if total_length <= max_length:
        # 不需要分割
        return [features], [total_length]

    # 需要分割
    segments = []
    lengths = []

    remaining = total_length
    start_idx = 0

    while remaining > 0:
        # 计算当前片段的长度
        cur_length = min(max_length, remaining)

        # 提取当前片段
        segment = features[start_idx:start_idx + cur_length]
        segments.append(segment)
        lengths.append(cur_length)

        # 更新索引和剩余长度
        start_idx += cur_length
        remaining -= cur_length

    print(f"[信息] 长序列分割: {total_length}帧 -> {len(segments)}个片段")
    for i, (seg, length) in enumerate(zip(segments, lengths)):
        print(f"  片段{i}: shape={seg.shape}, 长度={length}")

    return segments, lengths


def extract_enhanced_features(model, features, device, max_length=256):
    """
    使用VadCLIP模型提取增强特征

    处理流程:
    1. 如果特征长度超过max_length，分割成多个片段
    2. 对每个片段，使用encode_video提取增强特征
    3. 拼接所有片段的增强特征

    Args:
        model: 加载好的CLIPVAD模型
        features: 原始CLIP特征 [N, 512]
        device: 计算设备
        max_length: 最大序列长度

    Returns:
        enhanced_features: 增强特征 [N, 512]
    """
    print("\n开始提取增强特征...")

    # 1. 分割长序列
    segments, lengths = split_long_sequence(features, max_length)

    # 2. 对每个片段提取增强特征
    enhanced_segments = []

    with torch.no_grad():
        for seg_idx, (segment, length) in enumerate(zip(segments, lengths)):
            print(f"\n处理片段 {seg_idx + 1}/{len(segments)}...")

            # 转换为tensor并添加batch维度
            # segment shape: [length, 512] -> [1, length, 512]
            visual = torch.from_numpy(segment).float().unsqueeze(0).to(device)

            # 创建padding mask
            # padding_mask: [1, length], False表示有效位置
            padding_mask = torch.zeros(1, length, dtype=torch.bool).to(device)

            # 创建lengths tensor
            lengths_tensor = torch.tensor([length], dtype=torch.long).to(device)

            print(f"  输入形状: visual={visual.shape}, padding_mask={padding_mask.shape}")
            print(f"  序列长度: {length}")

            # 调用encode_video提取增强特征
            enhanced = model.encode_video(visual, padding_mask, lengths_tensor)

            print(f"  输出形状: {enhanced.shape}")

            # 移除batch维度并转换为numpy
            # enhanced shape: [1, length, 512] -> [length, 512]
            enhanced = enhanced.squeeze(0).cpu().numpy()

            enhanced_segments.append(enhanced)

    # 3. 拼接所有片段
    if len(enhanced_segments) == 1:
        enhanced_features = enhanced_segments[0]
    else:
        enhanced_features = np.vstack(enhanced_segments)

    print(f"\n[完成] 增强特征提取完成")
    print(f"[信息] 输入特征形状: {features.shape}")
    print(f"[信息] 输出特征形状: {enhanced_features.shape}")

    return enhanced_features


def main():
    """主函数"""
    # 解析命令行参数
    args = parse_args()

    print("="*70)
    print("VadCLIP增强特征提取")
    print("="*70)
    print(f"视频名称: {args.video_name}")
    print(f"特征目录: {args.feature_dir}")
    print(f"输出目录: {args.output_dir}")
    print(f"模型路径: {args.model_path}")
    print("="*70)

    # 1. 加载VadCLIP模型
    model, device = load_vadclip_model(args)

    # 2. 加载原始CLIP特征
    print("\n" + "="*70)
    print("加载原始CLIP特征...")
    print("="*70)
    try:
        raw_features, num_segments = load_raw_clip_features(
            args.video_name,
            args.feature_dir
        )
    except FileNotFoundError as e:
        print(f"[错误] {e}")
        return 1

    # 3. 提取增强特征
    print("\n" + "="*70)
    print("提取增强特征...")
    print("="*70)
    enhanced_features = extract_enhanced_features(
        model,
        raw_features,
        device,
        max_length=args.visual_length
    )

    # 4. 保存增强特征
    print("\n" + "="*70)
    print("保存增强特征...")
    print("="*70)

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 构建输出文件名
    output_filename = f"{args.video_name}_enhanced.npy"
    output_path = os.path.join(args.output_dir, output_filename)

    # 保存为numpy文件
    np.save(output_path, enhanced_features)

    print(f"[成功] 增强特征已保存: {output_path}")
    print(f"[信息] 特征形状: {enhanced_features.shape}")
    print(f"[信息] 数据类型: {enhanced_features.dtype}")

    # 保存元信息
    meta_filename = f"{args.video_name}_enhanced_meta.txt"
    meta_path = os.path.join(args.output_dir, meta_filename)

    with open(meta_path, 'w') as f:
        f.write(f"# VadCLIP增强特征提取元信息\n")
        f.write(f"# 视频名称: {args.video_name}\n")
        f.write(f"# 提取时间: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"\n")
        f.write(f"原始特征:\n")
        f.write(f"  形状: {raw_features.shape}\n")
        f.write(f"  片段数: {num_segments}\n")
        f.write(f"\n")
        f.write(f"增强特征:\n")
        f.write(f"  形状: {enhanced_features.shape}\n")
        f.write(f"  数据类型: {enhanced_features.dtype}\n")
        f.write(f"\n")
        f.write(f"模型参数:\n")
        f.write(f"  visual_length: {args.visual_length}\n")
        f.write(f"  visual_width: {args.visual_width}\n")
        f.write(f"  visual_head: {args.visual_head}\n")
        f.write(f"  visual_layers: {args.visual_layers}\n")
        f.write(f"  attn_window: {args.attn_window}\n")

    print(f"[成功] 元信息已保存: {meta_path}")

    print("\n" + "="*70)
    print("处理完成！")
    print("="*70)

    return 0


if __name__ == '__main__':
    sys.exit(main())
