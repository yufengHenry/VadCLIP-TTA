#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
简化版VadCLIP增强特征提取脚本

使用方法:
    python extract_enhanced_features_simple.py \
        --video_name "v=0yHBkMBE8r4__#1_label_B1-0-0"
"""

import argparse
import os
import sys
import glob
import numpy as np
import torch

# 添加项目路径
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))


def parse_args():
    parser = argparse.ArgumentParser(description='提取VadCLIP增强特征')
    parser.add_argument('--video_name', type=str, required=True,
                       help='视频名称')
    parser.add_argument('--feature_dir', type=str,
                       default='D:/桌面/毕业设计/features/test/XDTestClipFeatures',
                       help='原始特征目录')
    parser.add_argument('--model_path', type=str,
                       default='model/model_xd.pth',
                       help='模型权重路径')
    parser.add_argument('--output_dir', type=str,
                       default='features/enhanced',
                       help='输出目录')
    parser.add_argument('--device', type=str,
                       default='cpu',
                       help='计算设备 (cuda/cpu)')
    parser.add_argument('--first_only', action='store_true',
                       help='仅使用第一个特征片段（__0.npy）')
    return parser.parse_args()


def load_model(model_path, device):
    """加载VadCLIP模型"""
    from src.model import CLIPVAD

    print(f"创建CLIPVAD模型...")
    model = CLIPVAD(
        num_class=7,
        embed_dim=512,
        visual_length=256,
        visual_width=512,
        visual_head=1,
        visual_layers=1,
        attn_window=64,
        prompt_prefix=10,
        prompt_postfix=10,
        device=device
    )

    print(f"加载模型权重: {model_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")

    state_dict = torch.load(model_path, map_location=device)

    # 加载权重，忽略不匹配的键
    model_keys = set(model.state_dict().keys())
    loaded_keys = set(state_dict.keys())

    # 检查是否有缺失或多余的键
    missing_keys = model_keys - loaded_keys
    unexpected_keys = loaded_keys - model_keys

    if missing_keys:
        print(f"警告: 缺失的键 ({len(missing_keys)}个):")
        for k in list(missing_keys)[:10]:
            print(f"  - {k}")

    if unexpected_keys:
        print(f"警告: 多余的键 ({len(unexpected_keys)}个):")
        for k in list(unexpected_keys)[:10]:
            print(f"  - {k}")

    # 只加载匹配的键
    filtered_state_dict = {k: v for k, v in state_dict.items() if k in model_keys}
    model.load_state_dict(filtered_state_dict, strict=False)

    model.to(device)
    model.eval()

    print(f"[成功] 模型加载完成！")
    print(f"  加载的键数: {len(filtered_state_dict)}/{len(model_keys)}")

    return model


def load_features(video_name, feature_dir, first_only=False):
    """加载原始CLIP特征"""
    if first_only:
        # 只加载第一个片段
        first_file = os.path.join(feature_dir, f"{video_name}__0.npy")
        if not os.path.exists(first_file):
            raise FileNotFoundError(f"找不到第一个特征文件: {first_file}")
        feature_files = [first_file]
        print("仅加载第一个特征片段 (__0.npy)")
    else:
        # 加载所有片段（原始行为）
        search_pattern = os.path.join(feature_dir, f"{video_name}__*.npy")
        feature_files = sorted(glob.glob(search_pattern))
        if not feature_files:
            raise FileNotFoundError(f"找不到特征文件: {search_pattern}")
        print(f"找到 {len(feature_files)} 个特征文件片段")

    features_list = []
    for feat_file in feature_files:
        feat = np.load(feat_file)
        if len(feat.shape) == 1:
            feat = feat.reshape(1, -1)
        features_list.append(feat)

    features = np.vstack(features_list)
    print(f"[成功] 合并后的特征 shape: {features.shape}")

    return features


def extract_features(model, features, device, max_length=256):
    """提取增强特征"""
    print("\n开始提取增强特征...")

    total_length = features.shape[0]

    # 分割长序列
    if total_length <= max_length:
        segments = [features]
        lengths = [total_length]
    else:
        segments = []
        lengths = []
        remaining = total_length
        start_idx = 0

        while remaining > 0:
            cur_length = min(max_length, remaining)
            segment = features[start_idx:start_idx + cur_length]
            segments.append(segment)
            lengths.append(cur_length)
            start_idx += cur_length
            remaining -= cur_length

    print(f"序列分割: {total_length}帧 -> {len(segments)}个片段")

    # 提取增强特征
    enhanced_segments = []

    with torch.no_grad():
        for seg_idx, (segment, length) in enumerate(zip(segments, lengths)):
            print(f"\n处理片段 {seg_idx + 1}/{len(segments)}...")

            # 如果片段长度不足256，需要padding到256
            if length < 256:
                padding_size = 256 - length
                padding = np.zeros((padding_size, 512), dtype=segment.dtype)
                segment_padded = np.vstack([segment, padding])
            else:
                segment_padded = segment

            visual = torch.from_numpy(segment_padded).float().unsqueeze(0).to(device)
            padding_mask = torch.zeros(1, 256, dtype=torch.bool).to(device)
            # 将实际长度部分标记为True（需要mask的位置）
            if length < 256:
                padding_mask[0, length:] = True
            lengths_tensor = torch.tensor([length], dtype=torch.long).to(device)

            print(f"  输入: visual={visual.shape}, length={length}")

            enhanced = model.encode_video(visual, padding_mask, lengths_tensor)

            print(f"  输出: {enhanced.shape}")

            # 只取实际长度的帧，去掉padding部分
            enhanced = enhanced[0, :length].cpu().numpy()
            print(f"  截取后: {enhanced.shape}")
            enhanced_segments.append(enhanced)

    # 拼接
    if len(enhanced_segments) == 1:
        enhanced_features = enhanced_segments[0]
    else:
        enhanced_features = np.vstack(enhanced_segments)

    print(f"\n[成功] 增强特征提取完成")
    print(f"  输入: {features.shape}")
    print(f"  输出: {enhanced_features.shape}")

    return enhanced_features


def main():
    """主函数"""
    args = parse_args()

    print("=" * 70)
    print("VadCLIP增强特征提取")
    print("=" * 70)
    print(f"视频名称: {args.video_name}")
    print(f"特征目录: {args.feature_dir}")
    print(f"模型路径: {args.model_path}")
    print(f"输出目录: {args.output_dir}")
    print(f"仅用第一片段: {args.first_only}")
    print("=" * 70)

    # 确定设备
    if args.device == 'auto':
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print(f"\n使用设备: {device}")

    try:
        # 1. 加载模型
        model = load_model(args.model_path, device)

        # 2. 加载特征
        features = load_features(args.video_name, args.feature_dir, args.first_only)

        # 3. 提取增强特征
        enhanced_features = extract_features(model, features, device)

        # 4. 保存结果
        os.makedirs(args.output_dir, exist_ok=True)

        output_filename = f"{args.video_name}_enhanced.npy"
        output_path = os.path.join(args.output_dir, output_filename)

        np.save(output_path, enhanced_features)

        print("\n" + "=" * 70)
        print("处理完成！")
        print("=" * 70)
        print(f"输出文件: {output_path}")
        print(f"特征形状: {enhanced_features.shape}")
        print(f"数据类型: {enhanced_features.dtype}")

        return 0

    except Exception as e:
        print(f"\n[错误] {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
