#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
测试VadCLIP增强特征提取
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import numpy as np
import torch
from src.model import CLIPVAD

def test_model_loading():
    """测试模型加载"""
    print("=" * 70)
    print("测试1: 模型加载")
    print("=" * 70)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")

    # 创建模型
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

    # 加载权重
    model_path = "model/model_xd.pth"
    print(f"加载模型权重: {model_path}")

    if not os.path.exists(model_path):
        print(f"[错误] 模型文件不存在: {model_path}")
        return False

    model_param = torch.load(model_path, map_location=device)
    model.load_state_dict(model_param)
    model.to(device)
    model.eval()

    print("[成功] 模型加载完成！")
    return True, model, device


def test_feature_loading():
    """测试特征加载"""
    print("\n" + "=" * 70)
    print("测试2: 特征加载")
    print("=" * 70)

    video_name = "v=0yHBkMBE8r4__#1_label_B1-0-0"
    feature_dir = "features/test/XDTestClipFeatures"

    # 搜索特征文件
    import glob
    search_pattern = os.path.join(feature_dir, f"{video_name}__*.npy")
    feature_files = sorted(glob.glob(search_pattern))

    if not feature_files:
        print(f"[错误] 找不到特征文件: {search_pattern}")
        return False

    print(f"找到 {len(feature_files)} 个特征文件片段:")

    # 加载所有片段
    features_list = []
    for feat_file in feature_files:
        feat = np.load(feat_file)
        if len(feat.shape) == 1:
            feat = feat.reshape(1, -1)
        features_list.append(feat)
        print(f"  - {os.path.basename(feat_file)}: shape={feat.shape}")

    # 拼接
    features = np.vstack(features_list)
    print(f"\n[成功] 合并后的特征 shape: {features.shape}")

    return True, features


def test_encode_video(model, features, device):
    """测试encode_video特征提取"""
    print("\n" + "=" * 70)
    print("测试3: encode_video特征提取")
    print("=" * 70)

    max_length = 256

    # 分割长序列
    total_length = features.shape[0]

    if total_length <= max_length:
        segments = [features]
        lengths = [total_length]
    else:
        # 分割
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

    print(f"序列长度: {total_length} -> 分割为 {len(segments)} 个片段")

    # 提取增强特征
    enhanced_segments = []

    with torch.no_grad():
        for seg_idx, (segment, length) in enumerate(zip(segments, lengths)):
            print(f"\n处理片段 {seg_idx + 1}/{len(segments)}...")

            # 转换为tensor
            visual = torch.from_numpy(segment).float().unsqueeze(0).to(device)

            # 创建padding mask
            padding_mask = torch.zeros(1, length, dtype=torch.bool).to(device)

            # 创建lengths tensor
            lengths_tensor = torch.tensor([length], dtype=torch.long).to(device)

            print(f"  输入: visual={visual.shape}, length={length}")

            # 提取增强特征
            enhanced = model.encode_video(visual, padding_mask, lengths_tensor)

            print(f"  输出: {enhanced.shape}")

            # 转换为numpy
            enhanced = enhanced.squeeze(0).cpu().numpy()
            enhanced_segments.append(enhanced)

    # 拼接所有片段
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
    print("=" * 70)
    print("VadCLIP增强特征提取测试")
    print("=" * 70)

    # 测试1: 模型加载
    result = test_model_loading()
    if not result[0]:
        print("\n[错误] 模型加载失败，退出测试")
        return 1
    _, model, device = result

    # 测试2: 特征加载
    result = test_feature_loading()
    if not result[0]:
        print("\n[错误] 特征加载失败，退出测试")
        return 1
    _, features = result

    # 测试3: 特征提取
    try:
        enhanced_features = test_encode_video(model, features, device)
    except Exception as e:
        print(f"\n[错误] 特征提取失败: {e}")
        import traceback
        traceback.print_exc()
        return 1

    print("\n" + "=" * 70)
    print("所有测试通过！")
    print("=" * 70)

    return 0


if __name__ == '__main__':
    sys.exit(main())
