#!/usr/bin/env python
"""简化版测试 - 验证特征提取流程"""

import sys
import os
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

print("=" * 70)
print("简化版特征提取测试")
print("=" * 70)

# 1. 加载模型
print("\n1. 加载模型...")
from src.model import CLIPVAD

device = "cpu"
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
print(f"  加载权重: {model_path}")
state_dict = torch.load(model_path, map_location=device)

# 过滤不匹配的键
model_keys = set(model.state_dict().keys())
loaded_keys = set(state_dict.keys())
filtered_dict = {k: v for k, v in state_dict.items() if k in model_keys}

print(f"  模型键数: {len(model_keys)}")
print(f"  权重键数: {len(state_dict)}")
print(f"  匹配键数: {len(filtered_dict)}")

model.load_state_dict(filtered_dict, strict=False)
model.eval()
print("  [成功] 模型加载完成")

# 2. 加载特征
print("\n2. 加载特征...")
video_name = "v=0yHBkMBE8r4__#1_label_B1-0-0"
feature_file = f"features/test/XDTestClipFeatures/{video_name}__0.npy"

features = np.load(feature_file)
print(f"  特征文件: {feature_file}")
print(f"  原始形状: {features.shape}")

if len(features.shape) == 1:
    features = features.reshape(1, -1)
    print(f"  调整后形状: {features.shape}")

# 3. 提取增强特征
print("\n3. 提取增强特征...")
visual = torch.from_numpy(features).float().unsqueeze(0).to(device)
length = features.shape[0]
padding_mask = torch.zeros(1, length, dtype=torch.bool).to(device)
lengths_tensor = torch.tensor([length], dtype=torch.long).to(device)

print(f"  输入: visual={visual.shape}, length={length}")

with torch.no_grad():
    enhanced = model.encode_video(visual, padding_mask, lengths_tensor)

print(f"  输出: {enhanced.shape}")

# 转换为numpy
enhanced_features = enhanced.squeeze(0).cpu().numpy()

print("\n" + "=" * 70)
print("特征提取完成!")
print("=" * 70)
print(f"输入特征: {features.shape}")
print(f"输出特征: {enhanced_features.shape}")
print(f"数据类型: {enhanced_features.dtype}")

# 保存测试
output_file = f"test_enhanced_{video_name}.npy"
np.save(output_file, enhanced_features)
print(f"\n测试文件已保存: {output_file}")
