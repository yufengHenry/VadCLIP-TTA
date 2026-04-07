#!/usr/bin/env python3
"""
修复模型以支持CPU模式运行
"""

import os
import re

# 要修复的文件
layers_file = "src/utils/layers.py"
model_file = "src/model.py"

print("修复CPU模式支持...")

# 修复1: layers.py 中的硬编码cuda
if os.path.exists(layers_file):
    with open(layers_file, 'r', encoding='utf-8') as f:
        content = f.read()

    # 替换 to('cuda') 为 to(device)
    original = content
    content = re.sub(r"\.to\('cuda'\)", ".to(device)", content)
    content = re.sub(r'\.to\("cuda"\)', ".to(device)", content)

    if content != original:
        with open(layers_file, 'w', encoding='utf-8') as f:
            f.write(content)
        print("  [OK] 修复了 " + layers_file)
    else:
        print("  [SKIP] " + layers_file + " 无需修复")
else:
    print("  [ERR] 找不到 " + layers_file)

# 修复2: model.py 中的硬编码cuda
if os.path.exists(model_file):
    with open(model_file, 'r', encoding='utf-8') as f:
        content = f.read()

    # 检查是否有硬编码cuda
    if "'cuda'" in content or '"cuda"' in content:
        original = content
        content = re.sub(r"\.to\('cuda'\)", ".to(device)", content)
        content = re.sub(r'\.to\("cuda"\)', ".to(device)", content)

        with open(model_file, 'w', encoding='utf-8') as f:
            f.write(content)
        print("  [OK] 修复了 " + model_file)
    else:
        print("  [SKIP] " + model_file + " 无需修复")
else:
    print("  [ERR] 找不到 " + model_file)

print("\n修复完成！现在可以使用CPU模式运行了。")
print("\n测试命令：")
print("  python src/visualize_false_positives.py --test_mode --max_videos 3 --output_dir test_cpu")
