#!/usr/bin/env python3
"""
智能分析脚本 - 根据硬件自动选择最佳模式
"""

import os
import sys
import subprocess

def check_gpu():
    """检查是否有GPU"""
    try:
        import torch
        return torch.cuda.is_available()
    except:
        return False

def check_model():
    """检查模型文件是否存在"""
    return os.path.exists('model/model_xd.pth')

def main():
    print("=" * 60)
    print("XD-Violence 误检分析 - 智能模式选择")
    print("=" * 60)

    has_gpu = check_gpu()
    has_model = check_model()

    print(f"\n硬件检测:")
    print(f"  - GPU可用: {'是' if has_gpu else '否 (使用CPU)'}")
    print(f"  - 模型文件: {'已找到' if has_model else '未找到'}")

    # 模式选择
    if not has_model:
        print("\n[!] 未找到模型文件 model/model_xd.pth")
        print("    将使用模拟模式运行（结果随机，仅用于测试）")
        mode = 'simulation'
    elif has_gpu:
        print("\n[✓] 检测到GPU，可以使用真实模型进行高速计算")
        choice = input("    选择模式: [1]真实模型(准确) [2]模拟模式(快速测试) 默认[1]: ").strip()
        mode = 'real' if choice in ['', '1'] else 'simulation'
    else:
        print("\n[!] 未检测到GPU，使用CPU运行真实模型会非常慢")
        print("    预计: 3-10分钟/视频")
        print("\n    推荐选项:")
        print("    [1] 模拟模式 - 快速测试脚本功能 (几秒完成)")
        print("    [2] 真实模型 - 准确分析但很慢 (仅处理少量视频)")
        print("    [3] 分批处理 - 处理所有视频但分多次运行")

        choice = input("\n    请选择 [1/2/3] 默认[1]: ").strip()

        if choice == '2':
            mode = 'real_cpu'
        elif choice == '3':
            mode = 'batch'
        else:
            mode = 'simulation'

    # 执行对应模式
    print(f"\n启动模式: {mode}")
    print("-" * 60)

    if mode == 'simulation':
        cmd = [
            sys.executable, 'src/visualize_false_positives.py',
            '--test_mode',
            '--max_videos', '10',
            '--output_dir', 'output_simulation'
        ]
        print("命令:", ' '.join(cmd))
        subprocess.run(cmd)

    elif mode == 'real':
        max_videos = input("要处理多少个视频? [默认10]: ").strip() or '10'
        cmd = [
            sys.executable, 'src/visualize_false_positives.py',
            '--max_videos', max_videos,
            '--output_dir', 'output_real'
        ]
        print("命令:", ' '.join(cmd))
        subprocess.run(cmd)

    elif mode == 'real_cpu':
        print("\n警告: CPU运行真实模型非常慢！")
        max_videos = input("建议只处理1-3个视频，请输入数量 [默认2]: ").strip() or '2'
        cmd = [
            sys.executable, 'src/visualize_false_positives.py',
            '--max_videos', max_videos,
            '--output_dir', 'output_real_cpu',
            '--device', 'cpu'
        ]
        print("命令:", ' '.join(cmd))
        print("\n按Enter开始运行（这可能需要几分钟）...")
        input()
        subprocess.run(cmd)

    elif mode == 'batch':
        print("\n分批处理模式")
        print("建议每批处理10-20个视频，你可以多次运行此脚本")
        batch_num = input("这是第几批? [1]: ").strip() or '1'
        start_idx = (int(batch_num) - 1) * 20
        max_videos = '20'

        cmd = [
            sys.executable, 'src/visualize_false_positives.py',
            '--max_videos', max_videos,
            '--output_dir', f'output_batch_{batch_num}'
        ]
        print(f"\n这批将处理从第 {start_idx+1} 个开始的 {max_videos} 个视频")
        print("命令:", ' '.join(cmd))
        subprocess.run(cmd)

    print("\n" + "=" * 60)
    print("运行完成!")
    print("=" * 60)

if __name__ == '__main__':
    main()
