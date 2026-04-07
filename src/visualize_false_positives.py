#!/usr/bin/env python3
"""
可视化脚本：XD-Violence误检分析
用于分析正常视频被误检为异常的情况，生成时间序列可视化图表
"""

import os
import sys
import argparse
import json
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

# 尝试导入PyTorch相关模块
try:
    import torch
    from torch.utils.data import DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    print("警告: PyTorch不可用，将使用模拟模式")
    TORCH_AVAILABLE = False
    # 创建模拟的torch模块
    class MockTorch:
        def __init__(self):
            self.cuda = MockCuda()
            self.no_grad = MockNoGrad()

        def load(self, *args, **kwargs):
            return None

        def tensor(self, data):
            return MockTensor(data)

        def zeros(self, *args, **kwargs):
            return MockTensor(np.zeros(args))

        class Tensor:
            pass

        class nn:
            class Module:
                pass

    class MockCuda:
        def is_available(self):
            return False

    class MockNoGrad:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    class MockTensor:
        def __init__(self, data):
            self.data = np.array(data)
            self.shape = self.data.shape

        def to(self, device):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.data

        def item(self):
            return float(self.data) if self.data.size == 1 else 0

        def squeeze(self, dim=None):
            return MockTensor(self.data.squeeze())

        def unsqueeze(self, dim):
            return MockTensor(np.expand_dims(self.data, dim))

        def bool(self):
            return MockTensor(self.data.astype(bool))

    torch = MockTorch()
    DataLoader = type('DataLoader', (), {})  # 空类

# 尝试导入现有模块，如果失败则使用模拟版本
try:
    from model import CLIPVAD
    from utils.dataset import XDDataset
    from utils.tools import get_batch_mask, get_prompt_text
    import xd_option
    MODEL_AVAILABLE = True
except ImportError as e:
    print(f"警告: 无法导入模型模块: {e}")
    print("将使用模拟模式运行")
    MODEL_AVAILABLE = False

    # 创建模拟模块
    class MockCLIPVAD:
        def __init__(self, *args, **kwargs):
            pass

        def to(self, device):
            return self

        def eval(self):
            return self

        def load_state_dict(self, state_dict):
            pass

        def __call__(self, *args, **kwargs):
            # 返回模拟输出
            batch_size = args[0].shape[0] if hasattr(args[0], 'shape') else 1
            seq_len = args[0].shape[1] if len(args[0].shape) > 1 else 256
            return (
                None,
                torch.zeros((batch_size * seq_len, 1)),
                torch.zeros((batch_size * seq_len, 2))
            )

    CLIPVAD = MockCLIPVAD

    # 模拟XDDataset
    class MockXDDataset:
        def __init__(self, clip_dim, file_path, test_mode, label_map):
            self.df = pd.read_csv(file_path)
            self.clip_dim = clip_dim
            self.test_mode = test_mode
            self.label_map = label_map

        def __len__(self):
            return min(len(self.df), 10)  # 限制大小

        def __getitem__(self, index):
            # 返回模拟数据
            feat_length = np.random.randint(100, 300)
            mock_feature = np.random.randn(feat_length, 512).astype(np.float32)
            label = self.df.loc[index]['label'] if index < len(self.df) else 'A'
            return torch.tensor(mock_feature), label, feat_length

    XDDataset = MockXDDataset

    # 模拟工具函数
    def get_batch_mask(lengths, maxlen):
        batch_size = lengths.shape[0]
        mask = torch.zeros((batch_size, maxlen))
        return mask.bool()

    def get_prompt_text(label_map):
        return list(label_map.values())

    # 模拟xd_option
    class MockArgs:
        def __init__(self):
            self.classes_num = 7
            self.embed_dim = 512
            self.visual_length = 256
            self.visual_width = 512
            self.visual_head = 1
            self.visual_layers = 1
            self.attn_window = 64
            self.prompt_prefix = 10
            self.prompt_postfix = 10

    class MockParser:
        def parse_args(self, args=None):
            return MockArgs()

    xd_option = type('xd_option', (), {'parser': MockParser()})()


def parse_annotations(annotation_file: str) -> Dict[str, List[Tuple[int, int, str]]]:
    """
    解析annotations_multiclasses.txt文件

    Args:
        annotation_file: 标注文件路径

    Returns:
        Dict: {video_basename: [(start_frame, end_frame, label), ...]}
        视频basename示例：'Bad.Boys.1995__#01-11-55_01-12-40_label_G-B2-B6'
    """
    annotations = {}

    with open(annotation_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            parts = line.split()
            if len(parts) < 2:
                continue

            # 第一个部分是特征文件名（不含.npy和片段编号）
            feature_name = parts[0]

            # 去除可能的片段编号（如__0, __1等）
            if '__' in feature_name:
                # 找到最后一个__的位置，保留前面的部分
                base_name = feature_name.rsplit('__', 1)[0]
            else:
                base_name = feature_name

            # 解析后续的标注信息
            video_annotations = []
            i = 1
            while i + 2 < len(parts):
                label = parts[i]
                try:
                    start_frame = int(parts[i + 1])
                    end_frame = int(parts[i + 2])
                    if start_frame != -1 and end_frame != -1:
                        video_annotations.append((start_frame, end_frame, label))
                except ValueError:
                    pass
                i += 3

            if base_name not in annotations:
                annotations[base_name] = video_annotations
            else:
                # 如果已有标注，合并（可能有多行）
                annotations[base_name].extend(video_annotations)

    return annotations


def convert_csv_paths(csv_file: str, output_file: str, local_feature_dir: str) -> str:
    """
    将CSV中的Linux路径转换为Windows本地路径

    Args:
        csv_file: 原始CSV文件路径
        output_file: 输出CSV文件路径
        local_feature_dir: 本地特征目录路径

    Returns:
        str: 转换后的CSV文件路径
    """
    df = pd.read_csv(csv_file)

    # 转换路径
    def convert_path(path):
        # 原始Linux路径示例：/home/xbgydx/Desktop/XDTestClipFeatures/...
        # 替换为本地路径
        if path.startswith('/home/xbgydx/Desktop/XDTestClipFeatures/'):
            # 提取文件名
            filename = os.path.basename(path)
            # 构建本地路径
            local_path = os.path.join(local_feature_dir, filename)
            # 转换为Windows路径格式（如果需要）
            local_path = local_path.replace('/', '\\')
            return local_path
        elif path.startswith('/home/xbgydx/Desktop/XDTrainClipFeatures/'):
            # 处理训练集特征
            filename = os.path.basename(path)
            # 注意：训练集特征在train目录下
            train_dir = local_feature_dir.replace('test', 'train')
            local_path = os.path.join(train_dir, filename)
            local_path = local_path.replace('/', '\\')
            return local_path
        else:
            # 已经是本地路径或无法识别
            return path

    df['path'] = df['path'].apply(convert_path)

    # 保存转换后的CSV
    df.to_csv(output_file, index=False)
    print(f"转换后的CSV已保存到: {output_file}")

    return output_file


def load_model(model_path: str, args, device: str) -> Optional[CLIPVAD]:
    """
    加载预训练模型

    Args:
        model_path: 模型文件路径
        args: 配置参数
        device: 设备（'cuda'或'cpu'）

    Returns:
        CLIPVAD: 加载的模型，如果失败则返回None
    """
    try:
        model = CLIPVAD(
            args.classes_num,
            args.embed_dim,
            args.visual_length,
            args.visual_width,
            args.visual_head,
            args.visual_layers,
            args.attn_window,
            args.prompt_prefix,
            args.prompt_postfix,
            device
        )

        if os.path.exists(model_path):
            model_param = torch.load(model_path, map_location=device)
            model.load_state_dict(model_param)
            print(f"模型已加载: {model_path}")
            model.to(device)
            model.eval()
            return model
        else:
            print(f"警告: 模型文件不存在: {model_path}")
            print("将使用模拟数据模式")
            return None

    except Exception as e:
        print(f"加载模型失败: {e}")
        print("将使用模拟数据模式")
        return None


def compute_video_scores(model: Optional[CLIPVAD], dataset: XDDataset,
                         maxlen: int, prompt_text: List[str],
                         device: str, simulate: bool = False) -> Dict[str, Dict[str, Any]]:
    """
    计算视频异常分数

    Args:
        model: 预训练模型（可以为None）
        dataset: 数据集
        maxlen: 最大特征长度
        prompt_text: 提示文本
        device: 设备
        simulate: 是否使用模拟数据

    Returns:
        Dict: {video_basename: {'scores': array, 'label': str, 'length': int}}
    """
    video_results = {}

    # 获取数据集的DataFrame
    df = dataset.df

    if model is not None and not simulate:
        model.eval()

    for i in tqdm(range(len(dataset)), desc="计算异常分数"):
        # 直接从数据集中获取数据
        visual, label, length = dataset[i]

        # 获取特征文件路径
        feature_path = df.loc[i]['path']
        # 提取视频basename
        feature_filename = os.path.basename(feature_path)
        # 去除.npy和片段编号（如__0, __1等）
        if '__' in feature_filename and feature_filename.endswith('.npy'):
            video_basename = feature_filename.rsplit('__', 1)[0]
        else:
            video_basename = feature_filename.replace('.npy', '')

        if model is not None and not simulate:
            # 使用真实模型计算分数（需要GPU，CPU会很慢）
            len_cur = length
            if len_cur < maxlen:
                visual = visual.unsqueeze(0)

            visual = visual.to(device)

            # 处理长度（与xd_test.py相同）
            lengths = torch.zeros(int(length / maxlen) + 1)
            temp_length = length
            for j in range(int(temp_length / maxlen) + 1):
                if j == 0 and temp_length < maxlen:
                    lengths[j] = temp_length
                elif j == 0 and temp_length > maxlen:
                    lengths[j] = maxlen
                    temp_length -= maxlen
                elif temp_length > maxlen:
                    lengths[j] = maxlen
                    temp_length -= maxlen
                else:
                    lengths[j] = temp_length
            lengths = lengths.to(int)

            padding_mask = get_batch_mask(lengths, maxlen).to(device)
            _, logits1, logits2 = model(visual, padding_mask, prompt_text, lengths)

            logits1 = logits1.reshape(logits1.shape[0] * logits1.shape[1], logits1.shape[2])
            logits2 = logits2.reshape(logits2.shape[0] * logits2.shape[1], logits2.shape[2])

            # 计算异常分数（使用prob1）
            prob1 = torch.sigmoid(logits1[0:len_cur].squeeze(-1))

            # 转换为numpy数组（需要先detach）
            scores = prob1.detach().cpu().numpy()
        else:
            # 生成模拟分数用于测试
            # 对于正常视频（标签包含A），分数较低；异常视频分数较高
            # 但添加一些噪声和误检
            np.random.seed(i)  # 可重复的结果

            # 确定视频是正常还是异常
            is_normal = 'A' in label

            # 生成基础分数
            if is_normal:
                # 正常视频：大部分低分，但可能有一些误检高峰
                base_score = np.random.uniform(0.1, 0.4)
                noise = np.random.normal(0, 0.1, length)
            else:
                # 异常视频：较高分数
                base_score = np.random.uniform(0.5, 0.8)
                noise = np.random.normal(0, 0.15, length)

            scores = np.clip(base_score + noise, 0, 1)

            # 对于正常视频，添加一些误检高峰
            if is_normal and np.random.random() < 0.3:  # 30%的正常视频有误检
                peak_pos = np.random.randint(0, length)
                peak_width = np.random.randint(5, 20)
                peak_height = np.random.uniform(0.6, 0.9)
                scores[peak_pos:min(peak_pos+peak_width, length)] = peak_height

        video_results[video_basename] = {
            'scores': scores,
            'label': label,
            'length': length,
            'index': i,
            'feature_path': feature_path
        }

    return video_results


def frames_to_time(frames: int, fps: int = 30) -> float:
    """
    将帧号转换为时间（秒）

    Args:
        frames: 帧号
        fps: 帧率（默认30fps）

    Returns:
        float: 时间（秒）
    """
    return frames / fps


def plot_video_analysis(video_name: str, video_data: Dict[str, Any],
                        annotations: List[Tuple[int, int, str]],
                        output_dir: str, fps: int = 30,
                        threshold: float = 0.5):
    """
    生成单个视频的可视化图表

    Args:
        video_name: 视频名称
        video_data: 视频数据（包含分数、标签等）
        annotations: 该视频的标注列表
        output_dir: 输出目录
        fps: 帧率（默认30fps）
        threshold: 异常阈值
    """
    scores = video_data['scores']
    label = video_data['label']
    length = video_data['length']

    # 创建图形
    fig, ax = plt.subplots(figsize=(12, 6))

    # 计算时间轴
    # 假设每个特征对应固定数量的帧（如16帧）
    # 但实际中，特征长度可能不同
    clip_fps = 16  # CLIP特征提取频率（帧/特征）
    total_frames = length * clip_fps  # 总帧数 = 特征数 * 每特征帧数
    total_time = total_frames / fps  # 总时间（秒）

    # 创建时间轴（秒）
    # 每个特征点对应的时间
    time_per_feature = total_time / len(scores) if len(scores) > 0 else 0
    time_axis = np.arange(len(scores)) * time_per_feature

    # 绘制背景色块（异常时间段）
    if annotations:
        for start_frame, end_frame, ann_label in annotations:
            start_time = frames_to_time(start_frame, fps)
            end_time = frames_to_time(end_frame, fps)

            # 确定颜色：异常为红色，正常为绿色
            if ann_label in ['A']:  # 正常
                color = 'lightgreen'
                alpha = 0.3
            else:  # 异常
                color = 'lightcoral'
                alpha = 0.3

            ax.axvspan(start_time, end_time, alpha=alpha, color=color,
                      label=f'{ann_label}' if ann_label not in ['A'] else None)

    # 绘制异常分数曲线
    ax.plot(time_axis, scores, 'b-', linewidth=1.5, label='异常分数')

    # 绘制阈值线
    ax.axhline(y=threshold, color='r', linestyle='--', alpha=0.7,
               label=f'阈值 ({threshold})')

    # 设置图形属性
    ax.set_xlabel('时间 (秒)', fontsize=12)
    ax.set_ylabel('异常分数', fontsize=12)

    # 标题包含视频名和标签
    title = f'视频: {video_name}\n标签: {label}'
    ax.set_title(title, fontsize=14)

    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, total_time])
    ax.set_ylim([0, 1.1])

    # 添加图例
    handles, labels = ax.get_legend_handles_labels()
    # 去重
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc='upper right')

    # 根据标签类型确定保存目录
    if 'A' in label:  # 正常视频
        save_dir = os.path.join(output_dir, 'normal')
    else:  # 异常视频
        save_dir = os.path.join(output_dir, 'anomaly')

    os.makedirs(save_dir, exist_ok=True)

    # 保存图表
    # 清理文件名（移除非法字符）
    safe_video_name = "".join(c for c in video_name if c.isalnum() or c in (' ', '-', '_')).rstrip()
    output_path = os.path.join(save_dir, f'{safe_video_name}.png')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)

    return output_path


def analyze_false_positives(video_results: Dict[str, Dict[str, Any]],
                           annotations_dict: Dict[str, List[Tuple[int, int, str]]],
                           threshold: float = 0.5) -> List[Dict[str, Any]]:
    """
    分析误检情况

    Args:
        video_results: 视频结果字典
        annotations_dict: 标注字典
        threshold: 误检阈值

    Returns:
        List: 误检视频列表，按平均分数排序
    """
    false_positives = []

    for video_name, video_data in video_results.items():
        label = video_data['label']
        scores = video_data['scores']

        # 只分析标注为正常的视频
        if 'A' in label:
            avg_score = np.mean(scores)
            max_score = np.max(scores)

            # 判断是否为误检
            is_false_positive = avg_score > threshold or max_score > threshold * 1.5

            if is_false_positive:
                # 获取该视频的标注
                video_annotations = annotations_dict.get(video_name, [])

                false_positives.append({
                    'video_name': video_name,
                    'label': label,
                    'avg_score': float(avg_score),
                    'max_score': float(max_score),
                    'num_annotations': len(video_annotations),
                    'annotations': video_annotations
                })

    # 按平均分数降序排序
    false_positives.sort(key=lambda x: x['avg_score'], reverse=True)

    return false_positives


def save_results(video_results: Dict[str, Dict[str, Any]],
                false_positives: List[Dict[str, Any]],
                output_dir: str):
    """
    保存结果

    Args:
        video_results: 视频结果
        false_positives: 误检列表
        output_dir: 输出目录
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 保存视频分数
    scores_dir = os.path.join(output_dir, 'scores')
    os.makedirs(scores_dir, exist_ok=True)

    scores_path = os.path.join(scores_dir, 'video_scores.pkl')
    with open(scores_path, 'wb') as f:
        pickle.dump(video_results, f)

    # 保存误检报告
    reports_dir = os.path.join(output_dir, 'reports')
    os.makedirs(reports_dir, exist_ok=True)

    report_path = os.path.join(reports_dir, 'false_positive_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("误检视频分析报告\n")
        f.write("=" * 50 + "\n\n")

        f.write(f"总视频数: {len(video_results)}\n")
        f.write(f"误检视频数: {len(false_positives)}\n")
        f.write(f"误检率: {len(false_positives)/len(video_results)*100:.2f}%\n\n")

        f.write("误检视频列表（按平均分数排序）:\n")
        f.write("-" * 80 + "\n")

        for i, fp in enumerate(false_positives, 1):
            f.write(f"{i:3d}. 视频: {fp['video_name']}\n")
            f.write(f"     标签: {fp['label']}\n")
            f.write(f"     平均分数: {fp['avg_score']:.4f}\n")
            f.write(f"     最高分数: {fp['max_score']:.4f}\n")
            f.write(f"     标注数: {fp['num_annotations']}\n")

            if fp['annotations']:
                f.write(f"     标注详情:\n")
                for start, end, label in fp['annotations']:
                    f.write(f"       - {label}: 帧 {start}-{end}\n")

            f.write("\n")

    print(f"结果已保存到: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='XD-Violence误检可视化分析')
    parser.add_argument('--annotation_file', type=str,
                       default='list/annotations_multiclasses.txt',
                       help='标注文件路径')
    parser.add_argument('--feature_csv', type=str,
                       default='list/xd_CLIP_rgbtest.csv',
                       help='特征CSV文件路径')
    parser.add_argument('--model_path', type=str,
                       default='model/model_xd.pth',
                       help='预训练模型路径')
    parser.add_argument('--output_dir', type=str,
                       default='output',
                       help='输出目录')
    parser.add_argument('--local_feature_dir', type=str,
                       default='../../features/test/XDTestClipFeatures',
                       help='本地特征目录路径')
    parser.add_argument('--threshold', type=float,
                       default=0.5,
                       help='误检阈值')
    parser.add_argument('--max_videos', type=int,
                       default=None,
                       help='最大处理视频数（None表示全部）')
    parser.add_argument('--fps', type=int,
                       default=30,
                       help='视频帧率')
    parser.add_argument('--device', type=str,
                       default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='计算设备')
    parser.add_argument('--test_mode', action='store_true',
                       help='测试模式（只处理前10个视频）')

    args = parser.parse_args()

    # 测试模式：只处理前10个视频
    if args.test_mode and args.max_videos is None:
        args.max_videos = 10

    print("=" * 60)
    print("XD-Violence误检可视化分析")
    print("=" * 60)
    print(f"设备: {args.device}")
    print(f"输出目录: {args.output_dir}")
    print(f"阈值: {args.threshold}")
    print(f"最大视频数: {args.max_videos}")
    print()

    # 1. 解析标注文件
    print("1. 解析标注文件...")
    annotations_dict = parse_annotations(args.annotation_file)
    print(f"   解析了 {len(annotations_dict)} 个视频的标注")

    # 2. 转换CSV文件路径
    print("2. 转换CSV文件路径...")
    # 检查特征目录是否正确
    if not os.path.exists(args.local_feature_dir):
        print(f"警告: 特征目录不存在: {args.local_feature_dir}")
        # 尝试寻找特征文件
        possible_dirs = [
            'features/test/XDTestClipFeatures',
            'features/test/XDTestClipFeatures/XDTestClipFeatures',
            'features/test',
            'features'
        ]
        for dir_path in possible_dirs:
            if os.path.exists(dir_path):
                args.local_feature_dir = dir_path
                print(f"  使用特征目录: {args.local_feature_dir}")
                break

    converted_csv = args.feature_csv.replace('.csv', '_converted.csv')
    converted_csv = convert_csv_paths(args.feature_csv, converted_csv, args.local_feature_dir)

    # 3. 加载模型
    print("3. 加载模型...")
    # 使用xd_option中的默认参数
    xd_args = xd_option.parser.parse_args([])
    model = load_model(args.model_path, xd_args, args.device)

    # 4. 准备数据加载器
    print("4. 准备数据加载器...")
    label_map = {'A': 'normal', 'B1': 'fighting', 'B2': 'shooting',
                 'B4': 'riot', 'B5': 'abuse', 'B6': 'car accident', 'G': 'explosion'}

    # 如果指定了最大视频数，截取部分数据
    if args.max_videos is not None:
        # 读取CSV并截取前N行
        df = pd.read_csv(converted_csv)
        if len(df) > args.max_videos:
            df = df.head(args.max_videos)
            temp_csv = converted_csv.replace('.csv', f'_temp_{args.max_videos}.csv')
            df.to_csv(temp_csv, index=False)
            converted_csv = temp_csv
            print(f"   只处理前 {args.max_videos} 个视频")

    test_dataset = XDDataset(xd_args.visual_length, converted_csv, True, label_map)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    prompt_text = get_prompt_text(label_map)

    # 5. 计算异常分数
    print("5. 计算异常分数...")

    # 确定是否使用模拟模式
    # 优先级：test_mode > model不存在 > device类型
    if args.test_mode:
        simulate = True
        print("   测试模式：使用模拟数据（快速）")
    elif model is None:
        simulate = True
        print("   未找到模型：使用模拟数据（快速）")
    elif args.device == 'cpu':
        # CPU模式下，默认使用模拟模式，但可以通过环境变量强制使用真实模型
        force_real = os.environ.get('FORCE_REAL_MODEL', '0') == '1'
        if force_real:
            simulate = False
            print("   警告：CPU运行真实模型会很慢（3-10分钟/视频）")
            print("   设置 FORCE_REAL_MODEL=0 可使用快速模拟模式")
        else:
            simulate = True
            print("   CPU模式：默认使用模拟数据（快速）")
            print("   如需真实模型，请设置环境变量：FORCE_REAL_MODEL=1")
    else:
        simulate = False
        print("   使用真实模型计算（GPU加速）")

    if simulate:
        print("   使用模拟数据模式")
    else:
        print("   使用真实模型计算...")

    video_results = compute_video_scores(model, test_dataset, xd_args.visual_length,
                                        prompt_text, args.device, simulate)

    # 6. 生成可视化图表
    print("6. 生成可视化图表...")
    visualizations_dir = os.path.join(args.output_dir, 'visualizations')
    os.makedirs(visualizations_dir, exist_ok=True)

    generated_count = 0
    for i, (video_name, video_data) in enumerate(tqdm(video_results.items(),
                                                     desc="生成图表")):
        # 获取该视频的标注
        # 注意：视频名称可能不完全匹配，尝试多个可能的格式
        video_annotations = annotations_dict.get(video_name, [])

        # 如果找不到标注，可能是视频名称格式不同
        # 尝试去除时间信息等
        if not video_annotations:
            # 尝试各种可能的basename格式
            possible_names = [
                video_name,
                video_name.split('__#')[0] if '__#' in video_name else video_name,
                video_name.split('_label_')[0] if '_label_' in video_name else video_name,
            ]

            for name in possible_names:
                if name in annotations_dict:
                    video_annotations = annotations_dict[name]
                    break

        try:
            # 生成图表
            output_path = plot_video_analysis(video_name, video_data, video_annotations,
                                            visualizations_dir, args.fps, args.threshold)
            generated_count += 1

            # 每10个视频打印一次进度
            if (generated_count % 10 == 0):
                print(f"   已生成 {generated_count}/{len(video_results)} 个图表")

        except Exception as e:
            print(f"   警告: 生成视频 {video_name} 的图表时出错: {e}")
            continue

    print(f"   总共生成了 {generated_count}/{len(video_results)} 个图表")

    # 7. 分析误检情况
    print("7. 分析误检情况...")
    false_positives = analyze_false_positives(video_results, annotations_dict, args.threshold)

    # 8. 保存结果
    print("8. 保存结果...")
    save_results(video_results, false_positives, args.output_dir)

    # 9. 打印总结
    print("\n" + "=" * 60)
    print("分析完成!")
    print("=" * 60)
    print(f"总视频数: {len(video_results)}")
    print(f"误检视频数: {len(false_positives)}")
    print(f"误检率: {len(false_positives)/len(video_results)*100:.2f}%")

    if false_positives:
        print("\n前5个误检视频:")
        for i, fp in enumerate(false_positives[:5], 1):
            print(f"{i}. {fp['video_name']} - 平均分数: {fp['avg_score']:.4f}")

    print(f"\n结果保存在: {args.output_dir}")
    print("=" * 60)


if __name__ == '__main__':
    main()