#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
基于TC-OSC聚类的异常检测主脚本
替换VadCLIP的原始异常分数计算方式

用法:
    python src/cluster_anomaly_detection.py --clustering_method tc_osc

    # 自定义TC-OSC参数
    python src/cluster_anomaly_detection.py --clustering_method tc_osc --tc_osc_alpha 0.1 --tc_osc_gamma 0.2
"""

import argparse
import os
import sys
import pickle
import csv
import numpy as np
import pandas as pd
from tqdm import tqdm

# 添加项目根目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.clustering import ClustererFactory, ClusteringMethod
from src.visualization import TSNEVisualizer


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='基于TC-OSC聚类的视频异常检测',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # TC-OSC聚类（默认参数）
  python src/cluster_anomaly_detection.py --clustering_method tc_osc

  # 自定义TC-OSC参数
  python src/cluster_anomaly_detection.py --clustering_method tc_osc --tc_osc_alpha 0.1 --tc_osc_gamma 0.2
        """
    )

    # 数据参数
    data_group = parser.add_argument_group('数据参数')
    data_group.add_argument('--feature_csv', type=str,
                           default='list/xd_CLIP_rgbtest.csv',
                           help='特征文件CSV路径 (默认: list/xd_CLIP_rgbtest.csv)')
    data_group.add_argument('--annotation_file', type=str,
                           default='list/annotations_multiclasses.txt',
                           help='标注文件路径 (默认: list/annotations_multiclasses.txt)')
    data_group.add_argument('--feature_dir', type=str,
                           default='./features/test/XDTestClipFeatures',
                           help='特征文件目录 (默认: ./features/test/XDTestClipFeatures)')

    # 聚类算法选择（仅支持TC-OSC）
    cluster_group = parser.add_argument_group('TC-OSC聚类参数')
    cluster_group.add_argument('--clustering_method', type=str,
                              default='tc_osc',
                              choices=['tc_osc'],
                              help='聚类算法选择（仅支持tc_osc）')

    # TC-OSC专用参数
    cluster_group.add_argument('--tc_osc_alpha', type=float, default=0.2,
                              help='TC-OSC EMA平滑系数（默认: 0.2）')
    cluster_group.add_argument('--tc_osc_gamma', type=float, default=0.15,
                              help='TC-OSC高斯核宽度（默认: 0.15）')
    cluster_group.add_argument('--tc_osc_cluster_lr', type=float, default=0.05,
                              help='TC-OSC簇中心更新学习率（默认: 0.05）')
    cluster_group.add_argument('--tc_osc_novel_threshold', type=float, default=0.8,
                              help='TC-OSC新模式判定阈值（默认: 0.8）')
    cluster_group.add_argument('--tc_osc_confirm_window', type=int, default=5,
                              help='TC-OSC新模式确认窗口大小（默认: 5）')
    cluster_group.add_argument('--tc_osc_max_clusters', type=int, default=10,
                              help='TC-OSC最大簇数量限制（默认: 10）')

    # t-SNE可视化参数
    tsne_group = parser.add_argument_group('t-SNE可视化参数')
    tsne_group.add_argument('--tsne_perplexity', type=float, default=30.0,
                           help='t-SNE的perplexity参数（默认: 30.0）')
    tsne_group.add_argument('--tsne_n_iter', type=int, default=1000,
                           help='t-SNE的迭代次数（默认: 1000）')

    # 输出参数
    output_group = parser.add_argument_group('输出参数')
    output_group.add_argument('--output_dir', type=str, default='output_clustering',
                             help='输出目录（默认: output_clustering）')
    output_group.add_argument('--save_features', action='store_true',
                             help='是否保存提取的特征')
    output_group.add_argument('--visualize', action='store_true', default=True,
                             help='是否生成可视化（默认: True）')

    # 其他参数
    other_group = parser.add_argument_group('其他参数')
    other_group.add_argument('--seed', type=int, default=42,
                            help='随机种子（默认: 42）')
    other_group.add_argument('--max_videos', type=int, default=None,
                            help='最大处理视频数（默认: 无限制）')
    other_group.add_argument('--target_video', type=str, default=None,
                            help='指定处理单个视频（默认: 处理所有视频）')

    args = parser.parse_args()

    # 验证参数
    if args.clustering_method != 'tc_osc':
        print(f"[错误] 仅支持'tc_osc'聚类方法，不支持'{args.clustering_method}'")
        sys.exit(1)

    return args


def load_features(feature_dir, csv_path):
    """
    从CSV加载特征文件路径和标签

    Args:
        feature_dir: 特征文件目录
        csv_path: CSV文件路径

    Returns:
        video_paths: 视频路径列表
    Raises:
        FileNotFoundError: 如果CSV文件不存在
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV文件不存在: {csv_path}")

    # 读取CSV文件
    df = pd.read_csv(csv_path, header=None, names=['path', 'label'])

    # 构建完整的文件路径
    video_paths = []
    for _, row in df.iterrows():
        # 获取文件名，去掉可能存在的扩展名
        basename = os.path.basename(row['path'])
        basename_no_ext = os.path.splitext(basename)[0]

        # 构建特征文件路径
        feature_path = os.path.join(feature_dir, f"{basename_no_ext}.npy")

        if os.path.exists(feature_path):
            video_paths.append((feature_path, row['label']))
        else:
            print(f"[警告] 特征文件不存在: {feature_path}")

    return video_paths


def parse_annotations(annotation_file):
    """
    解析标注文件

    Args:
        annotation_file: 标注文件路径

    Returns:
        annotations: 标注字典 {video_basename: [(start_frame, end_frame, label), ...]}
    """
    annotations = {}

    if not os.path.exists(annotation_file):
        print(f"[警告] 标注文件不存在: {annotation_file}")
        return annotations

    with open(annotation_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            parts = line.split()
            if len(parts) < 2:
                continue

            # 第一个部分是特征文件名
            feature_name = parts[0]

            # 去除可能的片段编号
            if '__' in feature_name:
                base_name = feature_name.rsplit('__', 1)[0]
            else:
                base_name = feature_name

            # 解析标注信息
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

            annotations[base_name] = video_annotations

    return annotations


def main():
    # 解析参数
    args = parse_arguments()

    # 设置随机种子
    np.random.seed(args.seed)

    # 打印配置信息
    print("="*60)
    print("TC-OSC聚类异常检测")
    print("="*60)
    print(f"聚类方法: {args.clustering_method}")
    print(f"特征目录: {args.feature_dir}")
    print(f"标注文件: {args.annotation_file}")
    print(f"输出目录: {args.output_dir}")
    print("="*60)
    print()

    # 检查特征目录
    if not os.path.exists(args.feature_dir):
        print(f"[错误] 特征目录不存在: {args.feature_dir}")
        return 1

    # 加载特征文件
    print("[1/4] 加载特征文件...")
    try:
        video_paths = load_features(args.feature_dir, args.feature_csv)
    except FileNotFoundError as e:
        print(f"[错误] {e}")
        return 1

    if not video_paths:
        print("[错误] 未找到有效的特征文件")
        return 1

    # 限制处理视频数量
    if args.max_videos and len(video_paths) > args.max_videos:
        video_paths = video_paths[:args.max_videos]
        print(f"[信息] 限制处理前 {args.max_videos} 个视频")

    # 如果有指定目标视频，只处理该视频
    if args.target_video:
        video_paths = [(path, label) for path, label in video_paths
                      if args.target_video in path]
        if not video_paths:
            print(f"[错误] 未找到目标视频: {args.target_video}")
            return 1
        print(f"[信息] 指定处理单个视频: {args.target_video}")

    print(f"[成功] 找到 {len(video_paths)} 个视频的特征文件")
    print()

    # 准备聚类器参数
    cluster_kwargs = {
        'alpha': args.tc_osc_alpha,
        'gamma': args.tc_osc_gamma,
        'cluster_lr': args.tc_osc_cluster_lr,
        'novel_threshold': args.tc_osc_novel_threshold,
        'confirm_window': args.tc_osc_confirm_window,
        'max_clusters': args.tc_osc_max_clusters
    }

    print(f"[信息] TC-OSC参数:")
    print(f"   EMA平滑系数 (alpha): {args.tc_osc_alpha}")
    print(f"   高斯核宽度 (gamma): {args.tc_osc_gamma}")
    print(f"   簇中心学习率: {args.tc_osc_cluster_lr}")
    print(f"   新模式阈值: {args.tc_osc_novel_threshold}")
    print(f"   确认窗口大小: {args.tc_osc_confirm_window} 帧")
    print(f"   最大簇数: {args.tc_osc_max_clusters}")
    print()

    # 创建聚类器
    print("[2/4] 创建聚类器...")
    try:
        clusterer = ClustererFactory.from_string('tc_osc', **cluster_kwargs)
        print(f"[成功] TC-OSC聚类器创建成功")
    except Exception as e:
        print(f"[错误] 创建聚类器失败: {e}")
        return 1

    print()

    # 处理每个视频
    print("[3/4] 处理视频...")
    results = []

    for i, (feature_path, label) in tqdm(enumerate(video_paths), total=len(video_paths), desc="处理视频"):
        try:
            # 加载特征
            features = np.load(feature_path)

            # 检查特征维度
            if len(features.shape) != 2:
                print(f"[警告] 特征文件 {feature_path} 维度异常: {features.shape}")
                continue

            # 执行聚类分析
            labels = clusterer.fit_predict(features)
            anomaly_scores = clusterer.compute_anomaly_scores(features)

            # 获取视频基本名称
            video_basename = os.path.splitext(os.path.basename(feature_path))[0]

            # 获取标注信息
            annotations = parse_annotations(args.annotation_file)
            video_annotations = annotations.get(video_basename, [])

            # 保存结果
            result = {
                'video_name': video_basename,
                'feature_path': feature_path,
                'features_shape': features.shape,
                'anomaly_scores': anomaly_scores,
                'labels': labels,
                'ground_truth_label': label,
                'annotations': video_annotations,
                'cluster_kwargs': cluster_kwargs
            }
            results.append(result)

        except Exception as e:
            print(f"[错误] 处理视频失败 {feature_path}: {e}")

    if not results:
        print("[错误] 没有成功处理的视频")
        return 1

    print(f"[成功] 处理了 {len(results)} 个视频")
    print()

    # 保存结果
    print("[4/4] 保存结果...")
    os.makedirs(args.output_dir, exist_ok=True)

    # 保存所有结果到pickle文件
    results_file = os.path.join(args.output_dir, 'tc_osc_results.pkl')
    with open(results_file, 'wb') as f:
        pickle.dump(results, f)

    print(f"[成功] 结果保存到: {results_file}")

    # 保存每个视频的详细结果
    for result in results:
        video_name = result['video_name']

        # 保存该视频的单独结果
        video_results_file = os.path.join(args.output_dir, f'{video_name}_tc_osc_results.txt')
        with open(video_results_file, 'w', encoding='utf-8') as f:
            f.write(f"# 视频聚类分析结果 (TC-OSC)\n")
            f.write(f"# 视频名称: {video_name}\n")
            f.write(f"# 特征文件: {result['feature_path']}\n")
            f.write(f"# 特征维度: {result['features_shape'][1]}\n")
            f.write(f"# 总样本数: {result['features_shape'][0]}\n")
            f.write(f"\n")

            f.write(f"# TC-OSC参数\n")
            for key, value in result['cluster_kwargs'].items():
                f.write(f"# {key}: {value}\n")
            f.write(f"\n")

            f.write(f"# 异常分数统计\n")
            mean_score = np.mean(result['anomaly_scores'])
            std_score = np.std(result['anomaly_scores'])
            max_score = np.max(result['anomaly_scores'])
            f.write(f"# 均值: {mean_score:.6f}\n")
            f.write(f"# 标准差: {std_score:.6f}\n")
            f.write(f"# 最大值: {max_score:.6f}\n")
            f.write(f"\n")

            f.write(f"# 聚类统计\n")
            unique_labels = np.unique(result['labels'])
            f.write(f"# 簇数量: {len(unique_labels)}\n")
            for label in unique_labels:
                count = np.sum(result['labels'] == label)
                percentage = count / len(result['labels']) * 100
                f.write(f"# 簇 {label}: {count} 个样本 ({percentage:.1f}%)\n")
            f.write(f"\n")

            f.write(f"# 标注信息\n")
            if result['annotations']:
                for ann in result['annotations']:
                    f.write(f"# 帧 {ann[0]}-{ann[1]}, 标签: {ann[2]}\n")
            else:
                f.write(f"# 无标注信息\n")
            f.write(f"\n")

            f.write(f"# 异常分数 (片段级)\n")
            f.write(f"segment_idx,anomaly_score,cluster_label\n")
            for j, (score, cluster_label) in enumerate(zip(result['anomaly_scores'], result['labels'])):
                f.write(f"{j},{score:.6f},{cluster_label}\n")

    print(f"[成功] 每个视频的详细结果保存到 {args.output_dir} 目录")
    print()

    # 可视化
    if args.visualize and results:
        try:
            print("[可视化] 生成可视化图表...")

            # 创建可视化目录
            viz_dir = os.path.join(args.output_dir, 'visualization')
            os.makedirs(viz_dir, exist_ok=True)

            # 对每个视频生成异常分数曲线
            import matplotlib.pyplot as plt

            for result in results:
                video_name = result['video_name']

                # 异常分数曲线
                plt.figure(figsize=(12, 6))
                plt.plot(result['anomaly_scores'], label='异常分数', color='blue', alpha=0.7)
                plt.axhline(y=args.tc_osc_novel_threshold, color='red', linestyle='--',
                           label=f'新模式阈值 ({args.tc_osc_novel_threshold})')
                plt.xlabel('片段索引')
                plt.ylabel('异常分数')
                plt.title(f'TC-OSC异常分数曲线 - {video_name}')
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.tight_layout()

                score_plot_path = os.path.join(viz_dir, f'{video_name}_anomaly_scores.png')
                plt.savefig(score_plot_path, dpi=150)
                plt.close()

            print(f"[成功] 可视化图表保存到: {viz_dir}")

        except Exception as e:
            print(f"[警告] 可视化生成失败: {e}")

    print("="*60)
    print("[完成] TC-OSC聚类异常检测完成！")
    print(f"结果文件: {results_file}")
    print(f"输出目录: {args.output_dir}")
    print("="*60)

    return 0


if __name__ == "__main__":
    sys.exit(main())