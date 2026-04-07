#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
处理单个目标视频的聚类分析（TC-OSC专用）
不依赖CSV文件，直接加载指定视频的特征文件
"""

import argparse
import os
import sys
import csv
import numpy as np
from glob import glob
from pathlib import Path
from typing import List, Tuple, Dict, Any

# 添加项目路径
sys.path.insert(0, os.path.dirname(__file__))

from src.clustering import ClustererFactory, ClusteringMethod
from src.visualization import TSNEVisualizer
from src.visualization.incremental_visualizer import (
    VisualizationConfig,
    IncrementalVisualizationCallback,
    wrap_clusterer_with_callback
)
from src.visualization.data_collector import DataCollector


def parse_annotations(annotation_file: str) -> Dict[str, List[Tuple[int, int, str]]]:
    """
    解析标注文件，提取每个视频的时间段标注

    Args:
        annotation_file: 标注文件路径

    Returns:
        Dict: {video_basename: [(start_frame, end_frame, label), ...]}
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


def get_video_annotations(video_name: str, annotation_file: str) -> List[Tuple[int, int, str]]:
    """
    获取指定视频的标注信息

    Args:
        video_name: 视频名称
        annotation_file: 标注文件路径

    Returns:
        List: [(start_frame, end_frame, label), ...]
    """
    annotations_dict = parse_annotations(annotation_file)

    # 直接查找
    if video_name in annotations_dict:
        return annotations_dict[video_name]

    # 如果找不到，尝试各种可能的basename格式
    possible_names = [
        video_name,
        video_name.split('__#')[0] if '__#' in video_name else video_name,
        video_name.split('_label_')[0] if '_label_' in video_name else video_name,
    ]

    for name in possible_names:
        if name in annotations_dict:
            return annotations_dict[name]

    return []  # 没有找到标注


def align_temporal_resolution(anomaly_scores, original_length, temporal_resolution=16):
    """
    将片段级的异常分数对齐到原始帧率

    与VadCLIP原始逻辑保持一致：
    - np.repeat(element_logits2, 16, 0)
    - np.repeat(ap1, 16)

    Args:
        anomaly_scores: 片段级异常分数，shape: (n_segments,)
        original_length: 原始视频帧数
        temporal_resolution: 每个片段代表的帧数（默认16）

    Returns:
        帧级异常分数，shape: (original_length,)
    """
    # 使用np.repeat进行上采样，与VadCLIP原始代码一致
    upsampled = np.repeat(anomaly_scores, temporal_resolution)

    # 如果长度超过原始帧数，截断；如果不足，用最后一个值填充
    if len(upsampled) > original_length:
        upsampled = upsampled[:original_length]
    elif len(upsampled) < original_length:
        padding = np.full(original_length - len(upsampled), upsampled[-1])
        upsampled = np.concatenate([upsampled, padding])

    return upsampled


def load_video_features(feature_dir, video_name, csv_path='list/xd_CLIP_rgbtest.csv',
                        normalize_l2=False, epsilon=1e-8):
    """
    加载指定视频的特征文件（与VadCLIP保持一致，只加载CSV中引用的文件）

    Args:
        feature_dir: 特征文件根目录
        video_name: 视频名称 (如: v=0yHBkMBE8r4__#1_label_B1-0-0)
        csv_path: CSV文件路径
        normalize_l2: 是否进行L2归一化（推荐用于聚类算法）
        epsilon: 避免除零错误的小值

    Returns:
        features: 合并后的特征数组 [T, 512]
        feature_files: 加载的文件列表
    """
    import pandas as pd

    # 读取CSV文件
    if not os.path.exists(csv_path):
        print(f"[警告] CSV文件不存在: {csv_path}，将使用glob模式加载所有文件")
        pattern = os.path.join(feature_dir, f"{video_name}__*.npy")
        feature_files = sorted(glob(pattern))
    else:
        df = pd.read_csv(csv_path, header=None, names=['path', 'label'])

        # 找到匹配的视频文件
        matching = df[df['path'].str.contains(video_name, na=False)]

        # 构建完整的文件路径列表
        feature_files = []
        for _, row in matching.iterrows():
            basename = os.path.basename(row['path'])
            full_path = os.path.join(feature_dir, basename)
            if os.path.exists(full_path):
                feature_files.append(full_path)

    if not feature_files:
        print(f"[错误] 未找到视频 '{video_name}' 的特征文件")
        print(f"搜索路径: {pattern}")
        return None, []

    print(f"[成功] 找到 {len(feature_files)} 个特征文件片段:")
    for f in feature_files:
        print(f"  - {os.path.basename(f)}")

    # 加载并合并所有特征
    features_list = []
    for fp in feature_files:
        try:
            feat = np.load(fp)
            features_list.append(feat)
            print(f"  加载 {os.path.basename(fp)}: shape={feat.shape}")
        except Exception as e:
            print(f"[警告] 加载失败 {fp}: {e}")

    if not features_list:
        return None, []

    # 合并所有特征
    features = np.vstack(features_list)
    print(f"\n[信息] 合并后的特征 shape: {features.shape}")

    # 可选：L2归一化
    if normalize_l2:
        print("[归一化] 对特征进行L2归一化...")
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        norms_safe = np.where(norms < epsilon, epsilon, norms)
        features = features / norms_safe
        print(f"[归一化] 完成，归一化后特征范数范围: [{np.min(norms_safe):.6f}, {np.max(norms_safe):.6f}]")

    return features, feature_files


def main():
    parser = argparse.ArgumentParser(
        description="单个视频聚类分析（TC-OSC专用）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 使用默认参数（视频和特征目录已设为默认值）
  python run_single_video.py

  # 自定义TC-OSC参数（使用默认视频）
  python run_single_video.py --tc_osc_alpha 0.1 --tc_osc_gamma 0.2

  # 使用其他视频（覆盖默认值）
  python run_single_video.py --video_name 其他视频名称 --feature_dir 其他特征目录
        """
    )

    # 基础参数（已设置为默认值，方便长期实验）
    parser.add_argument('--video_name', type=str, default='v=0yHBkMBE8r4__#1_label_B1-0-0',
                       help='视频名称（默认: v=0yHBkMBE8r4__#1_label_B1-0-0）')
    parser.add_argument('--feature_dir', type=str, default='D:/桌面/毕业设计/features/test/XDTestClipFeatures',
                       help='特征文件目录（默认: D:/桌面/毕业设计/features/test/XDTestClipFeatures）')

    # 特征类型参数
    parser.add_argument('--feature_type', type=str, default='all',
                       choices=['clip', 'enhanced', 'all'],
                       help='特征类型（clip: 原始CLIP特征, enhanced: 增强特征, all: 全部类型，默认: all）')

    # 聚类方法参数（支持tc_osc和dd_osc）
    parser.add_argument('--method', type=str, default='both',
                       choices=['tc_osc', 'dd_osc', 'both'],
                       help='聚类方法（tc_osc, dd_osc, 或both同时运行）')

    # 特征归一化参数
    parser.add_argument('--normalize_l2', action='store_true', default=False,
                       help='是否进行L2归一化（TC-OSC推荐，默认禁用）')
    parser.add_argument('--epsilon', type=float, default=1e-8,
                       help='避免除零错误的小值（默认: 1e-8）')

    # TC-OSC专用参数
    parser.add_argument('--tc_osc_alpha', type=float, default=0.2,
                       help='TC-OSC EMA平滑系数（默认: 0.2）')
    parser.add_argument('--tc_osc_gamma', type=float, default=0.15,
                       help='TC-OSC高斯核宽度（默认: 0.15）')
    parser.add_argument('--tc_osc_cluster_lr', type=float, default=0.05,
                       help='TC-OSC簇中心更新学习率（默认: 0.05）')
    parser.add_argument('--tc_osc_novel_threshold', type=float, default=0.8,
                       help='TC-OSC新模式判定阈值（默认: 0.8）')
    parser.add_argument('--tc_osc_confirm_window', type=int, default=5,
                       help='TC-OSC新模式确认窗口大小（默认: 5）')
    parser.add_argument('--tc_osc_max_clusters', type=int, default=10,
                       help='TC-OSC最大簇数量限制（默认: 10）')

    # DD-OSC专用参数
    parser.add_argument('--dd_osc_radius', type=float, default=0.15,
                       help='DD-OSC簇半径阈值（默认: 0.15）')
    parser.add_argument('--dd_osc_decay_rate', type=float, default=0.99,
                       help='DD-OSC衰减因子（默认: 0.99）')
    parser.add_argument('--dd_osc_theta_sparse', type=float, default=5.0,
                       help='DD-OSC稀疏阈值（默认: 5.0）')
    parser.add_argument('--dd_osc_theta_normal', type=float, default=50.0,
                       help='DD-OSC正常阈值（默认: 50.0）')
    parser.add_argument('--dd_osc_gamma', type=float, default=0.1,
                       help='DD-OSC距离平滑系数（默认: 0.1）')
    parser.add_argument('--dd_osc_k', type=float, default=2.0,
                       help='DD-OSC密度映射陡峭度（默认: 2.0）')
    parser.add_argument('--dd_osc_lr', type=float, default=0.05,
                       help='DD-OSC学习率（默认: 0.05）')
    parser.add_argument('--dd_osc_epsilon', type=float, default=0.01,
                       help='DD-OSC死亡簇阈值（默认: 0.01）')

    # 其他参数
    parser.add_argument('--annotation_file', type=str, default='list/annotations_multiclasses.txt',
                       help='标注文件路径')
    parser.add_argument('--output_dir', type=str, default='output_single_video',
                       help='输出目录')
    parser.add_argument('--visualize', action='store_true', default=True,
                       help='生成可视化')

    # 增量可视化参数
    parser.add_argument('--enable_incremental_viz', action='store_true', default=False,
                       help='启用增量可视化（每处理一个点生成一张图）')
    parser.add_argument('--incremental_viz_output_dir', type=str,
                       default='incremental_viz',
                       help='增量可视化输出目录')
    parser.add_argument('--incremental_viz_interval', type=int, default=1,
                       help='增量可视化保存间隔（每隔多少帧保存一次）')
    parser.add_argument('--generate_frames', action='store_true', default=False,
                       help='生成增量可视化帧图片（stable t-SNE模式）')
    parser.add_argument('--generate_video', action='store_true', default=False,
                       help='生成增量可视化视频')
    parser.add_argument('--video_fps', type=int, default=10,
                       help='生成视频的帧率')

    # 两阶段可视化参数
    parser.add_argument('--collect_only', action='store_true', default=False,
                       help='阶段1：只收集数据到pickle文件，不做可视化')
    parser.add_argument('--replay_visualization', action='store_true', default=False,
                       help='阶段2：从pickle文件加载数据，回放可视化')
    parser.add_argument('--data_output_dir', type=str, default='collected_data',
                       help='收集的数据文件目录')

    args = parser.parse_args()

    # 打印信息
    print("="*60)
    print("单个视频聚类分析（TC-OSC专用）")
    print("="*60)
    print(f"视频名称: {args.video_name}")
    print(f"特征目录: {args.feature_dir}")
    print(f"聚类方法: {args.method}")
    print(f"输出目录: {args.output_dir}")
    print("="*60)
    print()

    # 检查特征目录
    if not os.path.exists(args.feature_dir):
        print(f"[错误] 特征目录不存在: {args.feature_dir}")
        return 1

    # 根据feature_type加载特征
    print("[1/4] 加载特征...")
    features_dict = {}

    # 加载增强特征
    enhanced_feature_path = os.path.join(
        "features/enhanced",
        f"{args.video_name}_enhanced.npy"
    )
    if os.path.exists(enhanced_feature_path):
        features_dict['enhanced'] = np.load(enhanced_feature_path)
        print(f"[成功] 加载增强特征: {features_dict['enhanced'].shape}")
    elif args.feature_type in ['enhanced', 'all']:
        print(f"[警告] 未找到增强特征文件: {enhanced_feature_path}")

    # 加载原始CLIP特征
    if args.feature_type in ['clip', 'all']:
        try:
            clip_result = load_video_features(
                args.feature_dir,
                args.video_name,
                normalize_l2=False
            )
            if clip_result is not None and len(clip_result) >= 1:
                clip_features = clip_result[0]  # 取第一个返回值(features)
                features_dict['clip'] = clip_features
                print(f"[成功] 加载CLIP特征: {features_dict['clip'].shape}")
        except Exception as e:
            print(f"[警告] 加载CLIP特征失败: {e}")

    # 检查是否加载到特征
    if not features_dict:
        print(f"[错误] 未找到任何特征文件")
        return 1

    # 根据feature_type选择要运行的特征类型列表
    if args.feature_type == 'all':
        feature_types_to_run = ['clip', 'enhanced'] if len(features_dict) > 1 else list(features_dict.keys())
    else:
        feature_types_to_run = [args.feature_type]

    # 确定每个特征类型对应的特征数据
    features_map = {}
    for ft in feature_types_to_run:
        if ft == 'enhanced':
            features_map['enhanced'] = features_dict.get('enhanced')
        elif ft == 'clip':
            features_map['clip'] = features_dict.get('clip')

    # 检查是否有有效特征
    valid_features = {k: v for k, v in features_map.items() if v is not None}
    if not valid_features:
        print(f"[错误] 无法加载指定类型的特征")
        return 1

    print()

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 执行聚类
    print(f"[2/4] 执行聚类分析...")

    # 根据选择的方法确定要运行的算法
    methods_to_run = []
    if args.method == 'both':
        methods_to_run = ['tc_osc', 'dd_osc']
    else:
        methods_to_run = [args.method]

    # 存储所有算法的结果
    all_results = {}

    # 双层循环：遍历方法 × 特征类型
    for method_name in methods_to_run:
        # 根据方法设置聚类参数
        if method_name == 'tc_osc':
            cluster_kwargs = {
                'alpha': args.tc_osc_alpha,
                'gamma': args.tc_osc_gamma,
                'cluster_lr': args.tc_osc_cluster_lr,
                'novel_threshold': args.tc_osc_novel_threshold,
                'confirm_window': args.tc_osc_confirm_window,
                'max_clusters': args.tc_osc_max_clusters
            }
            print(f"  TC-OSC参数:")
            print(f"    EMA平滑系数 (alpha): {args.tc_osc_alpha}")
            print(f"    高斯核宽度 (gamma): {args.tc_osc_gamma}")
            print(f"    簇中心学习率: {args.tc_osc_cluster_lr}")
            print(f"    新模式阈值: {args.tc_osc_novel_threshold}")
            print(f"    确认窗口大小: {args.tc_osc_confirm_window} 帧")
            print(f"    最大簇数: {args.tc_osc_max_clusters}")
        elif method_name == 'dd_osc':
            cluster_kwargs = {
                'radius': args.dd_osc_radius,
                'decay_rate': args.dd_osc_decay_rate,
                'theta_sparse': args.dd_osc_theta_sparse,
                'theta_normal': args.dd_osc_theta_normal,
                'gamma': args.dd_osc_gamma,
                'k': args.dd_osc_k,
                'lr': args.dd_osc_lr,
                'epsilon': args.dd_osc_epsilon
            }
            print(f"  DD-OSC参数:")
            print(f"    簇半径阈值: {args.dd_osc_radius}")
            print(f"    衰减因子: {args.dd_osc_decay_rate}")
            print(f"    稀疏阈值: {args.dd_osc_theta_sparse}")
            print(f"    正常阈值: {args.dd_osc_theta_normal}")
            print(f"    距离平滑系数: {args.dd_osc_gamma}")
            print(f"    密度映射陡峭度: {args.dd_osc_k}")
            print(f"    学习率: {args.dd_osc_lr}")
            print(f"    死亡簇阈值: {args.dd_osc_epsilon}")

        for feature_type_name, features in valid_features.items():
            # 构建组合标识
            combo_name = f"{method_name}_{feature_type_name}"
            print(f"\n  === 执行 {method_name.upper()} + {feature_type_name.upper()} ===")
            print(f"      特征形状: {features.shape}")

            # L2归一化
            if args.normalize_l2:
                print("[归一化] 对特征进行L2归一化...")
                norms = np.linalg.norm(features, axis=1, keepdims=True)
                norms_safe = np.where(norms < args.epsilon, args.epsilon, norms)
                features = features / norms_safe

            # 创建聚类器
            try:
                clusterer = ClustererFactory.from_string(method_name, **cluster_kwargs)
            except Exception as e:
                print(f"[错误] 创建 {method_name} 聚类器失败: {e}")
                continue

            # 检查是否启用增量可视化
            viz_callback = None
            data_collector = None

            # 阶段1：收集数据模式
            if args.collect_only:
                data_collector = DataCollector(
                    output_dir=args.data_output_dir,
                    method=combo_name,
                    video_name=args.video_name
                )
                print(f"  [数据收集] 已启用 ({combo_name})")
                print(f"    输出目录: {args.data_output_dir}")

                # 使用与静态图相同的 compute_anomaly_scores 方法来获取平滑后的异常分数
                print(f"  [数据收集] 使用 {method_name}.compute_anomaly_scores() 获取平滑异常分数...")
                anomaly_scores = clusterer.compute_anomaly_scores(features)
                print(f"  [数据收集] 异常分数计算完成，范围: [{anomaly_scores.min():.4f}, {anomaly_scores.max():.4f}]")

                # 收集平滑后的异常分数
                for i in range(features.shape[0]):
                    data_collector.on_single_point_processed(i, features[i], anomaly_scores[i])

                    if (i + 1) % 50 == 0:
                        print(f"    进度: {i+1}/{features.shape[0]}")

                # 计算t-SNE坐标并保存到data_collector
                print(f"  [数据收集] 计算t-SNE坐标...")
                from src.visualization.tsne_visualizer import compute_tsne_with_pca
                all_features = np.array(data_collector.data.features)
                tsne_coords = compute_tsne_with_pca(all_features, random_state=42)
                data_collector.data.set_tsne_coords(tsne_coords)
                print(f"  [数据收集] t-SNE坐标计算完成: {tsne_coords.shape}")

                data_path = data_collector.save()
                print(f"  [数据收集] 数据已保存: {data_path}")
                continue  # 跳过后续聚类处理，进入下一个方法

            # 阶段2：回放可视化模式
            if args.replay_visualization:
                print(f"  [回放可视化] 从 {args.data_output_dir} 加载数据...")
                data_path = Path(args.data_output_dir) / f"{args.video_name}_{combo_name}.pkl"
                if not data_path.exists():
                    print(f"  [错误] 数据文件不存在: {data_path}")
                    continue
                loaded_data = DataCollector.load(str(data_path))
                print(f"  [回放可视化] 已加载 {loaded_data.total_frames} 帧数据")

                # 创建可视化回调器
                video_annotations = get_video_annotations(args.video_name, args.annotation_file)
                viz_config = VisualizationConfig(
                    enabled=True,
                    output_dir=args.incremental_viz_output_dir,
                    save_interval=1,
                    video_fps=args.video_fps
                )
                viz_callback = IncrementalVisualizationCallback(
                    config=viz_config,
                    clusterer=None,
                    video_name=args.video_name,
                    method_name=combo_name,
                    annotations=video_annotations
                )

                print(f"  [回放可视化] 开始生成可视化...")
                video_path = viz_callback.replay_from_data(
                    loaded_data,
                    generate_video=args.generate_video
                )
                if video_path:
                    print(f"  [回放可视化] 视频已保存: {video_path}")

                continue  # 跳过聚类处理

            if args.enable_incremental_viz:
                video_annotations = get_video_annotations(args.video_name, args.annotation_file)
                viz_config = VisualizationConfig(
                    enabled=True,
                    output_dir=args.incremental_viz_output_dir,
                    save_interval=args.incremental_viz_interval,
                    video_fps=args.video_fps
                )
                clusterer, viz_callback = wrap_clusterer_with_callback(
                    clusterer,
                    config=viz_config,
                    video_name=args.video_name,
                    method_name=combo_name,
                    annotations=video_annotations
                )
                print(f"  [增量可视化] 已启用 ({combo_name})")
                print(f"    输出目录: {args.incremental_viz_output_dir}")
                print(f"    保存间隔: {args.incremental_viz_interval} 帧")

            # 执行聚类分析
            print(f"  [3/4] 计算 {combo_name} 异常分数...")
            try:
                if args.enable_incremental_viz:
                    print(f"  [增量处理] 逐点处理 {features.shape[0]} 个特征...")
                    anomaly_scores_list = []
                    for i in range(features.shape[0]):
                        if method_name == 'tc_osc':
                            score = clusterer.partial_fit(features[i])
                        elif method_name == 'dd_osc':
                            score = clusterer.process_frame(features[i])
                        else:
                            raise ValueError(f"不支持的在线聚类方法: {method_name}")

                        anomaly_scores_list.append(score)

                        # 收集数据（阶段1）
                        if data_collector is not None:
                            data_collector.on_single_point_processed(i, features[i], score)

                        if (i + 1) % 50 == 0:
                            print(f"    进度: {i+1}/{features.shape[0]}")

                    anomaly_scores = np.array(anomaly_scores_list)
                    print(f"  [增量处理] 完成，异常分数范围: [{np.min(anomaly_scores):.4f}, {np.max(anomaly_scores):.4f}]")
                    # 从聚类器内部状态获取标签（避免重新跑一遍）
                    if hasattr(clusterer._clusterer, 'dd_osc'):
                        labels = np.array(clusterer._clusterer.dd_osc.cluster_labels)
                    else:
                        labels = clusterer.predict(features)
                else:
                    labels = clusterer.fit_predict(features)
                    anomaly_scores = clusterer.compute_anomaly_scores(features)
            except Exception as e:
                print(f"[错误] {combo_name} 聚类分析失败: {e}")
                continue

            # 保存收集的数据（阶段1）
            if data_collector is not None:
                data_path = data_collector.save()
                print(f"  [数据收集] 数据已保存: {data_path}")

            # 生成帧图片（stable t-SNE模式）
            if args.enable_incremental_viz and args.generate_frames and viz_callback is not None:
                if viz_callback.config.tsne_stable_mode:
                    print(f"  [稳定模式] 重新生成可视化帧...")
                    viz_callback.regenerate_all_visualizations()
                    stats = viz_callback.get_statistics()
                    print(f"  [统计] 总帧数: {stats['total_frames']}, 保存帧数: {stats['frames_saved']}")

            # 生成视频
            if args.enable_incremental_viz and args.generate_video and viz_callback is not None:
                print(f"  [视频生成] 正在生成视频...")
                video_path = viz_callback.generate_video(
                    output_name=f"{args.video_name}_{combo_name}_incremental",
                    delete_frames=False
                )
                if video_path:
                    print(f"  [视频生成] 视频已保存: {video_path}")

            # 获取聚类中心
            cluster_centers = clusterer.get_cluster_centers()
            if cluster_centers is not None:
                print(f"  [信息] {combo_name} 聚类中心数量: {len(cluster_centers)}")

            # 聚类结果统计
            unique_labels = np.unique(labels)
            print(f"  [信息] {combo_name} 发现 {len(unique_labels)} 个簇")
            for label in unique_labels:
                count = np.sum(labels == label)
                print(f"    簇 {label}: {count} 个样本 ({count/len(labels)*100:.1f}%)")

            mean_score = np.mean(anomaly_scores)
            std_score = np.std(anomaly_scores)
            max_score = np.max(anomaly_scores)
            print(f"  [信息] {combo_name} 异常分数统计: 均值={mean_score:.4f}, 标准差={std_score:.4f}, 最大值={max_score:.4f}")

            # 存储结果
            all_results[combo_name] = {
                'labels': labels,
                'anomaly_scores': anomaly_scores,
                'cluster_centers': cluster_centers,
                'clusterer': clusterer
            }

    # 如果没有成功运行任何算法
    if not all_results:
        print("[错误] 没有成功运行任何聚类算法")
        return 1

    # 如果只运行了一个算法，使用它的结果
    if len(all_results) == 1:
        method_name = list(all_results.keys())[0]
        result = all_results[method_name]
        labels = result['labels']
        anomaly_scores = result['anomaly_scores']
        cluster_centers = result['cluster_centers']
        clusterer = result['clusterer']
    else:
        # 如果同时运行了两个算法，使用TC-OSC的结果作为主要结果（为了向后兼容）
        # 但我们会保存所有算法的结果
        if 'tc_osc' in all_results:
            result = all_results['tc_osc']
            labels = result['labels']
            anomaly_scores = result['anomaly_scores']
            cluster_centers = result['cluster_centers']
            clusterer = result['clusterer']
        else:
            # 如果没有TC-OSC，使用第一个算法的结果
            method_name = list(all_results.keys())[0]
            result = all_results[method_name]
            labels = result['labels']
            anomaly_scores = result['anomaly_scores']
            cluster_centers = result['cluster_centers']
            clusterer = result['clusterer']

    print()

    # 时间轴对齐（将片段级异常分数上采样到帧级）
    print("[4/4] 时间轴对齐和结果保存...")
    # 使用增强特征的帧数作为原始长度（增强特征已经上采样到帧级）
    original_length = features.shape[0]
    frame_level_scores = align_temporal_resolution(anomaly_scores, original_length)

    # 获取标注信息
    annotations = get_video_annotations(args.video_name, args.annotation_file)
    if annotations:
        print(f"[信息] 找到 {len(annotations)} 个标注段")
        for i, (start, end, label) in enumerate(annotations):
            print(f"  标注 {i+1}: 帧 {start}-{end}, 标签: {label}")

    # 保存主算法结果（为了向后兼容）
    primary_method = 'tc_osc' if 'tc_osc' in all_results else list(all_results.keys())[0]
    primary_result = all_results[primary_method]

    # 获取主算法的参数
    if primary_method == 'tc_osc':
        primary_cluster_kwargs = {
            'alpha': args.tc_osc_alpha,
            'gamma': args.tc_osc_gamma,
            'cluster_lr': args.tc_osc_cluster_lr,
            'novel_threshold': args.tc_osc_novel_threshold,
            'confirm_window': args.tc_osc_confirm_window,
            'max_clusters': args.tc_osc_max_clusters
        }
    else:  # dd_osc
        primary_cluster_kwargs = {
            'radius': args.dd_osc_radius,
            'decay_rate': args.dd_osc_decay_rate,
            'theta_sparse': args.dd_osc_theta_sparse,
            'theta_normal': args.dd_osc_theta_normal,
            'gamma': args.dd_osc_gamma,
            'k': args.dd_osc_k,
            'lr': args.dd_osc_lr,
            'epsilon': args.dd_osc_epsilon
        }

    # 保存主算法结果
    results_file = os.path.join(args.output_dir, f'{args.video_name}_{primary_method}_results.npz')
    np.savez(
        results_file,
        anomaly_scores=primary_result['anomaly_scores'],
        labels=primary_result['labels'],
        frame_level_scores=frame_level_scores,
        cluster_centers=primary_result['cluster_centers'],
        features_shape=features.shape,
        video_name=args.video_name,
        method=primary_method,
        cluster_kwargs=primary_cluster_kwargs,
        annotations=annotations
    )
    print(f"[成功] 主算法({primary_method})结果保存到: {results_file}")

    # 如果运行了多个算法，保存所有算法的结果到单独的文件
    if len(all_results) > 1:
        all_results_file = os.path.join(args.output_dir, f'{args.video_name}_all_algorithms_results.npz')

        # 准备所有算法的数据
        all_algorithms_data = {
            'features_shape': features.shape,
            'video_name': args.video_name,
            'annotations': annotations
        }

        # 添加每个算法的结果
        for method_name, result in all_results.items():
            all_algorithms_data[f'{method_name}_scores'] = result['anomaly_scores']
            all_algorithms_data[f'{method_name}_labels'] = result['labels']
            if result['cluster_centers'] is not None:
                all_algorithms_data[f'{method_name}_centers'] = result['cluster_centers']

        # 保存参数
        if 'tc_osc' in all_results:
            all_algorithms_data['tc_osc_params'] = {
                'alpha': args.tc_osc_alpha,
                'gamma': args.tc_osc_gamma,
                'cluster_lr': args.tc_osc_cluster_lr,
                'novel_threshold': args.tc_osc_novel_threshold,
                'confirm_window': args.tc_osc_confirm_window,
                'max_clusters': args.tc_osc_max_clusters
            }

        if 'dd_osc' in all_results:
            all_algorithms_data['dd_osc_params'] = {
                'radius': args.dd_osc_radius,
                'decay_rate': args.dd_osc_decay_rate,
                'theta_sparse': args.dd_osc_theta_sparse,
                'theta_normal': args.dd_osc_theta_normal,
                'gamma': args.dd_osc_gamma,
                'k': args.dd_osc_k,
                'lr': args.dd_osc_lr,
                'epsilon': args.dd_osc_epsilon
            }

        np.savez(all_results_file, **all_algorithms_data)
        print(f"[成功] 所有算法结果保存到: {all_results_file}")

    # 保存文本格式的结果
    txt_file = os.path.join(args.output_dir, f'{args.video_name}_{primary_method}_results.txt')
    with open(txt_file, 'w', encoding='utf-8') as f:
        f.write(f"# 视频聚类分析结果 ({primary_method.upper()})\n")
        f.write(f"# 视频名称: {args.video_name}\n")
        f.write(f"# 方法: {primary_method}\n")
        f.write(f"# 特征维度: {features.shape[1]}\n")
        f.write(f"# 总样本数: {len(features)}\n")
        f.write(f"\n")

        f.write(f"# {primary_method.upper()}参数\n")
        for key, value in primary_cluster_kwargs.items():
            f.write(f"# {key}: {value}\n")
        f.write(f"\n")

        f.write(f"# 聚类统计\n")
        primary_labels = primary_result['labels']
        unique_labels = np.unique(primary_labels)
        f.write(f"# 簇数量: {len(unique_labels)}\n")
        f.write(f"# 异常分数均值: {mean_score:.6f}\n")
        f.write(f"# 异常分数标准差: {std_score:.6f}\n")
        f.write(f"# 异常分数最大值: {max_score:.6f}\n")
        f.write(f"\n")

        f.write(f"# 标注信息\n")
        if annotations:
            for i, (start, end, label) in enumerate(annotations):
                f.write(f"# 标注 {i+1}: 帧 {start}-{end}, 标签: {label}\n")
        else:
            f.write(f"# 无标注信息\n")
        f.write(f"\n")

        f.write(f"# 异常分数 (片段级)\n")
        f.write(f"frame_idx,anomaly_score,cluster_label\n")
        for i, (score, label) in enumerate(zip(anomaly_scores, labels)):
            f.write(f"{i},{score:.6f},{label}\n")

    print(f"[成功] 文本结果保存到: {txt_file}")

    # 可视化 - 为每个算法生成异常分数曲线图 + t-SNE散点图
    if args.visualize:
        try:
            # 可视化目录：增量模式用incremental_viz，否则用output_dir
            if args.enable_incremental_viz:
                viz_dir = args.incremental_viz_output_dir
            else:
                viz_dir = args.output_dir
            os.makedirs(viz_dir, exist_ok=True)

            # 导入matplotlib并设置编码
            import matplotlib
            # 设置matplotlib使用英文字体，避免中文编码问题
            matplotlib.rcParams['font.family'] = 'DejaVu Sans'
            matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans']
            import matplotlib.pyplot as plt
            from src.visualization import TSNEVisualizer

            # 计算时间轴（所有算法共享）
            # 参考官方 visualize_false_positives.py 的实现
            n_samples = features.shape[0]  # 特征样本数量
            fps = 30  # 视频帧率
            clip_fps = 16  # 每个CLIP特征对应16帧（官方设计）
            total_frames = n_samples * clip_fps  # 总视频帧数
            total_time = total_frames / fps  # 总时间（秒）
            time_per_feature = total_time / n_samples if n_samples > 0 else 0
            time_axis = np.arange(n_samples) * time_per_feature

            # 为每个算法生成可视化图表
            for method_name, result in all_results.items():
                print(f"\n  [{method_name.upper()}可视化] 生成异常分数曲线图和t-SNE散点图...")

                # 获取当前算法的分数和标签
                current_anomaly_scores = result['anomaly_scores']
                current_labels = result['labels']
                current_cluster_centers = result['cluster_centers']

                # 生成参数组合字符串，用于文件名和标题
                if method_name == 'tc_osc':
                    param_str = (f"a{args.tc_osc_alpha:.2f}_g{args.tc_osc_gamma:.2f}"
                               f"_lr{args.tc_osc_cluster_lr:.2f}_t{args.tc_osc_novel_threshold:.2f}"
                               f"_w{args.tc_osc_confirm_window}_c{args.tc_osc_max_clusters}")
                    main_title = (f"{method_name.upper()} Analysis: α={args.tc_osc_alpha:.2f} γ={args.tc_osc_gamma:.2f}"
                                f" lr={args.tc_osc_cluster_lr:.2f} th={args.tc_osc_novel_threshold:.2f}"
                                f" w={args.tc_osc_confirm_window} c={args.tc_osc_max_clusters}\n"
                                f"{args.video_name}")
                else:  # dd_osc
                    param_str = (f"r{args.dd_osc_radius:.2f}_d{args.dd_osc_decay_rate:.2f}"
                               f"_s{args.dd_osc_theta_sparse:.1f}_n{args.dd_osc_theta_normal:.1f}"
                               f"_g{args.dd_osc_gamma:.2f}_k{args.dd_osc_k:.1f}_lr{args.dd_osc_lr:.2f}_e{args.dd_osc_epsilon:.2f}")
                    main_title = (f"{method_name.upper()} Analysis: r={args.dd_osc_radius:.2f} d={args.dd_osc_decay_rate:.2f}"
                                f" s={args.dd_osc_theta_sparse:.1f} n={args.dd_osc_theta_normal:.1f}"
                                f" g={args.dd_osc_gamma:.2f} k={args.dd_osc_k:.1f} lr={args.dd_osc_lr:.2f}"
                                f" e={args.dd_osc_epsilon:.2f}\n"
                                f"{args.video_name}")

                # 创建一个大图，包含两个子图
                fig = plt.figure(figsize=(16, 8))

                # 设置总标题
                fig.suptitle(main_title, fontsize=16, fontweight='bold', y=0.98)

                # 子图1：异常分数曲线图
                ax1 = plt.subplot(1, 2, 1)  # 1行2列，第1个子图



                # 绘制异常分数曲线
                ax1.plot(time_axis, current_anomaly_scores, 'b-', linewidth=1.5, label='Anomaly Score')

                # 设置子图1属性
                ax1.set_xlabel('Time (seconds)', fontsize=12)
                ax1.set_ylabel('Anomaly Score', fontsize=12)
                ax1.set_title(f'{method_name.upper()} Anomaly Score Curve over Time', fontsize=14, pad=10)
                ax1.grid(True, alpha=0.3)
                ax1.set_xlim([0, total_time])
                ax1.set_ylim([0, 1.1])

                # 添加标注背景（异常时间段）
                if annotations:
                    for start_frame, end_frame, ann_label in annotations:
                        if ann_label == 'B1':
                            start_time = start_frame / fps
                            end_time = end_frame / fps
                            ax1.axvspan(start_time, end_time, alpha=0.3, color='lightcoral', label=f'Anomaly: {ann_label}')

                # 添加图例
                handles1, labels1 = ax1.get_legend_handles_labels()
                by_label1 = dict(zip(labels1, handles1))
                if by_label1:
                    ax1.legend(by_label1.values(), by_label1.keys(), loc='upper right')

                # 子图2：t-SNE散点图
                ax2 = plt.subplot(1, 2, 2)  # 1行2列，第2个子图

                # 创建t-SNE可视化器
                print(f"  执行{method_name} t-SNE降维...")
                tsne_viz = TSNEVisualizer(perplexity=min(30, n_samples-1), n_iter=1000, random_state=42)

                # 执行t-SNE降维
                try:
                    features_2d = tsne_viz.fit_transform(features)

                    # 使用异常分数作为颜色映射
                    scatter = ax2.scatter(features_2d[:, 0], features_2d[:, 1],
                                         c=current_anomaly_scores, cmap='RdYlBu_r',
                                         alpha=0.6, s=50)

                    # 添加颜色条
                    cbar = plt.colorbar(scatter, ax=ax2, pad=0.02)
                    cbar.set_label('Anomaly Score', rotation=270, labelpad=20, fontsize=12)

                    # 标记异常时间段（如果可能）
                    if annotations:
                        # 找到异常时间段的样本索引
                        for start_frame, end_frame, ann_label in annotations:
                            if ann_label == 'B1':
                                # 将帧转换为片段索引
                                start_segment = start_frame // clip_fps
                                end_segment = end_frame // clip_fps



                                # 确保索引在范围内
                                start_segment = min(max(0, start_segment), n_samples-1)
                                end_segment = min(max(0, end_segment), n_samples-1)



                                if start_segment < len(features_2d) and end_segment < len(features_2d):
                                    # 绘制边界框或特殊标记
                                    for idx in range(start_segment, min(end_segment+1, len(features_2d))):
                                        ax2.scatter(features_2d[idx, 0], features_2d[idx, 1],
                                                   edgecolors='red', facecolors='none',
                                                   s=100, linewidth=2, alpha=0.5,
                                                   label='Anomaly Segment' if idx == start_segment else None)



                    # 设置子图2属性
                    ax2.set_xlabel('t-SNE Dimension 1', fontsize=12)
                    ax2.set_ylabel('t-SNE Dimension 2', fontsize=12)
                    ax2.set_title(f'{method_name.upper()} t-SNE Visualization of Feature Space', fontsize=14, pad=10)
                    ax2.grid(True, alpha=0.3)



                    # 添加图例（如果有异常标记）
                    handles2, labels2 = ax2.get_legend_handles_labels()
                    by_label2 = dict(zip(labels2, handles2))
                    if by_label2:
                        ax2.legend(by_label2.values(), by_label2.keys(), loc='best')

                except Exception as tsne_error:
                    print(f"  {method_name} t-SNE降维失败: {tsne_error}")
                    # 如果t-SNE失败，显示错误信息
                    ax2.text(0.5, 0.5, f'{method_name} t-SNE failed: {str(tsne_error)[:50]}...',
                            horizontalalignment='center', verticalalignment='center',
                            transform=ax2.transAxes, fontsize=10, color='red')
                    ax2.set_title(f'{method_name.upper()} t-SNE Visualization (Failed)', fontsize=14, pad=10)
                    ax2.set_xlabel('')
                    ax2.set_ylabel('')
                    ax2.set_xticks([])
                    ax2.set_yticks([])
                    ax2.grid(False)


                # 调整布局
                plt.tight_layout(rect=[0, 0, 1, 0.96])

                # 保存图片
                combined_plot_path = os.path.join(viz_dir, f'{method_name}_analysis_{param_str}.png')
                plt.savefig(combined_plot_path, dpi=150, bbox_inches='tight')
                plt.close(fig)


                print(f"  {method_name} 组合分析图保存到: {combined_plot_path}")
                print(f"  参数组合: {param_str}")
                print(f"  [{method_name.upper()}可视化] 完成！")



        except Exception as e:
            print(f"[警告] 可视化失败: {e}")
            import traceback
            traceback.print_exc()

            # 获取样本数
            n_samples = len(anomaly_scores)

            # 创建时间轴（假设每个特征片段对应16帧，30fps视频）
            fps = 30
            clip_fps = 16  # 每个CLIP特征对应的帧数
            total_frames = n_samples * clip_fps
            total_time = total_frames / fps  # 总秒数

            # 时间轴（秒）
            time_axis = np.arange(n_samples) * (total_time / n_samples)

            # 生成参数组合字符串，用于文件名和标题
            param_str = f"a{args.tc_osc_alpha:.2f}_g{args.tc_osc_gamma:.2f}_lr{args.tc_osc_cluster_lr:.2f}_t{args.tc_osc_novel_threshold:.2f}_w{args.tc_osc_confirm_window}_c{args.tc_osc_max_clusters}"

            # 图片总标题，包含所有参数信息
            main_title = f"TC-OSC Analysis: α={args.tc_osc_alpha:.2f} γ={args.tc_osc_gamma:.2f} lr={args.tc_osc_cluster_lr:.2f} th={args.tc_osc_novel_threshold:.2f} w={args.tc_osc_confirm_window} c={args.tc_osc_max_clusters}\n{args.video_name}"

            # 创建一个大图，包含两个子图
            fig = plt.figure(figsize=(16, 8))

            # 设置总标题
            fig.suptitle(main_title, fontsize=16, fontweight='bold', y=0.98)

            # 子图1：异常分数曲线图
            ax1 = plt.subplot(1, 2, 1)  # 1行2列，第1个子图

            # 添加标注背景（异常时间段）
            if annotations:
                for start_frame, end_frame, ann_label in annotations:
                    start_time = start_frame / fps
                    end_time = end_frame / fps

                    # 确定颜色：B1标签为异常（红色）
                    if ann_label == 'B1':
                        color = 'lightcoral'
                        alpha = 0.3
                        ax1.axvspan(start_time, end_time, alpha=alpha, color=color, label=f'Anomaly: {ann_label}')

            # 绘制异常分数曲线
            ax1.plot(time_axis, anomaly_scores, 'b-', linewidth=1.5, label='Anomaly Score')

            # 设置子图1属性
            ax1.set_xlabel('Time (seconds)', fontsize=12)
            ax1.set_ylabel('Anomaly Score', fontsize=12)
            ax1.set_title('Anomaly Score Curve over Time', fontsize=14, pad=10)
            ax1.grid(True, alpha=0.3)
            ax1.set_xlim([0, total_time])
            ax1.set_ylim([0, 1.1])

            # 添加图例
            handles1, labels1 = ax1.get_legend_handles_labels()
            # 去重
            by_label1 = dict(zip(labels1, handles1))
            if by_label1:  # 只在有图例时添加
                ax1.legend(by_label1.values(), by_label1.keys(), loc='upper right')

            # 子图2：t-SNE散点图
            ax2 = plt.subplot(1, 2, 2)  # 1行2列，第2个子图

            # 创建t-SNE可视化器
            print("  执行t-SNE降维...")
            tsne_viz = TSNEVisualizer(perplexity=min(30, n_samples-1), n_iter=1000, random_state=42)

            # 执行t-SNE降维
            try:
                features_2d = tsne_viz.fit_transform(features)

                # 使用异常分数作为颜色映射
                scatter = ax2.scatter(features_2d[:, 0], features_2d[:, 1],
                                     c=anomaly_scores, cmap='RdYlBu_r',
                                     alpha=0.6, s=50)

                # 添加颜色条
                cbar = plt.colorbar(scatter, ax=ax2, pad=0.02)
                cbar.set_label('Anomaly Score', rotation=270, labelpad=20, fontsize=12)

                # 标记异常时间段（如果可能）
                if annotations:
                    # 找到异常时间段的样本索引
                    for start_frame, end_frame, ann_label in annotations:
                        if ann_label == 'B1':
                            # 将帧转换为片段索引
                            start_segment = start_frame // clip_fps
                            end_segment = end_frame // clip_fps

                            # 确保索引在范围内
                            start_segment = min(max(0, start_segment), n_samples-1)
                            end_segment = min(max(0, end_segment), n_samples-1)

                            # 标记这些片段
                            if start_segment < len(features_2d) and end_segment < len(features_2d):
                                # 绘制边界框或特殊标记
                                for idx in range(start_segment, min(end_segment+1, len(features_2d))):
                                    ax2.scatter(features_2d[idx, 0], features_2d[idx, 1],
                                               edgecolors='red', facecolors='none',
                                               s=100, linewidth=2, alpha=0.5,
                                               label='Anomaly Segment' if idx == start_segment else None)

                # 设置子图2属性
                ax2.set_xlabel('t-SNE Dimension 1', fontsize=12)
                ax2.set_ylabel('t-SNE Dimension 2', fontsize=12)
                ax2.set_title('t-SNE Visualization of Feature Space', fontsize=14, pad=10)
                ax2.grid(True, alpha=0.3)

                # 添加图例（如果有异常标记）
                handles2, labels2 = ax2.get_legend_handles_labels()
                by_label2 = dict(zip(labels2, handles2))
                if by_label2:
                    ax2.legend(by_label2.values(), by_label2.keys(), loc='best')

                print("  t-SNE降维完成")

            except Exception as tsne_error:
                print(f"  t-SNE降维失败: {tsne_error}")
                # 如果t-SNE失败，显示错误信息
                ax2.text(0.5, 0.5, f't-SNE failed: {str(tsne_error)[:50]}...',
                        horizontalalignment='center', verticalalignment='center',
                        transform=ax2.transAxes, fontsize=10, color='red')
                ax2.set_title('t-SNE Visualization (Failed)', fontsize=14, pad=10)
                ax2.set_xlabel('')
                ax2.set_ylabel('')
                ax2.set_xticks([])
                ax2.set_yticks([])
                ax2.grid(False)

            # 调整布局
            plt.tight_layout(rect=[0, 0, 1, 0.96])  # 为总标题留出空间

            # 保存图片
            combined_plot_path = os.path.join(viz_dir, f'combined_analysis_{param_str}.png')
            plt.savefig(combined_plot_path, dpi=150, bbox_inches='tight')
            plt.close(fig)

            print(f"  组合分析图保存到: {combined_plot_path}")
            print(f"  参数组合: {param_str}")

            # 也单独保存异常分数曲线图（可选）
            # fig2, ax3 = plt.subplots(figsize=(14, 7))
            # ax3.plot(time_axis, anomaly_scores, 'b-', linewidth=1.5, label='Anomaly Score')
            # if annotations:
            #     for start_frame, end_frame, ann_label in annotations:
            #         if ann_label == 'B1':
            #             start_time = start_frame / fps
            #             end_time = end_frame / fps
            #             ax3.axvspan(start_time, end_time, alpha=0.3, color='lightcoral', label=f'Anomaly: {ann_label}')
            # ax3.set_xlabel('Time (seconds)', fontsize=12)
            # ax3.set_ylabel('Anomaly Score', fontsize=12)
            # ax3.set_title(f'Anomaly Score Curve - {video_name}', fontsize=14, pad=15)
            # ax3.grid(True, alpha=0.3)
            # ax3.set_xlim([0, total_time])
            # ax3.set_ylim([0, 1.1])
            # handles3, labels3 = ax3.get_legend_handles_labels()
            # by_label3 = dict(zip(labels3, handles3))
            # if by_label3:
            #     ax3.legend(by_label3.values(), by_label3.keys(), loc='upper right')
            # plt.tight_layout()
            # score_plot_path = os.path.join(viz_dir, f'anomaly_score_{param_str}.png')
            # plt.savefig(score_plot_path, dpi=150, bbox_inches='tight')
            # plt.close(fig2)
            # print(f"  异常分数曲线图保存到: {score_plot_path}")

            print(f"[成功] 可视化完成！")

        except Exception as e:
            print(f"[警告] 可视化失败: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n[完成] 分析完成！")
    print(f"结果文件: {results_file}")
    print(f"文本结果: {txt_file}")
    if args.visualize:
        print(f"可视化目录: {viz_dir}")

    return 0


if __name__ == "__main__":
    sys.exit(main())