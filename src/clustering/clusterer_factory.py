#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
聚类器工厂模块
使用工厂模式创建聚类器（支持TC-OSC和DD-OSC）
"""

from enum import Enum
from .tc_osc import TCOSC_ClustererWrapper
from .dd_osc import DDOSC_ClustererWrapper


class ClusteringMethod(Enum):
    """聚类方法枚举"""
    TEMPORALLY_COHERENT_ONLINE_SPHERICAL = "tc_osc"
    DENSITY_DRIVEN_ONLINE_SPHERICAL = "dd_osc"


class ClustererFactory:
    """聚类器工厂类"""

    _clusterer_map = {
        ClusteringMethod.TEMPORALLY_COHERENT_ONLINE_SPHERICAL: TCOSC_ClustererWrapper,
        ClusteringMethod.DENSITY_DRIVEN_ONLINE_SPHERICAL: DDOSC_ClustererWrapper
    }

    @classmethod
    def create_clusterer(cls, method: ClusteringMethod, **kwargs):
        """
        创建聚类器实例

        Args:
            method: 聚类方法枚举（支持'tc_osc'和'dd_osc'）
            **kwargs: 聚类器参数
                TC-OSC参数:
                - alpha: EMA平滑系数（默认: 0.2）
                - gamma: 高斯核宽度（默认: 0.15）
                - cluster_lr: 簇中心更新学习率（默认: 0.05）
                - novel_threshold: 新模式判定阈值（默认: 0.8）
                - confirm_window: 确认窗口大小（默认: 5）
                - max_clusters: 最大簇数量（默认: 10）

                DD-OSC参数:
                - radius: 簇半径阈值（默认: 0.15）
                - decay_rate: 衰减因子（默认: 0.99）
                - theta_sparse: 稀疏阈值（默认: 5.0）
                - theta_normal: 正常阈值（默认: 50.0）
                - gamma: 距离平滑系数（默认: 0.1）
                - k: 密度映射陡峭度（默认: 2.0）
                - lr: 学习率（默认: 0.05）
                - epsilon: 死亡簇阈值（默认: 0.01）

        Returns:
            聚类器实例

        Raises:
            ValueError: 如果指定的聚类方法不支持
        """
        if method not in cls._clusterer_map:
            raise ValueError(
                f"Unsupported clustering method: {method}. "
                f"Supported methods: {[m.value for m in cls._clusterer_map.keys()]}"
            )

        clusterer_class = cls._clusterer_map[method]
        return clusterer_class(**kwargs)

    @classmethod
    def from_string(cls, method_str: str, **kwargs):
        """
        从字符串创建聚类器

        Args:
            method_str: 聚类方法字符串（支持"tc_osc"和"dd_osc"）
            **kwargs: 聚类器参数

        Returns:
            聚类器实例

        Raises:
            ValueError: 如果指定的聚类方法不支持
        """
        # 映射字符串到枚举
        method_map = {
            "tc_osc": ClusteringMethod.TEMPORALLY_COHERENT_ONLINE_SPHERICAL,
            "dd_osc": ClusteringMethod.DENSITY_DRIVEN_ONLINE_SPHERICAL
        }

        if method_str not in method_map:
            raise ValueError(
                f"Unsupported clustering method: {method_str}. "
                f"Supported methods: {list(method_map.keys())}"
            )

        return cls.create_clusterer(method_map[method_str], **kwargs)

    @classmethod
    def get_available_methods(cls):
        """
        获取所有可用的聚类方法

        Returns:
            可用方法列表 ["tc_osc", "dd_osc"]
        """
        return ["tc_osc", "dd_osc"]

    @classmethod
    def get_method_info(cls, method: ClusteringMethod = None):
        """
        获取聚类算法的信息

        Args:
            method: 聚类方法枚举（可选，默认为TC-OSC）

        Returns:
            聚类方法信息字典
        """
        if method is None or method == ClusteringMethod.TEMPORALLY_COHERENT_ONLINE_SPHERICAL:
            # TC-OSC信息
            return {
                'name': 'TC-OSC (Temporally-Coherent Online Spherical Clustering)',
                'description': '专门为视频异常检测设计的时间一致性在线球面聚类算法',
                'parameters': [
                    'alpha: EMA平滑系数（建议0.2）',
                    'gamma: 高斯核宽度（建议0.15）',
                    'cluster_lr: 簇中心更新学习率（建议0.05）',
                    'novel_threshold: 新模式判定阈值（建议0.8）',
                    'confirm_window: 确认窗口大小（建议5）',
                    'max_clusters: 最大簇数量（建议10）'
                ],
                'pros': [
                    '消除异常分数曲线震荡',
                    '自动发现新的正常模式',
                    '在线学习，无需离线训练',
                    '特征级时间平滑',
                    '延迟确认机制避免噪声触发'
                ],
                'cons': [
                    '参数需要适当调整',
                    '可能需要较大的确认窗口',
                    '仅支持球面距离度量'
                ]
            }
        elif method == ClusteringMethod.DENSITY_DRIVEN_ONLINE_SPHERICAL:
            # DD-OSC信息
            return {
                'name': 'DD-OSC (Density-Driven Online Spherical Clustering)',
                'description': '密度驱动在线球面聚类算法，结合距离和密度判定异常',
                'parameters': [
                    'radius: 簇半径阈值（建议0.15）',
                    'decay_rate: 衰减因子（建议0.99）',
                    'theta_sparse: 稀疏阈值（建议5.0）',
                    'theta_normal: 正常阈值（建议50.0）',
                    'gamma: 距离平滑系数（建议0.1）',
                    'k: 密度映射陡峭度（建议2.0）',
                    'lr: 学习率（建议0.05）',
                    'epsilon: 死亡簇阈值（建议0.01）'
                ],
                'pros': [
                    '距离+密度双重判定，降低误检',
                    '自动遗忘历史数据，适应动态环境',
                    '连续概率映射，无生硬阈值',
                    '在线学习，无需离线训练',
                    '有效区分正常噪声与异常事件'
                ],
                'cons': [
                    '参数较多，需要仔细调优',
                    '对数据分布有要求（球面）',
                    '可能需要较大的样本量'
                ]
            }
        else:
            raise ValueError(f"Unsupported clustering method: {method}. Supported methods: {[m.value for m in ClusteringMethod]}")

    @staticmethod
    def normalize_features_for_clustering(features, method=None, epsilon=1e-8, verbose=False):
        """
        特征归一化函数（TC-OSC专用）

        TC-OSC基于余弦距离，强烈推荐L2归一化以进行公平的球面距离计算。

        Args:
            features: 输入特征矩阵 [N, D]
            method: 聚类方法（忽略，仅用于兼容性）
            epsilon: 避免除零错误的小值
            verbose: 是否输出详细信息

        Returns:
            归一化后的特征矩阵
        """
        import numpy as np

        if features is None or len(features) == 0:
            return features

        if verbose:
            print("[归一化] 对特征进行L2归一化（TC-OSC必需）...")

        # 执行L2归一化
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        norms_safe = np.where(norms < epsilon, epsilon, norms)
        features_normalized = features / norms_safe

        if verbose:
            norms_after = np.linalg.norm(features_normalized, axis=1)
            mean_norm_after = np.mean(norms_after)
            std_norm_after = np.std(norms_after)
            print(f"[归一化] 归一化后范数统计: 均值={mean_norm_after:.6f}, 标准差={std_norm_after:.6f}")
            print(f"[归一化] 归一化完成")

        return features_normalized

    @classmethod
    def get_normalization_recommendation(cls, method=None):
        """
        获取归一化建议（TC-OSC专用）

        Returns:
            TC-OSC归一化建议信息
        """
        return {
            'recommended': True,
            'reason': 'TC-OSC基于余弦距离，L2归一化确保所有特征向量位于单位球面上',
            'benefit': '公平的球面距离计算，消除尺度影响，提高聚类质量',
            'note': 'TC-OSC算法强烈要求进行L2归一化'
        }


# 为向后兼容性提供快捷方式
create_clusterer = ClustererFactory.create_clusterer
from_string = ClustererFactory.from_string
get_available_methods = ClustererFactory.get_available_methods
get_method_info = ClustererFactory.get_method_info
normalize_features_for_clustering = ClustererFactory.normalize_features_for_clustering
get_normalization_recommendation = ClustererFactory.get_normalization_recommendation