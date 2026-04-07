#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
密度驱动在线球面聚类 (DD-OSC, Density-Driven Online Spherical Clustering)

核心思想：摒弃单一的距离判定。只有当特征"远离正常簇（距离远）"
且 "持续发生形成了局部密集微聚类（密度大）" 时，才输出高异常分数。
如果是短暂的偏离（距离远但周围稀疏），应输出低异常分数。

算法特点：
1. 单次扫描 (Single-pass) 数据流处理
2. 基于微聚类的动态演化
3. 全局密度衰减适应动态环境
4. 连续概率映射：Score_t = F_dist * F_density
"""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple
import math
from .base_clusterer import BaseClusterer


class MicroCluster:
    """微聚类数据结构"""

    def __init__(self, center: np.ndarray, weight: float = 1.0):
        """
        初始化微聚类

        Args:
            center: 簇中心向量 (已归一化)
            weight: 初始权重/密度
        """
        self.center = center.copy()  # 簇中心，已L2归一化
        self.weight = weight  # 权重/密度值

    def update(self, new_center: np.ndarray, lr: float, weight_increment: float = 1.0):
        """
        更新微聚类

        Args:
            new_center: 新特征向量 (已归一化)
            lr: 学习率
            weight_increment: 权重增量
        """
        # 更新中心
        self.center = self.center + lr * (new_center - self.center)
        # L2归一化回单位球面
        norm = np.linalg.norm(self.center)
        if norm > 0:
            self.center = self.center / norm

        # 更新权重
        self.weight += weight_increment

    def decay(self, decay_rate: float):
        """
        权重衰减

        Args:
            decay_rate: 衰减因子
        """
        self.weight *= decay_rate


class DDOSC_Clusterer:
    """
    密度驱动在线球面聚类核心实现

    参数说明：
    - radius: 簇半径阈值，用于判断是否属于同一个微聚类 (默认: 0.15)
    - decay_rate: 衰减因子，用于遗忘历史数据 (默认: 0.99)
    - theta_sparse: 稀疏阈值，区分噪声簇与异常簇的分界线 (默认: 5.0)
    - theta_normal: 正常阈值，区分异常簇与正常主体簇的分界线 (默认: 50.0)
    - gamma: 距离平滑系数 (默认: 0.1)
    - k: 密度映射的陡峭程度 (默认: 2.0)
    - lr: 簇中心更新学习率 (默认: 0.05)
    - epsilon: 死亡簇清理阈值 (默认: 0.01)
    """

    def __init__(
        self,
        radius: float = 0.15,
        decay_rate: float = 0.99,
        theta_sparse: float = 5.0,
        theta_normal: float = 50.0,
        gamma: float = 0.1,
        k: float = 2.0,
        lr: float = 0.05,
        epsilon: float = 0.01
    ):
        # 算法参数
        self.radius = radius  # 簇半径阈值
        self.decay_rate = decay_rate  # 衰减因子
        self.theta_sparse = theta_sparse  # 稀疏阈值
        self.theta_normal = theta_normal  # 正常阈值
        self.gamma = gamma  # 距离平滑系数
        self.k = k  # 密度映射陡峭度
        self.lr = lr  # 学习率
        self.epsilon = epsilon  # 死亡簇阈值

        # 算法状态
        self.micro_clusters = []  # 微聚类集合 MC
        self.scores = []  # 存储所有异常分数
        self.cluster_labels = []  # 存储聚类标签

        # 状态标志
        self.is_initialized = False
        self.frame_count = 0

    def reset(self):
        """重置算法状态"""
        self.micro_clusters = []
        self.scores = []
        self.cluster_labels = []
        self.is_initialized = False
        self.frame_count = 0

    def _l2_normalize(self, vector: np.ndarray) -> np.ndarray:
        """L2归一化向量到单位球面"""
        norm = np.linalg.norm(vector)
        if norm > 0:
            return vector / norm
        return vector

    def _cosine_distance(self, x1: np.ndarray, x2: np.ndarray) -> float:
        """计算余弦距离：1 - cos(theta)"""
        # 确保向量已归一化
        x1_norm = self._l2_normalize(x1)
        x2_norm = self._l2_normalize(x2)

        # 计算余弦相似度
        cos_sim = np.dot(x1_norm, x2_norm)
        # 限制在有效范围内，避免数值误差
        cos_sim = max(-1.0, min(1.0, cos_sim))

        # 返回余弦距离
        return 1.0 - cos_sim

    def _find_nearest_micro_cluster(self, x: np.ndarray) -> Tuple[Optional[MicroCluster], float, int]:
        """
        寻找最近的微聚类

        Returns:
            (最近微聚类, 最小距离, 索引)
        """
        if not self.micro_clusters:
            return None, float('inf'), -1

        min_distance = float('inf')
        nearest_cluster = None
        nearest_idx = -1

        for idx, mc in enumerate(self.micro_clusters):
            distance = self._cosine_distance(x, mc.center)
            if distance < min_distance:
                min_distance = distance
                nearest_cluster = mc
                nearest_idx = idx

        return nearest_cluster, min_distance, nearest_idx

    def _global_density_decay(self):
        """全局密度衰减 (适应动态环境)"""
        # 衰减所有微聚类的权重
        for mc in self.micro_clusters:
            mc.decay(self.decay_rate)

        # 清理死亡簇
        self.micro_clusters = [
            mc for mc in self.micro_clusters
            if mc.weight >= self.epsilon
        ]

    def _get_normal_clusters(self) -> List[MicroCluster]:
        """
        获取正常主体簇集合 (MNC_set)

        Returns:
            正常主体微聚类列表
        """
        # 所有权重 >= theta_normal 的簇
        normal_clusters = [
            mc for mc in self.micro_clusters
            if mc.weight >= self.theta_normal
        ]

        # 如果为空，返回权重最大的簇作为兜底
        if not normal_clusters and self.micro_clusters:
            normal_clusters = [max(self.micro_clusters, key=lambda mc: mc.weight)]

        return normal_clusters

    def _compute_distance_component(self, x: np.ndarray, normal_clusters: List[MicroCluster]) -> float:
        """
        计算与正常主体的全局偏离度 (F_dist)

        F_dist = 1 - exp( -(D_normal^2) / (2 * gamma^2) )
        """
        if not normal_clusters:
            return 0.0

        # 找到与正常主体簇的最小余弦距离
        min_distance = min([
            self._cosine_distance(x, mc.center)
            for mc in normal_clusters
        ])

        # 计算F_dist (基于高斯函数映射)
        exponent = -(min_distance ** 2) / (2.0 * self.gamma ** 2)
        f_dist = 1.0 - math.exp(exponent)

        # 确保在[0, 1]范围内
        return max(0.0, min(1.0, f_dist))

    def _compute_density_component(self, mc: MicroCluster) -> float:
        """
        计算局部密集程度 (F_density)

        F_density = 1 / ( 1 + exp( -k * (mc.W - theta_sparse) ) )
        """
        # 计算sigmoid函数值
        exponent = -self.k * (mc.weight - self.theta_sparse)
        f_density = 1.0 / (1.0 + math.exp(exponent))

        # 确保在[0, 1]范围内
        return max(0.0, min(1.0, f_density))

    def process_frame(self, x: np.ndarray) -> float:
        """
        处理单帧特征

        Args:
            x: 原始特征向量 (512维)

        Returns:
            当前帧的异常分数 Score_t
        """
        # 1. 特征归一化
        x_norm = self._l2_normalize(x)

        # 2. 寻找最近的微聚类
        nearest_mc, min_distance, mc_idx = self._find_nearest_micro_cluster(x_norm)

        # 如果MC为空，强制初始化第一个簇为正常簇
        if not self.micro_clusters:
            new_mc = MicroCluster(x_norm, self.theta_normal)
            self.micro_clusters.append(new_mc)
            nearest_mc = new_mc
            min_distance = 0.0
            mc_idx = 0
            self.is_initialized = True
            self.scores.append(0.0)  # 初始帧分数为0
            self.cluster_labels.append(0)
            self.frame_count += 1
            return 0.0

        # 3. 状态更新与簇演化
        if min_distance <= self.radius:
            # 吸收进入现有簇
            nearest_mc.update(x_norm, self.lr, weight_increment=1.0)
            current_mc = nearest_mc
        else:
            # 周围空旷，建立全新的稀疏微聚类
            new_mc = MicroCluster(x_norm, weight=1.0)
            self.micro_clusters.append(new_mc)
            current_mc = new_mc
            mc_idx = len(self.micro_clusters) - 1

        # 4. 全局密度衰减
        self._global_density_decay()

        # 5. 划分正常主体簇集合
        normal_clusters = self._get_normal_clusters()

        # 6. 计算异常分数 (核心数学映射)
        # 6.1 计算与正常主体的全局偏离度
        f_dist = self._compute_distance_component(x_norm, normal_clusters)

        # 6.2 计算局部密集程度
        f_density = self._compute_density_component(current_mc)

        # 6.3 最终得分
        score = f_dist * f_density

        # 存储结果
        self.scores.append(score)
        self.cluster_labels.append(mc_idx)
        self.frame_count += 1

        return score

    def process_batch(self, features: np.ndarray) -> np.ndarray:
        """
        批量处理特征

        Args:
            features: 特征矩阵 [N, 512]

        Returns:
            异常分数数组 [N]
        """
        scores = []
        for i in range(features.shape[0]):
            score = self.process_frame(features[i])
            scores.append(score)

        return np.array(scores)

    def get_statistics(self) -> Dict[str, Any]:
        """获取算法统计信息"""
        return {
            'num_micro_clusters': len(self.micro_clusters),
            'avg_cluster_weight': np.mean([mc.weight for mc in self.micro_clusters]) if self.micro_clusters else 0.0,
            'max_cluster_weight': max([mc.weight for mc in self.micro_clusters]) if self.micro_clusters else 0.0,
            'min_cluster_weight': min([mc.weight for mc in self.micro_clusters]) if self.micro_clusters else 0.0,
            'num_normal_clusters': len(self._get_normal_clusters()),
            'frame_count': self.frame_count,
            'avg_score': np.mean(self.scores) if self.scores else 0.0,
        }


class DDOSC_ClustererWrapper(BaseClusterer):
    """
    DD-OSC聚类器包装类，兼容BaseClusterer接口
    """

    def __init__(
        self,
        radius: float = 0.15,
        decay_rate: float = 0.99,
        theta_sparse: float = 5.0,
        theta_normal: float = 50.0,
        gamma: float = 0.1,
        k: float = 2.0,
        lr: float = 0.05,
        epsilon: float = 0.01
    ):
        super().__init__()
        self.dd_osc = DDOSC_Clusterer(
            radius=radius,
            decay_rate=decay_rate,
            theta_sparse=theta_sparse,
            theta_normal=theta_normal,
            gamma=gamma,
            k=k,
            lr=lr,
            epsilon=epsilon
        )

        # 用于时间滑动窗口平滑
        self.smooth_window_size = 3

    def fit(self, features: np.ndarray):
        """训练模型（DD-OSC是单次扫描，这里直接处理）"""
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        """预测聚类标签"""
        # 处理所有帧
        self.predict_and_score(features)
        # 返回聚类标签
        return np.array(self.dd_osc.cluster_labels)

    def compute_anomaly_scores(self, features: np.ndarray) -> np.ndarray:
        """计算异常分数"""
        return self.predict_and_score(features)

    def predict_and_score(self, features: np.ndarray) -> np.ndarray:
        """
        预测并计算分数，使用时间滑动窗口平滑

        Args:
            features: 特征矩阵 [N, 512]

        Returns:
            平滑后的异常分数数组 [N]
        """
        # 处理所有帧
        raw_scores = self.dd_osc.process_batch(features)

        # 对scores数组进行一次均值平滑（大小为3的时间滑动窗口）
        if len(raw_scores) > 0:
            smoothed_scores = []
            for i in range(len(raw_scores)):
                # 获取窗口
                start = max(0, i - self.smooth_window_size // 2)
                end = min(len(raw_scores), i + self.smooth_window_size // 2 + 1)
                window_scores = raw_scores[start:end]

                # 计算均值
                smoothed_score = np.mean(window_scores)
                smoothed_scores.append(smoothed_score)

            return np.array(smoothed_scores)
        else:
            return raw_scores

    def process_frame(self, x: np.ndarray) -> float:
        """单帧在线处理"""
        return self.dd_osc.process_frame(x)

    def get_cluster_centers(self) -> np.ndarray:
        """获取聚类中心"""
        if self.dd_osc.micro_clusters:
            centers = np.array([mc.center for mc in self.dd_osc.micro_clusters])
            return centers
        return None

    def get_statistics(self) -> Dict[str, Any]:
        """获取算法统计信息"""
        return self.dd_osc.get_statistics()

    def reset(self):
        """重置算法状态"""
        self.dd_osc.reset()


if __name__ == "__main__":
    # 测试代码
    import time

    # 创建测试数据
    np.random.seed(42)
    n_samples = 1000
    n_features = 512

    # 生成随机特征（模拟正常数据）
    normal_features = np.random.randn(n_samples, n_features)
    # 归一化到单位球面
    normal_features = normal_features / np.linalg.norm(normal_features, axis=1, keepdims=True)

    print("测试DD-OSC算法...")
    print(f"数据形状: {normal_features.shape}")

    # 创建DD-OSC聚类器
    dd_osc = DDOSC_ClustererWrapper(
        radius=0.15,
        decay_rate=0.99,
        theta_sparse=5.0,
        theta_normal=50.0,
        gamma=0.1,
        k=2.0,
        lr=0.05,
        epsilon=0.01
    )

    # 处理数据
    start_time = time.time()
    scores = dd_osc.compute_anomaly_scores(normal_features)
    end_time = time.time()

    print(f"处理时间: {end_time - start_time:.4f} 秒")
    print(f"异常分数统计: 均值={np.mean(scores):.4f}, 标准差={np.std(scores):.4f}")
    print(f"分数范围: [{np.min(scores):.4f}, {np.max(scores):.4f}]")

    # 获取统计信息
    stats = dd_osc.get_statistics()
    print(f"微聚类数量: {stats['num_micro_clusters']}")
    print(f"正常簇数量: {stats['num_normal_clusters']}")
    print(f"平均簇权重: {stats['avg_cluster_weight']:.2f}")