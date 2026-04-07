#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
TC-OSC (Temporally-Coherent Online Spherical Clustering) 算法

专门用于解决视频异常检测中异常分数曲线震荡问题，
并自动识别新的正常模式以降低误检率。

核心机制：
1. 特征级指数滑动平均 (Feature EMA) - 平滑连续视频特征
2. 球面余弦距离 - 衡量特征与簇中心的相似性
3. 高斯核概率映射 - 将距离映射为平滑的异常分数
4. 延迟确认机制 - 避免噪声触发新簇创建
"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from collections import deque


class TCOSC_Clusterer:
    """
    TC-OSC聚类器核心实现

    参数说明：
    - alpha: 特征EMA平滑系数（越小越平滑，建议0.2）
    - gamma: 高斯核宽度（控制距离→分数的映射灵敏度，建议0.15）
    - cluster_lr: 簇中心更新学习率（建议0.05）
    - novel_threshold: 判定为新模式的分数阈值（建议0.8）
    - confirm_window: 连续多少帧超过阈值才创建新簇（建议5）
    - max_clusters: 最大簇数量限制（建议10）
    """

    def __init__(
        self,
        alpha: float = 0.2,
        gamma: float = 0.15,
        cluster_lr: float = 0.05,
        novel_threshold: float = 0.8,
        confirm_window: int = 5,
        max_clusters: int = 10
    ):
        # 算法参数
        self.alpha = alpha  # EMA平滑系数
        self.gamma = gamma  # 高斯核宽度
        self.cluster_lr = cluster_lr  # 簇中心学习率
        self.novel_threshold = novel_threshold  # 新模式阈值
        self.confirm_window = confirm_window  # 确认窗口大小
        self.max_clusters = max_clusters  # 最大簇数

        # 算法状态
        self.clusters = []  # 簇中心列表，每个中心是L2归一化的向量
        self.cluster_weights = []  # 簇权重（样本计数）
        self.prev_smoothed_feature = None  # 上一帧平滑特征
        self.novel_buffer = 0  # 连续高分数帧计数器
        self.is_initialized = False  # 是否已初始化

        # 统计信息
        self.n_samples_processed = 0
        self.anomaly_scores_history = []  # 历史异常分数

    def _l2_normalize(self, x: np.ndarray) -> np.ndarray:
        """L2归一化向量"""
        norm = np.linalg.norm(x)
        if norm > 0:
            return x / norm
        return x

    def _smooth_feature_ema(self, x: np.ndarray) -> np.ndarray:
        """
        特征级指数滑动平均

        S_t = α * X_t + (1 - α) * S_{t-1}
        然后重新归一化到单位球面
        """
        if self.prev_smoothed_feature is None:
            # 第一帧，直接使用输入特征
            smoothed = x.copy()
        else:
            # EMA平滑
            smoothed = self.alpha * x + (1 - self.alpha) * self.prev_smoothed_feature

        # 归一化到单位球面
        smoothed_normalized = self._l2_normalize(smoothed)
        self.prev_smoothed_feature = smoothed.copy()

        return smoothed_normalized

    def _cosine_distance(self, x: np.ndarray, y: np.ndarray) -> float:
        """
        计算余弦距离

        D = 1 - (x·y) / (||x||·||y||)
        由于输入已归一化，可简化为 D = 1 - x·y
        """
        # 确保向量已归一化
        x_norm = self._l2_normalize(x)
        y_norm = self._l2_normalize(y)

        # 计算余弦相似度
        cosine_sim = np.dot(x_norm, y_norm)
        # 限制在[-1, 1]范围内，避免浮点误差
        cosine_sim = np.clip(cosine_sim, -1.0, 1.0)

        # 余弦距离
        distance = 1.0 - cosine_sim
        return max(distance, 0.0)  # 确保非负

    def _gaussian_kernel_mapping(self, distance: float) -> float:
        """
        高斯核概率映射

        Score = 1 - exp(-D² / (2γ²))
        将距离映射到[0, 1]区间
        """
        if self.gamma <= 0:
            return distance  # 退化情况

        # 高斯核映射
        exponent = - (distance ** 2) / (2 * self.gamma ** 2)
        score = 1.0 - np.exp(exponent)

        # 确保在[0, 1]范围内
        return np.clip(score, 0.0, 1.0)

    def _update_cluster(self, cluster_idx: int, feature: np.ndarray) -> None:
        """
        更新指定簇的中心

        使用学习率进行增量更新：
        C_new = (1 - lr) * C_old + lr * feature
        然后重新归一化
        """
        if cluster_idx >= len(self.clusters):
            return

        old_center = self.clusters[cluster_idx]

        # 增量更新
        new_center = (1 - self.cluster_lr) * old_center + self.cluster_lr * feature

        # 重新归一化
        new_center_normalized = self._l2_normalize(new_center)

        # 更新簇中心
        self.clusters[cluster_idx] = new_center_normalized
        self.cluster_weights[cluster_idx] += 1

    def _create_new_cluster(self, feature: np.ndarray) -> bool:
        """
        创建新簇

        如果当前簇数未达到上限，则创建新簇
        返回是否成功创建
        """
        if len(self.clusters) >= self.max_clusters:
            return False

        # 创建新簇中心（归一化）
        new_center = self._l2_normalize(feature.copy())

        self.clusters.append(new_center)
        self.cluster_weights.append(1)  # 初始权重为1

        print(f"[TC-OSC] 创建新簇 #{len(self.clusters)}，当前共 {len(self.clusters)} 个簇")
        return True

    def _smooth_scores(self, scores: np.ndarray, window: int = 3) -> np.ndarray:
        """
        对异常分数进行滑动平均平滑

        进一步消除毛刺，使曲线更平滑
        """
        if len(scores) < window:
            return scores

        # 使用简单移动平均
        smoothed = np.zeros_like(scores)
        for i in range(len(scores)):
            start = max(0, i - window // 2)
            end = min(len(scores), i + window // 2 + 1)
            smoothed[i] = np.mean(scores[start:end])

        return smoothed

    def fit(self, features: np.ndarray) -> 'TCOSC_Clusterer':
        """
        批量训练模式

        使用前若干帧初始化第一个簇中心
        """
        if len(features) == 0:
            return self

        # 使用前10帧的均值初始化第一个簇中心
        init_frames = min(10, len(features))
        init_features = features[:init_frames]

        # 计算均值并归一化
        init_center = np.mean(init_features, axis=0)
        init_center_normalized = self._l2_normalize(init_center)

        # 初始化簇
        self.clusters = [init_center_normalized]
        self.cluster_weights = [init_frames]

        # 初始化EMA状态
        self.prev_smoothed_feature = init_center_normalized.copy()

        self.is_initialized = True
        self.n_samples_processed = init_frames

        print(f"[TC-OSC] 使用前{init_frames}帧初始化，簇中心维度: {init_center_normalized.shape}")

        return self

    def partial_fit(self, x: np.ndarray) -> float:
        """
        在线处理单个特征向量

        完整算法流程：
        1. EMA平滑特征
        2. 计算与所有簇的余弦距离
        3. 高斯核映射得到异常分数
        4. 根据分数决定是否更新簇或创建新簇
        5. 返回当前帧的异常分数
        """
        if not self.is_initialized:
            # 如果未初始化，使用当前特征初始化
            self.clusters = [self._l2_normalize(x.copy())]
            self.cluster_weights = [1]
            self.prev_smoothed_feature = x.copy()
            self.is_initialized = True
            print(f"[TC-OSC] 使用第一帧初始化，维度: {x.shape}")
            return 0.0  # 第一帧视为正常

        # 1. EMA平滑特征
        smoothed_feature = self._smooth_feature_ema(x)

        # 2. 计算与所有簇的余弦距离
        min_distance = float('inf')
        best_cluster_idx = -1

        for i, cluster_center in enumerate(self.clusters):
            distance = self._cosine_distance(smoothed_feature, cluster_center)
            if distance < min_distance:
                min_distance = distance
                best_cluster_idx = i

        # 3. 高斯核映射得到异常分数
        anomaly_score = self._gaussian_kernel_mapping(min_distance)

        # 4. 根据分数决定簇操作
        if anomaly_score < 0.3:
            # 分数低，属于现有正常模式，更新对应簇
            if best_cluster_idx >= 0:
                self._update_cluster(best_cluster_idx, smoothed_feature)
            self.novel_buffer = 0  # 重置新模式计数器
        elif anomaly_score > self.novel_threshold:
            # 分数高，可能是新模式
            self.novel_buffer += 1

            if self.novel_buffer >= self.confirm_window:
                # 连续多帧高分数，确认为新模式，创建新簇
                if self._create_new_cluster(smoothed_feature):
                    # 新簇创建后，当前帧应视为正常
                    anomaly_score = 0.1  # 设置为较低分数
                    self.novel_buffer = 0  # 重置计数器
        else:
            # 中等分数，可能是噪声，不创建新簇但更新最近簇
            if best_cluster_idx >= 0:
                self._update_cluster(best_cluster_idx, smoothed_feature)
            self.novel_buffer = max(0, self.novel_buffer - 1)  # 缓慢减少计数器

        # 5. 更新统计信息
        self.n_samples_processed += 1
        self.anomaly_scores_history.append(anomaly_score)

        return anomaly_score

    def predict(self, features: np.ndarray) -> np.ndarray:
        """
        预测聚类标签

        对于批量数据，为每个样本分配最近的簇标签
        """
        if not self.clusters:
            return np.zeros(len(features), dtype=int)

        labels = np.zeros(len(features), dtype=int)

        for i, feature in enumerate(features):
            min_distance = float('inf')
            best_label = 0

            for j, cluster_center in enumerate(self.clusters):
                distance = self._cosine_distance(feature, cluster_center)
                if distance < min_distance:
                    min_distance = distance
                    best_label = j

            labels[i] = best_label

        return labels

    def compute_anomaly_scores(self, features: np.ndarray) -> np.ndarray:
        """
        批量计算异常分数

        对于批量数据，计算每个样本的异常分数
        """
        if not self.clusters:
            return np.zeros(len(features))

        scores = np.zeros(len(features))

        for i, feature in enumerate(features):
            # 1. 计算与所有簇的最小距离
            min_distance = float('inf')
            for cluster_center in self.clusters:
                distance = self._cosine_distance(feature, cluster_center)
                if distance < min_distance:
                    min_distance = distance

            # 2. 高斯核映射
            scores[i] = self._gaussian_kernel_mapping(min_distance)

        # 3. 可选：对分数进行平滑
        if len(scores) > 3:
            scores = self._smooth_scores(scores, window=3)

        return scores

    def get_cluster_centers(self) -> np.ndarray:
        """获取聚类中心"""
        if self.clusters:
            return np.array(self.clusters)
        return None

    def get_cluster_info(self) -> Dict[str, Any]:
        """获取聚类器状态信息"""
        return {
            'n_clusters': len(self.clusters),
            'cluster_weights': self.cluster_weights.copy(),
            'n_samples_processed': self.n_samples_processed,
            'novel_buffer': self.novel_buffer,
            'is_initialized': self.is_initialized
        }


class TCOSC_ClustererWrapper:
    """
    TC-OSC聚类器的包装类，使其兼容BaseClusterer接口
    """

    def __init__(
        self,
        alpha: float = 0.2,
        gamma: float = 0.15,
        cluster_lr: float = 0.05,
        novel_threshold: float = 0.8,
        confirm_window: int = 5,
        max_clusters: int = 10,
        **kwargs  # 兼容其他参数
    ):
        # 创建TC-OSC模型实例
        self.model = TCOSC_Clusterer(
            alpha=alpha,
            gamma=gamma,
            cluster_lr=cluster_lr,
            novel_threshold=novel_threshold,
            confirm_window=confirm_window,
            max_clusters=max_clusters
        )

        # 兼容BaseClusterer接口的属性
        self.labels_ = None
        self.is_fitted = False

    def fit(self, features: np.ndarray) -> 'TCOSC_ClustererWrapper':
        """批量训练模式"""
        self.model.fit(features)
        self.is_fitted = True

        # 训练后立即预测标签
        self.labels_ = self.model.predict(features)

        return self

    def partial_fit(self, x: np.ndarray) -> float:
        """在线处理单个特征向量，返回异常分数"""
        return self.model.partial_fit(x)

    def predict(self, features: np.ndarray) -> np.ndarray:
        """预测聚类标签"""
        if not self.is_fitted:
            # 如果未训练，先训练
            self.fit(features)
        return self.model.predict(features)

    def compute_anomaly_scores(self, features: np.ndarray) -> np.ndarray:
        """计算异常分数"""
        if not self.is_fitted:
            # 如果未训练，先训练
            self.fit(features)
        return self.model.compute_anomaly_scores(features)

    def fit_predict(self, features: np.ndarray) -> np.ndarray:
        """训练并预测标签"""
        self.fit(features)
        return self.labels_

    def get_cluster_centers(self) -> np.ndarray:
        """获取聚类中心"""
        return self.model.get_cluster_centers()