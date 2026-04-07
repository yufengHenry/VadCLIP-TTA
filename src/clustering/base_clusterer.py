#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
聚类器基类接口
定义所有聚类算法的统一接口
"""

from abc import ABC, abstractmethod
import numpy as np


class BaseClusterer(ABC):
    """聚类器基类"""

    def __init__(self):
        self.model = None
        self.is_fitted = False

    @abstractmethod
    def fit(self, features: np.ndarray) -> 'BaseClusterer':
        """
        训练聚类模型

        Args:
            features: 特征矩阵 [N, D]

        Returns:
            self
        """
        pass

    @abstractmethod
    def predict(self, features: np.ndarray) -> np.ndarray:
        """
        预测聚类标签

        Args:
            features: 特征矩阵 [N, D]

        Returns:
            聚类标签 [N]
        """
        pass

    @abstractmethod
    def compute_anomaly_scores(self, features: np.ndarray) -> np.ndarray:
        """
        计算异常分数

        基于到类中心的距离或其他度量计算异常分数
        分数越高表示越异常

        Args:
            features: 特征矩阵 [N, D]

        Returns:
            异常分数 [N]，范围 [0, 1]
        """
        pass

    def fit_predict(self, features: np.ndarray) -> np.ndarray:
        """
        训练模型并预测标签

        Args:
            features: 特征矩阵 [N, D]

        Returns:
            聚类标签 [N]
        """
        self.fit(features)
        return self.predict(features)

    def get_cluster_centers(self) -> np.ndarray:
        """
        获取聚类中心

        Returns:
            聚类中心 [K, D]，如果算法不支持则返回None
        """
        if hasattr(self.model, 'cluster_centers_'):
            return self.model.cluster_centers_
        elif hasattr(self.model, 'components_'):
            return self.model.components_
        return None
