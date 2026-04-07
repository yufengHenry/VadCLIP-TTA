#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
数据收集模块
两阶段可视化方案的第一阶段：收集聚类处理过程中的数据
"""

import os
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Dict, Any

import numpy as np


@dataclass
class CollectedData:
    """收集到的数据容器"""
    frame_indices: List[int] = field(default_factory=list)
    anomaly_scores: List[float] = field(default_factory=list)
    features: List[np.ndarray] = field(default_factory=list)
    method: str = ""
    video_name: str = ""
    tsne_coords: Optional[np.ndarray] = None  # 预计算的t-SNE 2D坐标 [N, 2]

    def add(self, frame_idx: int, feature: np.ndarray, score: float):
        """添加单帧数据"""
        self.frame_indices.append(frame_idx)
        self.features.append(feature.copy())
        self.anomaly_scores.append(score)

    def set_tsne_coords(self, coords: np.ndarray):
        """设置预计算的t-SNE坐标"""
        self.tsne_coords = coords

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            'frame_indices': self.frame_indices,
            'anomaly_scores': self.anomaly_scores,
            'features': self.features,
            'method': self.method,
            'video_name': self.video_name,
            'tsne_coords': self.tsne_coords
        }

    @staticmethod
    def from_dict(data_dict: Dict[str, Any]) -> 'CollectedData':
        """从字典重建（兼容旧格式，缺失tsne_coords时返回None）"""
        return CollectedData(
            frame_indices=data_dict.get('frame_indices', []),
            anomaly_scores=data_dict.get('anomaly_scores', []),
            features=data_dict.get('features', []),
            method=data_dict.get('method', ''),
            video_name=data_dict.get('video_name', ''),
            tsne_coords=data_dict.get('tsne_coords', None)
        )

    @property
    def total_frames(self) -> int:
        """总帧数"""
        return len(self.frame_indices)


class DataCollector:
    """
    数据收集器

    用途：在聚类算法处理数据时，仅收集必要的数据而不进行可视化
    数据保存到 pickle 文件，供阶段2回放使用
    """

    def __init__(
        self,
        output_dir: str = "collected_data",
        method: str = "tc_osc",
        video_name: str = "video"
    ):
        self.output_dir = Path(output_dir)
        self.method = method
        self.video_name = video_name

        self.data = CollectedData(method=method, video_name=video_name)

        # 创建输出目录
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def on_single_point_processed(
        self,
        frame_idx: int,
        feature: np.ndarray,
        score: float
    ):
        """
        单点处理完成的回调 - 仅记录数据，不做可视化
        """
        self.data.add(frame_idx, feature, score)

    def get_data_path(self) -> Path:
        """获取数据文件路径"""
        filename = f"{self.video_name}_{self.method}.pkl"
        return self.output_dir / filename

    def save(self) -> str:
        """
        保存收集的数据到 pickle 文件

        Returns:
            保存的文件路径
        """
        data_path = self.get_data_path()

        with open(data_path, 'wb') as f:
            pickle.dump(self.data.to_dict(), f)

        print(f"[数据收集] 已保存 {self.data.total_frames} 帧数据到: {data_path}")
        return str(data_path)

    @staticmethod
    def load(data_path: str) -> CollectedData:
        """
        从 pickle 文件加载数据

        Args:
            data_path: pickle 文件路径

        Returns:
            Loaded CollectedData object
        """
        with open(data_path, 'rb') as f:
            data_dict = pickle.load(f)

        # 使用 from_dict 重建（兼容旧格式）
        data = CollectedData.from_dict(data_dict)

        tsne_info = ""
        if data.tsne_coords is not None:
            tsne_info = f", t-SNE坐标: {data.tsne_coords.shape}"
        print(f"[数据加载] 已加载 {data.total_frames} 帧数据{tsne_info}")
        return data

    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            'total_frames': self.data.total_frames,
            'method': self.method,
            'video_name': self.video_name,
            'output_path': str(self.get_data_path())
        }


def save_collected_data(
    data: CollectedData,
    output_path: str
) -> str:
    """
    保存 CollectedData 到文件

    Args:
        data: CollectedData 对象
        output_path: 输出文件路径

    Returns:
        保存的文件路径
    """
    with open(output_path, 'wb') as f:
        pickle.dump(data.to_dict(), f)
    return output_path


def load_collected_data(data_path: str) -> CollectedData:
    """
    从文件加载 CollectedData

    Args:
        data_path: pickle 文件路径

    Returns:
        CollectedData 对象
    """
    return DataCollector.load(data_path)
