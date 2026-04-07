#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
增量可视化模块
在在线聚类算法处理每个点后自动生成可视化，保存为图片，最后合成视频
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 非交互式后端
import matplotlib.pyplot as plt
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import cv2
from pathlib import Path


@dataclass
class VisualizationConfig:
    """可视化配置"""
    enabled: bool = True              # 是否启用增量可视化
    output_dir: str = "incremental_viz"  # 输出目录
    save_interval: int = 1            # 每隔多少帧保存一次可视化
    include_score_curve: bool = True  # 是否包含异常分数曲线
    include_tsne: bool = True         # 是否包含t-SNE图
    tsne_update_interval: int = 1     # t-SNE更新间隔（每帧更新）
    tsne_stable_mode: bool = True     # 稳定模式：最后统一计算t-SNE
    dpi: int = 100                    # 图片分辨率
    video_fps: int = 10               # 生成视频的帧率
    video_format: str = "mp4"         # 视频格式


# 模块级常量（避免魔法数字）
_DEFAULT_CLIP_FPS = 16
_DEFAULT_VIDEO_FPS = 30
_ANOMALY_THRESHOLD = 0.5
_TSNE_PERPLEXITY_MAX = 30


class IncrementalVisualizationCallback:
    """
    增量可视化回调器

    用途：包装聚类算法，在每个点处理完成后触发可视化
    解耦：通过回调机制实现，不修改聚类算法本身
    """

    def __init__(
        self,
        config: Optional[VisualizationConfig] = None,
        clusterer=None,
        video_name: str = "video",
        method_name: str = "tc_osc",
        annotations: Optional[List] = None
    ):
        self.config = config or VisualizationConfig()
        self.clusterer = clusterer
        self.video_name = video_name
        self.method_name = method_name
        self.annotations = annotations

        # 状态跟踪
        self._features_history: List[np.ndarray] = []
        self._scores_history: List[float] = []
        self._labels_history: List[int] = []
        self._frame_count = 0

        # 预计算常量（避免热路径中重复计算）
        self._clip_fps = _DEFAULT_CLIP_FPS
        self._video_fps = self.config.video_fps

        # t-SNE缓存
        self._tsne_cache: Optional[np.ndarray] = None
        self._tsne_features_count = 0

        # 输出目录
        self._setup_output_dir()

    def _setup_output_dir(self):
        """创建输出目录结构"""
        from datetime import datetime
        # 获取当前日期时间，格式：YYYY-MM-DD_HH-MM（精确到分钟）
        datetime_str = datetime.now().strftime("%Y-%m-%d_%H-%M")
        # 为每个方法和视频创建独立子目录，文件名包含日期时间
        self.output_dir = Path(self.config.output_dir) / f"{self.video_name}_{self.method_name}_{datetime_str}"
        self.frames_dir = self.output_dir / "frames"
        self.video_dir = self.output_dir / "videos"

        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.video_dir.mkdir(parents=True, exist_ok=True)

    def on_single_point_processed(
        self,
        feature: np.ndarray,
        score: float,
        label: Optional[int] = None
    ):
        """
        单点处理完成的回调函数
        """
        if not self.config.enabled:
            return

        # 更新历史数据
        self._features_history.append(feature.copy())
        self._scores_history.append(score)
        if label is not None:
            self._labels_history.append(label)

        self._frame_count += 1

        # 根据保存间隔决定是否生成可视化
        if self._frame_count % self.config.save_interval != 0:
            return

        self._generate_visualization()

    def _generate_visualization(self):
        """生成当前帧的可视化图片"""
        frame_idx = len(self._scores_history) - 1
        save_path = self.frames_dir / f"frame_{frame_idx:05d}.png"

        # 两个子图：异常分数曲线 + t-SNE
        fig = plt.figure(figsize=(14, 5))

        # 1. 异常分数曲线
        ax1 = plt.subplot(1, 2, 1)
        self._plot_score_curve(ax1)

        # 2. t-SNE散点图
        ax2 = plt.subplot(1, 2, 2)
        self._plot_tsne(ax2, frame_idx)

        plt.tight_layout()
        plt.savefig(save_path, dpi=self.config.dpi, bbox_inches='tight')
        plt.close(fig)

        if frame_idx % 50 == 0:
            print(f"[增量可视化] 已保存帧 {frame_idx}: {save_path}")

    def _plot_score_curve(self, ax):
        """绘制异常分数曲线（仅保留曲线和真实标注背景）"""
        scores = np.array(self._scores_history)
        n_samples = len(scores)

        total_time = n_samples * self._clip_fps / 30
        time_axis = np.arange(n_samples) * (total_time / n_samples)

        # 绘制异常分数曲线
        ax.plot(time_axis, scores, 'b-', linewidth=1.5)

        # 标注真实异常区间（红色背景）
        if self.annotations:
            for start, end, label in self.annotations:
                start_time = start / 30
                end_time = end / 30
                ax.axvspan(start_time, end_time, alpha=0.3, color='red')

        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Anomaly Score')
        ax.set_xlim([0, max(10, total_time)])
        ax.set_ylim([0, 1.1])
        ax.grid(True, alpha=0.3)

    def _plot_tsne(self, ax, current_frame_idx: int):
        """绘制t-SNE散点图（使用预计算的稳定坐标）"""
        if len(self._features_history) < 5:
            ax.text(0.5, 0.5, 'Not enough points for t-SNE',
                   ha='center', va='center', transform=ax.transAxes)
            return

        n_features = len(self._features_history)
        n_tsne = len(self._tsne_cache) if self._tsne_cache is not None else 0

        # 稳定模式：只在最后统一计算一次t-SNE
        if self.config.tsne_stable_mode:
            if self._tsne_cache is None:
                # 需要达到最小点数才计算
                if n_features >= 50:
                    self._compute_final_tsne()

        if self._tsne_cache is None:
            ax.text(0.5, 0.5, f'Computing t-SNE... ({n_features} frames)',
                   ha='center', va='center', transform=ax.transAxes)
            return

        # 只绘制到当前帧为止的点（保持顺序信息）
        # t-SNE缓存是完整的（对所有数据计算一次），取前n_features个点
        tsne_points = self._tsne_cache[:n_features]
        # scores需要和tsne_points数量匹配
        scores = np.array(self._scores_history[:len(tsne_points)])

        scatter = ax.scatter(
            tsne_points[:, 0],
            tsne_points[:, 1],
            c=scores,
            cmap='RdYlBu_r',
            alpha=0.6,
            s=30
        )

        # 标记当前点
        ax.scatter(
            tsne_points[-1, 0],
            tsne_points[-1, 1],
            c='red',
            s=150,
            marker='*',
            edgecolors='black',
            linewidths=2,
            zorder=5,
            label='Current Point'
        )

        # 绘制从起点到当前点的轨迹
        if n_features > 1:
            ax.plot(tsne_points[:, 0], tsne_points[:, 1],
                   'g-', alpha=0.3, linewidth=0.5)

        plt.colorbar(scatter, ax=ax, label='Anomaly Score')
        ax.set_xlabel('t-SNE Dim 1')
        ax.set_ylabel('t-SNE Dim 2')
        ax.set_title(f't-SNE (Frame {current_frame_idx})')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)

    def _compute_final_tsne(self):
        """对所有数据统一计算一次t-SNE（稳定模式）"""
        n_features = len(self._features_history)

        if n_features < 50:
            print(f"[t-SNE] 数据点不足（{n_features} < 50），跳过")
            return

        print(f"[t-SNE] 统一计算降维 (frames: {n_features})...")

        try:
            from sklearn.manifold import TSNE
            from sklearn.decomposition import PCA

            features_for_tsne = np.array(self._features_history)

            # PCA预处理
            max_pca_components = min(n_features - 1, features_for_tsne.shape[1] - 1)
            if max_pca_components > 0 and features_for_tsne.shape[1] > max_pca_components:
                pca = PCA(n_components=max_pca_components, random_state=42)
                features_pca = pca.fit_transform(features_for_tsne)
            else:
                features_pca = features_for_tsne

            # t-SNE降维（只用一次优化，结果稳定）
            perplexity = min(_TSNE_PERPLEXITY_MAX, n_features - 1)
            tsne = TSNE(
                n_components=2,
                perplexity=perplexity,
                max_iter=1000,  # 更多的迭代确保收敛
                random_state=42,
                n_jobs=-1
            )
            self._tsne_cache = tsne.fit_transform(features_pca)
            self._tsne_features_count = n_features
            print(f"[t-SNE] 计算完成")

        except Exception as e:
            print(f"[t-SNE] 降维失败: {e}")
            self._tsne_cache = None

    def regenerate_all_visualizations(self):
        """用稳定t-SNE重新生成所有帧（用于稳定模式）"""
        if not self.config.tsne_stable_mode:
            return

        n_total = len(self._features_history)
        print(f"[重生成] 开始使用稳定t-SNE重新生成所有 {n_total} 帧...")

        # 先计算最终t-SNE
        self._compute_final_tsne()

        if self._tsne_cache is None:
            print("[重生成] t-SNE计算失败，跳过")
            return

        # 删除旧的帧文件
        old_frames = sorted(self.frames_dir.glob("frame_*.png"))
        for f in old_frames:
            f.unlink()
        print(f"[重生成] 已删除 {len(old_frames)} 个旧帧")

        # 重新生成每一帧
        for i in range(n_total):
            # 临时截断历史数据到当前帧
            temp_features = self._features_history[:i+1]
            temp_scores = self._scores_history[:i+1]
            temp_labels = self._labels_history[:i+1] if self._labels_history else []

            # 临时替换（使用try/finally确保异常时也能恢复状态）
            saved_features = self._features_history
            saved_scores = self._scores_history
            saved_labels = self._labels_history

            try:
                self._features_history = temp_features
                self._scores_history = temp_scores
                self._labels_history = temp_labels
                self._frame_count = i + 1

                # 生成这一帧
                self._generate_visualization()
            finally:
                # 恢复原始状态
                self._features_history = saved_features
                self._scores_history = saved_scores
                self._labels_history = saved_labels

            if (i + 1) % 50 == 0:
                print(f"[重生成] 已处理 {i+1}/{n_total} 帧")

        print(f"[重生成] 完成！")

    def generate_video(
        self,
        output_name: Optional[str] = None,
        delete_frames: bool = False
    ) -> str:
        """将所有帧图片合成为视频"""
        if output_name is None:
            output_name = f"{self.video_name}_{self.method_name}"

        output_path = self.video_dir / f"{output_name}.{self.config.video_format}"

        # 获取所有帧图片
        frame_files = sorted(
            self.frames_dir.glob("frame_*.png"),
            key=lambda x: int(x.stem.split('_')[1])
        )

        if not frame_files:
            print("[警告] 没有找到帧图片，无法生成视频")
            return ""

        print(f"[视频生成] 找到 {len(frame_files)} 个帧图片")

        # 读取第一帧确定基准尺寸
        first_frame = cv2.imread(str(frame_files[0]))
        target_height, target_width = first_frame.shape[:2]

        # 创建视频写入器
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(
            str(output_path), fourcc,
            self.config.video_fps, (target_width, target_height)
        )

        for frame_path in frame_files:
            frame = cv2.imread(str(frame_path))
            # 统一调整尺寸（处理可能的尺寸不一致问题）
            if frame.shape[:2] != (target_height, target_width):
                frame = cv2.resize(frame, (target_width, target_height))
            video_writer.write(frame)

        video_writer.release()

        print(f"[视频生成] 已生成视频: {output_path}")

        # 可选：删除帧图片
        if delete_frames:
            for frame_path in frame_files:
                frame_path.unlink()
            print(f"[清理] 已删除 {len(frame_files)} 个帧图片")

        return str(output_path)

    # 公共访问器（保持向后兼容）
    @property
    def features_history(self) -> List[np.ndarray]:
        return self._features_history

    @property
    def scores_history(self) -> List[float]:
        return self._scores_history

    @property
    def labels_history(self) -> List[int]:
        return self._labels_history

    @property
    def frame_count(self) -> int:
        return self._frame_count

    def get_statistics(self) -> Dict[str, Any]:
        """获取可视化统计信息"""
        frames_saved = len(list(self.frames_dir.glob("*.png")))

        video_path = self.video_dir / f"{self.video_name}_{self.method_name}.{self.config.video_format}"

        return {
            'total_frames': self._frame_count,
            'frames_saved': frames_saved,
            'video_path': str(video_path) if video_path.exists() else None,
            'output_dir': str(self.output_dir)
        }

    def replay_from_data(self, collected_data, generate_video: bool = True,
                        use_precomputed_tsne: bool = True) -> str:
        """
        从收集的数据回放可视化（阶段2）

        1. 加载数据到历史记录
        2. 优先使用预计算的t-SNE坐标，否则重新计算
        3. 按顺序生成所有帧图片
        4. 可选：合成视频

        Args:
            collected_data: CollectedData 对象
            generate_video: 是否生成视频
            use_precomputed_tsne: 是否使用预计算的t-SNE坐标（默认True）

        Returns:
            视频文件路径（如果生成了视频）
        """
        print(f"[回放] 开始从数据回放可视化...")

        # 1. 加载数据到历史记录
        self._features_history = collected_data.features.copy()
        self._scores_history = collected_data.anomaly_scores.copy()
        self._frame_count = collected_data.total_frames

        n_total = collected_data.total_frames
        print(f"[回放] 已加载 {n_total} 帧数据")

        if n_total == 0:
            print("[错误] 没有数据可回放")
            return ""

        # 2. 优先使用预计算的t-SNE坐标
        if use_precomputed_tsne and collected_data.tsne_coords is not None:
            print(f"[回放] 使用预计算t-SNE坐标: {collected_data.tsne_coords.shape}")
            self._tsne_cache = collected_data.tsne_coords.copy()
            self._tsne_features_count = n_total
        else:
            if collected_data.tsne_coords is None and use_precomputed_tsne:
                print("[回放] 未找到预计算t-SNE坐标，将重新计算...")
            # 重新计算t-SNE
            print("[回放] 计算全量 t-SNE 降维...")
            self._compute_final_tsne()

            if self._tsne_cache is None:
                print("[错误] t-SNE 计算失败")
                return ""

        print(f"[回放] t-SNE 坐标就绪，形状: {self._tsne_cache.shape}")

        # 3. 删除旧帧文件
        old_frames = sorted(self.frames_dir.glob("frame_*.png"))
        if old_frames:
            for f in old_frames:
                f.unlink()
            print(f"[回放] 已删除 {len(old_frames)} 个旧帧")

        # 4. 按顺序生成所有帧图片
        print(f"[回放] 开始生成 {n_total} 帧图片...")

        for i in range(n_total):
            # 临时截断历史数据到当前帧
            temp_features = self._features_history[:i+1]
            temp_scores = self._scores_history[:i+1]

            # 临时替换
            saved_features = self._features_history
            saved_scores = self._scores_history

            try:
                self._features_history = temp_features
                self._scores_history = temp_scores
                self._frame_count = i + 1

                # 生成这一帧
                self._generate_visualization()
            finally:
                # 恢复原始状态
                self._features_history = saved_features
                self._scores_history = saved_scores

            if (i + 1) % 50 == 0:
                print(f"[回放] 已生成 {i+1}/{n_total} 帧")

        print(f"[回放] 所有 {n_total} 帧图片生成完成！")

        # 5. 可选：合成视频
        video_path = ""
        if generate_video:
            print("[回放] 开始合成视频...")
            video_path = self.generate_video(
                output_name=f"{self.video_name}_{self.method_name}_replay",
                delete_frames=False
            )

        return video_path


class ClustererWrapperWithCallback:
    """带回调的聚类器包装类"""

    def __init__(self, clusterer, callback: IncrementalVisualizationCallback):
        self._clusterer = clusterer
        self._callback = callback

        # 复制原始聚类器的属性
        self.labels_ = clusterer.labels_ if hasattr(clusterer, 'labels_') else None
        self.is_fitted = clusterer.is_fitted if hasattr(clusterer, 'is_fitted') else False

    def _extract_label(self) -> Optional[int]:
        """提取聚类标签"""
        if hasattr(self._clusterer, 'model') and hasattr(self._clusterer.model, 'clusters'):
            return len(self._clusterer.model.clusters) - 1
        if hasattr(self._clusterer, 'dd_osc'):
            if hasattr(self._clusterer.dd_osc, 'cluster_labels') and self._clusterer.dd_osc.cluster_labels:
                return self._clusterer.dd_osc.cluster_labels[-1]
        return None

    def partial_fit(self, x: np.ndarray) -> float:
        """在线处理单个特征向量，并触发可视化回调"""
        score = self._clusterer.partial_fit(x)
        self._callback.on_single_point_processed(x, score, self._extract_label())
        return score

    def process_frame(self, x: np.ndarray) -> float:
        """DD-OSC的处理接口"""
        score = self._clusterer.process_frame(x)
        self._callback.on_single_point_processed(x, score, self._extract_label())
        return score

    def fit(self, features: np.ndarray):
        """批量训练"""
        return self._clusterer.fit(features)

    def predict(self, features: np.ndarray) -> np.ndarray:
        """预测"""
        return self._clusterer.predict(features)

    def compute_anomaly_scores(self, features: np.ndarray) -> np.ndarray:
        """计算异常分数"""
        return self._clusterer.compute_anomaly_scores(features)

    def get_cluster_centers(self) -> np.ndarray:
        """获取聚类中心"""
        return self._clusterer.get_cluster_centers()

    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        if hasattr(self._clusterer, 'get_statistics'):
            return self._clusterer.get_statistics()
        return {}


def wrap_clusterer_with_callback(
    clusterer,
    config: Optional[VisualizationConfig] = None,
    video_name: str = "video",
    method_name: str = "tc_osc",
    annotations: Optional[List] = None
) -> tuple:
    """包装聚类器以添加增量可视化回调"""
    callback = IncrementalVisualizationCallback(
        config=config,
        clusterer=clusterer,
        video_name=video_name,
        method_name=method_name,
        annotations=annotations
    )

    wrapped = ClustererWrapperWithCallback(clusterer, callback)

    return wrapped, callback