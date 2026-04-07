#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
t-SNE可视化模块
用于可视化聚类结果和特征分布
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA


def compute_tsne_with_pca(features: np.ndarray, random_state: int = 42) -> np.ndarray:
    """
    执行PCA预处理 + t-SNE降维

    与TSNEVisualizer.fit_transform内部逻辑一致，确保共享相同的坐标计算

    Args:
        features: 原始特征矩阵 [N, D]
        random_state: 随机种子

    Returns:
        t-SNE 2D坐标 [N, 2]
    """
    n = len(features)
    original_features = features

    # PCA预处理（与TSNEVisualizer.fit_transform一致：固定50维）
    if features.shape[1] > 50:
        pca = PCA(n_components=50, random_state=random_state)
        features = pca.fit_transform(features)
        print(f"[t-SNE] PCA降维: {original_features.shape} -> {features.shape}")

    # t-SNE降维
    perplexity = min(30, n - 1)
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        max_iter=1000,
        random_state=random_state,
        n_jobs=-1
    )
    return tsne.fit_transform(features)


class TSNEVisualizer:
    """t-SNE可视化器"""

    def __init__(self, perplexity=30, n_iter=1000, random_state=42):
        """
        初始化t-SNE可视化器

        Args:
            perplexity: t-SNE的perplexity参数
            n_iter: 迭代次数
            random_state: 随机种子
        """
        self.perplexity = perplexity
        self.n_iter = n_iter
        self.random_state = random_state
        # 尝试不同的参数名，兼容不同版本的scikit-learn
        try:
            self.tsne = TSNE(
                n_components=2,
                perplexity=perplexity,
                max_iter=n_iter,  # 新版本使用max_iter
                random_state=random_state,
                n_jobs=-1  # 使用所有可用的CPU核心
            )
        except TypeError:
            # 如果max_iter失败，尝试n_iter（旧版本）
            self.tsne = TSNE(
                n_components=2,
                perplexity=perplexity,
                n_iter=n_iter,  # 旧版本使用n_iter
                random_state=random_state,
                n_jobs=-1  # 使用所有可用的CPU核心
            )

    def fit_transform(self, features):
        """
        执行t-SNE降维

        Args:
            features: 特征矩阵 [N, D]

        Returns:
            降维后的特征 [N, 2]
        """
        # 如果特征维度过高，先使用PCA降维
        if features.shape[1] > 50:
            print(f"Features dimension {features.shape[1]} > 50, applying PCA first...")
            pca = PCA(n_components=50, random_state=self.random_state)
            features = pca.fit_transform(features)
            print(f"PCA explained variance ratio: {pca.explained_variance_ratio_.sum():.4f}")

        print(f"Running t-SNE with perplexity={self.perplexity}, n_iter={self.n_iter}...")
        return self.tsne.fit_transform(features)

    def visualize_clusters(self, features, labels, cluster_centers=None,
                          title="t-SNE Visualization of Clusters",
                          save_path=None, anomaly_scores=None,
                          show_plot=False):
        """
        可视化聚类结果

        Args:
            features: t-SNE降维后的特征 [N, 2]
            labels: 聚类标签 [N]
            cluster_centers: 聚类中心（如果适用）
            title: 图表标题
            save_path: 保存路径
            anomaly_scores: 异常分数（用于颜色映射）
            show_plot: 是否显示图表

        Returns:
            matplotlib Figure对象
        """
        plt.figure(figsize=(12, 10))

        # 如果有异常分数，使用颜色映射
        if anomaly_scores is not None:
            scatter = plt.scatter(features[:, 0], features[:, 1],
                                 c=anomaly_scores, cmap='RdYlBu_r',
                                 alpha=0.6, s=50)
            plt.colorbar(scatter, label='Anomaly Score')
        else:
            # 使用聚类标签着色
            n_clusters = len(np.unique(labels))
            palette = sns.color_palette("husl", n_clusters)

            for i, label in enumerate(np.unique(labels)):
                mask = labels == label
                plt.scatter(features[mask, 0], features[mask, 1],
                          c=[palette[i]], label=f'Cluster {label}',
                          alpha=0.6, s=50)
            plt.legend()

        # 绘制聚类中心
        if cluster_centers is not None:
            plt.scatter(cluster_centers[:, 0], cluster_centers[:, 1],
                      c='black', marker='x', s=200, linewidths=3,
                      label='Centers')

        plt.title(title, fontsize=16, fontweight='bold')
        plt.xlabel('t-SNE Dimension 1', fontsize=12)
        plt.ylabel('t-SNE Dimension 2', fontsize=12)
        plt.grid(True, alpha=0.3)

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved visualization to {save_path}")

        if show_plot:
            plt.show()

        return plt.gcf()

    def visualize_video_trajectory(self, video_features, video_labels=None,
                                     video_name="Video", save_path=None,
                                     show_plot=False):
        """
        可视化单个视频的特征轨迹

        Args:
            video_features: 视频特征序列 [T, feature_dim]
            video_labels: 视频的聚类标签序列 [T]（可选）
            video_name: 视频名称
            save_path: 保存路径
            show_plot: 是否显示图表

        Returns:
            matplotlib Figure对象
        """
        # 降维到2D
        features_2d = self.fit_transform(video_features)

        plt.figure(figsize=(14, 10))

        # 绘制轨迹
        n_points = len(features_2d)

        # 使用颜色映射表示时间进展
        colors = plt.cm.viridis(np.linspace(0, 1, n_points))

        for i in range(n_points - 1):
            plt.plot(features_2d[i:i+2, 0], features_2d[i:i+2, 1],
                    color=colors[i], linewidth=2.5, alpha=0.7)
            plt.scatter(features_2d[i, 0], features_2d[i, 1],
                      color=colors[i], s=60, alpha=0.8, edgecolors='white', linewidth=1)

        # 标记起点和终点
        plt.scatter(features_2d[0, 0], features_2d[0, 1],
                  color='green', s=300, marker='o', label='Start', zorder=5,
                  edgecolors='black', linewidth=2)
        plt.scatter(features_2d[-1, 0], features_2d[-1, 1],
                  color='red', s=300, marker='s', label='End', zorder=5,
                  edgecolors='black', linewidth=2)

        # 如果有标签，添加图例
        if video_labels is not None:
            unique_labels = np.unique(video_labels)
            for label in unique_labels:
                label_mask = video_labels == label
                if np.any(label_mask):
                    plt.scatter([], [], label=f'Cluster {label}')

        plt.title(f't-SNE Trajectory for {video_name}', fontsize=16, fontweight='bold')
        plt.xlabel('t-SNE Dimension 1', fontsize=12)
        plt.ylabel('t-SNE Dimension 2', fontsize=12)
        plt.legend(loc='best', fontsize=10)
        plt.grid(True, alpha=0.3)

        # 添加颜色条表示时间
        sm = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(vmin=0, vmax=n_points-1))
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=plt.gca(), pad=0.02)
        cbar.set_label('Time Step', rotation=270, labelpad=20, fontsize=12)

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved trajectory to {save_path}")

        if show_plot:
            plt.show()

        return plt.gcf()

    def visualize_comparison(self, features_list, labels_list, titles,
                            save_path=None, show_plot=False):
        """
        对比可视化多个聚类结果

        Args:
            features_list: 多个特征矩阵列表
            labels_list: 多个标签列表
            titles: 每个子图的标题
            save_path: 保存路径
            show_plot: 是否显示图表

        Returns:
            matplotlib Figure对象
        """
        n_plots = len(features_list)
        n_cols = min(3, n_plots)
        n_rows = (n_plots + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 5*n_rows))

        if n_plots == 1:
            axes = [axes]
        elif n_rows == 1:
            axes = [axes]
        else:
            axes = axes.flatten()

        for idx, (features, labels, title) in enumerate(zip(features_list, labels_list, titles)):
            ax = axes[idx]

            n_clusters = len(np.unique(labels))
            palette = sns.color_palette("husl", n_clusters)

            for i, label in enumerate(np.unique(labels)):
                mask = labels == label
                ax.scatter(features[mask, 0], features[mask, 1],
                          c=[palette[i]], label=f'Cluster {label}',
                          alpha=0.6, s=30)

            ax.set_title(title, fontsize=12, fontweight='bold')
            ax.set_xlabel('t-SNE Dimension 1', fontsize=10)
            ax.set_ylabel('t-SNE Dimension 2', fontsize=10)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8, loc='best')

        # 隐藏多余的子图
        for idx in range(n_plots, len(axes)):
            axes[idx].axis('off')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved comparison to {save_path}")

        if show_plot:
            plt.show()

        return fig
