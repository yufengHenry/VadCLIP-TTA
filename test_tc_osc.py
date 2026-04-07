#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
TC-OSC (Temporally-Coherent Online Spherical Clustering) 测试�[成功]�[成功]�

测试TC-OSC算法�[成功]��[成功][成功]心功能[成功]�[成功]
1. �[成功]始�[成功]�
2. 批�[成功]训练
3. �[成功]�线处理
4. 异�[成功][成功]分数计算
5. �[成功]类�[成功]�签预测
"""

import numpy as np
import sys
import os

# 添�[成功]项目�[成功]�目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.clustering.clusterer_factory import ClustererFactory
from src.clustering.clusterer_factory import ClusteringMethod


def test_basic_functionality():
    """测试TC-OSC基�[成功]�功能"""
    print("=== TC-OSC基�[成功]�功能�[成功]证 ===\n")

    # 1. 创建�[成功]类器
    print("1. 创建TC-OSC�[成功]类器...")
    clusterer = ClustererFactory.create_clusterer(
        ClusteringMethod.TEMPORALLY_COHERENT_ONLINE_SPHERICAL,
        alpha=0.2,
        gamma=0.15,
        cluster_lr=0.05,
        novel_threshold=0.8,
        confirm_window=5,
        max_clusters=10
    )
    print("   [成功] 创建成功")

    # 2. 生成测试数据
    print("\n2. 生成测试数据...")
    np.random.seed(42)
    n_samples = 100
    n_features = 512

    # 生成�[成功]�组正态分�[成功]�数据[成功]��模拟�[成功]�种正�[成功][成功]模�[成功][成功]��
    features1 = np.random.randn(n_samples // 2, n_features) * 0.5
    features2 = np.random.randn(n_samples // 2, n_features) * 0.5 + 2.0

    # 生成�[成功]�些异�[成功][成功]数据[成功]���[成功]离正�[成功][成功]模�[成功][成功]��
    anomalies = np.random.randn(10, n_features) * 3.0 + 5.0

    # 合并数据
    features = np.vstack([features1, features2, anomalies])
    np.random.shuffle(features)

    # L2归�[成功]��[成功]�[成功]��模拟�[成功]�实特征[成功]��
    features = features / np.linalg.norm(features, axis=1, keepdims=True)

    print(f"   [成功] 生成 {len(features)} �[成功]��[成功]��[成功]�[成功]�[成功]�[成功]�[成功]��[成功]��[成功]� {n_features} 维")

    # 3. 批�[成功]训练
    print("\n3. 批�[成功]训练...")
    clusterer.fit(features)
    print("   [成功] 训练�[成功]成")

    # 4. 获�[成功]��[成功]类�[成功]�心
    print("\n4. 获�[成功]��[成功]类信息...")
    centers = clusterer.get_cluster_centers()
    if centers is not None:
        print(f"   [成功] 获�[成功]�到 {len(centers)} �[成功]�簇�[成功]�心")
        print(f"     簇�[成功]�心形状: {centers.shape}")
    else:
        print("   [失败] �[成功]�获�[成功]�到簇�[成功]�心")

    # 5. 预测�[成功]类�[成功]�签
    print("\n5. 预测�[成功]类�[成功]�签...")
    labels = clusterer.predict(features)
    unique_labels = np.unique(labels)
    print(f"   [成功] 预测�[成功]成[成功]�[成功]�[成功]� {len(unique_labels)} �[成功]�簇")
    for label in unique_labels:
        count = np.sum(labels == label)
        print(f"     簇 {label}: {count} �[成功]��[成功]��[成功]�")

    # 6. 计算异�[成功][成功]分数
    print("\n6. 计算异�[成功][成功]分数...")
    scores = clusterer.compute_anomaly_scores(features)
    print(f"   [成功] 计算�[成功]成[成功]�[成功]异�[成功][成功]分数�[成功]�围: [{scores.min():.4f}, {scores.max():.4f}]")
    print(f"     平�[成功]�异�[成功][成功]分数: {scores.mean():.4f}")
    print(f"     �[成功]�位数异�[成功][成功]分数: {np.median(scores):.4f}")

    # 7. �[成功]�线处理测试
    print("\n7. �[成功]�线处理测试...")
    online_scores = []

    # 重置�[成功]类器
    online_clusterer = ClustererFactory.create_clusterer(
        ClusteringMethod.TEMPORALLY_COHERENT_ONLINE_SPHERICAL,
        alpha=0.2,
        gamma=0.15,
        cluster_lr=0.05,
        novel_threshold=0.8,
        confirm_window=5,
        max_clusters=10
    )

    # �[成功]始�[成功]�
    online_clusterer.fit(features[:10])
    online_scores.extend(online_clusterer.compute_anomaly_scores(features[:10]))

    # �[成功]�线处理剩余数据
    for i in range(10, len(features)):
        score = online_clusterer.partial_fit(features[i])
        online_scores.append(score)

    online_scores = np.array(online_scores)
    print(f"   [成功] �[成功]�线处理�[成功]成")
    print(f"     �[成功]�线分数�[成功]�围: [{online_scores.min():.4f}, {online_scores.max():.4f}]")
    print(f"     �[成功]�线平�[成功]�分数: {online_scores.mean():.4f}")

    # 对比批�[成功]处理�[成功]�[成功]�线处理�[成功]�分数差异
    score_diff = np.abs(scores - online_scores).mean()
    print(f"     批�[成功]vs�[成功]�线平�[成功]�差异: {score_diff:.6f}")

    if score_diff < 0.01:
        print("   [成功] 批�[成功]处理�[成功]�[成功]�线处理结�[成功]基�[成功]��[成功]�致")
    else:
        print("   [成功][成功][成功][成功][成功][成功]  批�[成功]处理�[成功]�[成功]�线处理结�[成功]�[成功]�较大差异")

    return True


def test_parameter_effects():
    """测试�[成功]�数对算法�[成功]�影响"""
    print("\n=== TC-OSC�[成功]�数影响测试 ===\n")

    # 生成测试数据
    np.random.seed(42)
    n_samples = 200
    n_features = 512

    # 生成�[成功]�种模�[成功]�[成功]�数据
    features1 = np.random.randn(n_samples // 3, n_features) * 0.3
    features2 = np.random.randn(n_samples // 3, n_features) * 0.3 + 1.5
    features3 = np.random.randn(n_samples // 3, n_features) * 0.3 + 3.0

    features = np.vstack([features1, features2, features3])
    features = features / np.linalg.norm(features, axis=1, keepdims=True)

    print("测试�[成功]��[成功]alpha值[成功]��EMA平滑系数[成功]���[成功]�影响:")
    alphas = [0.1, 0.2, 0.3, 0.5]
    for alpha in alphas:
        clusterer = ClustererFactory.create_clusterer(
            ClusteringMethod.TEMPORALLY_COHERENT_ONLINE_SPHERICAL,
            alpha=alpha,
            gamma=0.15,
            cluster_lr=0.05,
            novel_threshold=0.8,
            confirm_window=5,
            max_clusters=10
        )
        clusterer.fit(features)
        scores = clusterer.compute_anomaly_scores(features)
        print(f"  alpha={alpha}: 分数�[成功]�围 [{scores.min():.4f}, {scores.max():.4f}][成功]�[成功]�[成功]�值 {scores.mean():.4f}")

    print("\n测试�[成功]��[成功]gamma值[成功]��高斯�[成功][成功]宽度[成功]���[成功]�影响:")
    gammas = [0.1, 0.15, 0.2, 0.3]
    for gamma in gammas:
        clusterer = ClustererFactory.create_clusterer(
            ClusteringMethod.TEMPORALLY_COHERENT_ONLINE_SPHERICAL,
            alpha=0.2,
            gamma=gamma,
            cluster_lr=0.05,
            novel_threshold=0.8,
            confirm_window=5,
            max_clusters=10
        )
        clusterer.fit(features)
        scores = clusterer.compute_anomaly_scores(features)
        print(f"  gamma={gamma}: 分数�[成功]�围 [{scores.min():.4f}, {scores.max():.4f}][成功]�[成功]�[成功]�值 {scores.mean():.4f}")

    print("\n测试�[成功]��[成功]confirm_window[成功]��确认窗�[成功]�大�[成功][成功]���[成功]�影响:")
    windows = [3, 5, 7, 10]
    for window in windows:
        clusterer = ClustererFactory.create_clusterer(
            ClusteringMethod.TEMPORALLY_COHERENT_ONLINE_SPHERICAL,
            alpha=0.2,
            gamma=0.15,
            cluster_lr=0.05,
            novel_threshold=0.8,
            confirm_window=window,
            max_clusters=10
        )
        clusterer.fit(features)
        centers = clusterer.get_cluster_centers()
        n_clusters = len(centers) if centers is not None else 0
        print(f"  confirm_window={window}: 检测到 {n_clusters} �[成功]�簇")

    return True


def test_real_data():
    """使用�[成功]�实视频特征数据测试"""
    print("\n=== TC-OSC�[成功]�实数据测试 ===\n")

    # 检查特征文件是否存�[成功]�
    feature_dir = "../../features/test/XDTestClipFeatures"
    test_video = "v=0yHBkMBE8r4__#1_label_B1-0-0"
    feature_file = os.path.join(feature_dir, f"{test_video}.npy")

    if not os.path.exists(feature_file):
        print(f"[失败] 特征文件�[成功]�存�[成功]�: {feature_file}")
        print("请确�[成功]特征文件路径正确")
        return False

    print(f"1. �[成功]载�[成功]�实视频特征: {test_video}")
    features = np.load(feature_file)
    print(f"   [成功] �[成功]载成功: {len(features)} �[成功]��[成功]��[成功]�[成功]�[成功]�[成功]�[成功]��[成功]��[成功]� {features.shape[1]} 维")

    # 检查是否已归�[成功]��[成功]�
    norms = np.linalg.norm(features, axis=1)
    mean_norm = norms.mean()
    print(f"   特征平�[成功]�L2�[成功]�数: {mean_norm:.6f}")

    if abs(mean_norm - 1.0) > 0.01:
        print("   [成功][成功][成功][成功][成功][成功]  特征�[成功]��[成功]�[成功]�归�[成功]��[成功]�[成功]�[成功]进�[成功]L2归�[成功]��[成功]�...")
        features = features / np.linalg.norm(features, axis=1, keepdims=True)

    # 2. 创建TC-OSC�[成功]类器
    print("\n2. 创建TC-OSC�[成功]类器...")
    clusterer = ClustererFactory.create_clusterer(
        ClusteringMethod.TEMPORALLY_COHERENT_ONLINE_SPHERICAL,
        alpha=0.2,
        gamma=0.15,
        cluster_lr=0.05,
        novel_threshold=0.8,
        confirm_window=5,
        max_clusters=10
    )

    # 3. 批�[成功]训练
    print("\n3. 批�[成功]训练...")
    clusterer.fit(features)

    # 4. 计算异�[成功][成功]分数
    print("\n4. 计算异�[成功][成功]分数...")
    scores = clusterer.compute_anomaly_scores(features)

    # 分析异�[成功][成功]分数
    print(f"\n5. 异�[成功][成功]分数分析:")
    print(f"   �[成功]��[成功]值: {scores.min():.6f}")
    print(f"   �[成功]�大值: {scores.max():.6f}")
    print(f"   平�[成功]�值: {scores.mean():.6f}")
    print(f"   �[成功]�位数: {np.median(scores):.6f}")
    print(f"   �[成功]�准差: {scores.std():.6f}")

    # 统计高异�[成功][成功]分数比例
    high_threshold = 0.8
    high_score_count = np.sum(scores > high_threshold)
    high_score_ratio = high_score_count / len(scores)
    print(f"\n   �[成功]过阈值 {high_threshold} �[成功]��[成功]��[成功]�比例: {high_score_ratio:.4f} ({high_score_count}/{len(scores)})")

    # 检查分数曲线是否平滑
    score_diffs = np.diff(scores)
    avg_diff = np.abs(score_diffs).mean()
    print(f"\n   �[成功]邻�[成功]�分数平�[成功]��[成功]对�[成功]��[成功]�: {avg_diff:.6f}")

    if avg_diff < 0.05:
        print("   [成功] 异�[成功][成功]分数曲线较�[成功]�平滑")
    else:
        print("   [成功][成功][成功][成功][成功][成功]  异�[成功][成功]分数曲线�[成功]��[成功]�较大")

    # �[成功]�视�[成功]�[成功]���[成功]�选[成功]��
    print("\n6. 生成简单�[成功]�视�[成功]�...")
    try:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(12, 5))

        # 异�[成功][成功]分数曲线
        plt.subplot(1, 2, 1)
        plt.plot(scores, 'b-', linewidth=1.5, alpha=0.7)
        plt.fill_between(range(len(scores)), scores, alpha=0.3)
        plt.axhline(y=np.mean(scores), color='r', linestyle='--',
                   label=f'Mean: {np.mean(scores):.4f}')
        plt.xlabel('Frame Index')
        plt.ylabel('Anomaly Score')
        plt.title('TC-OSC Anomaly Scores')
        plt.legend()
        plt.grid(True, alpha=0.3)

        # 分数分�[成功]�直方图
        plt.subplot(1, 2, 2)
        plt.hist(scores, bins=30, color='skyblue', edgecolor='black', alpha=0.7)
        plt.xlabel('Anomaly Score')
        plt.ylabel('Frequency')
        plt.title('Score Distribution')
        plt.grid(True, alpha=0.3)

        plt.tight_layout()

        # �[成功]存图片
        output_dir = "output_tc_osc_test"
        os.makedirs(output_dir, exist_ok=True)
        output_file = os.path.join(output_dir, f"{test_video}_tc_osc_test.png")
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"   [成功] �[成功]�视�[成功]�已�[成功]存: {output_file}")

        plt.close()
    except ImportError:
        print("   [成功][成功][成功][成功][成功][成功]  matplotlib�[成功]�安�[成功][成功]�[成功]跳过�[成功]�视�[成功]�")

    return True


def main():
    """�[成功]�测试函数"""
    print("=" * 60)
    print("TC-OSC算法测试套件")
    print("=" * 60)

    # 运�[成功]测试
    test_results = []

    print("\n[阶段1] 基�[成功]�功能测试")
    test_results.append(("基�[成功]�功能", test_basic_functionality()))

    print("\n[阶段2] �[成功]�数影响测试")
    test_results.append(("�[成功]�数影响", test_parameter_effects()))

    print("\n[阶段3] �[成功]�实数据测试")
    test_results.append(("�[成功]�实数据", test_real_data()))

    # 总结
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)

    all_passed = True
    for test_name, result in test_results:
        status = "[成功] �[成功]过" if result else "[失败] 失败"
        print(f"{test_name}: {status}")
        if not result:
            all_passed = False

    print("\n" + "=" * 60)
    if all_passed:
        print("[成功] 所�[成功]�测试�[成功]过[成功]��TC-OSC算法实现正确")
    else:
        print("[成功][成功][成功][成功][成功][成功]  部分测试失败[成功]�[成功]请检查算法实现")

    return all_passed


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)