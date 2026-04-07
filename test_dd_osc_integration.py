#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
DD-OSC算法集成测试
验证DD-OSC和TC-OSC算法都能正常运行
"""

import os
import sys
import numpy as np

def test_dd_osc_standalone():
    """测试DD-OSC独立运行"""
    print("测试DD-OSC独立运行...")
    print("="*60)

    # 导入DD-OSC
    sys.path.append('src')
    from clustering.dd_osc import DDOSC_ClustererWrapper

    # 创建测试数据
    np.random.seed(42)
    n_samples = 50
    n_features = 512
    features = np.random.randn(n_samples, n_features)
    features = features / np.linalg.norm(features, axis=1, keepdims=True)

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

    # 测试所有方法
    print("1. 测试fit_predict方法...")
    labels = dd_osc.fit_predict(features)
    print(f"   标签形状: {labels.shape}")
    print(f"   唯一标签数量: {len(np.unique(labels))}")

    print("\n2. 测试compute_anomaly_scores方法...")
    scores = dd_osc.compute_anomaly_scores(features)
    print(f"   分数形状: {scores.shape}")
    print(f"   分数范围: [{np.min(scores):.4f}, {np.max(scores):.4f}]")
    print(f"   分数均值: {np.mean(scores):.4f}")

    print("\n3. 测试get_cluster_centers方法...")
    centers = dd_osc.get_cluster_centers()
    if centers is not None:
        print(f"   聚类中心形状: {centers.shape}")
        print(f"   聚类中心数量: {len(centers)}")
    else:
        print("   无聚类中心")

    print("\n4. 测试get_statistics方法...")
    stats = dd_osc.get_statistics()
    print(f"   微聚类数量: {stats['num_micro_clusters']}")
    print(f"   正常簇数量: {stats['num_normal_clusters']}")
    print(f"   平均簇权重: {stats['avg_cluster_weight']:.2f}")

    print("\n[通过] DD-OSC独立测试通过！")
    return True

def test_factory_integration():
    """测试工厂模式集成"""
    print("\n\n测试工厂模式集成...")
    print("="*60)

    # 导入工厂
    sys.path.append('src')
    from clustering.clusterer_factory import ClustererFactory, ClusteringMethod

    # 创建测试数据
    np.random.seed(42)
    n_samples = 30
    n_features = 512
    features = np.random.randn(n_samples, n_features)
    features = features / np.linalg.norm(features, axis=1, keepdims=True)

    print("1. 测试从字符串创建DD-OSC...")
    try:
        dd_osc = ClustererFactory.from_string("dd_osc")
        scores = dd_osc.compute_anomaly_scores(features)
        print(f"   [通过] 创建成功，分数形状: {scores.shape}")
    except Exception as e:
        print(f"   [失败] 创建失败: {e}")
        return False

    print("\n2. 测试从字符串创建TC-OSC...")
    try:
        tc_osc = ClustererFactory.from_string("tc_osc")
        scores = tc_osc.compute_anomaly_scores(features)
        print(f"   [通过] 创建成功，分数形状: {scores.shape}")
    except Exception as e:
        print(f"   [失败] 创建失败: {e}")
        return False

    print("\n3. 测试从枚举创建...")
    try:
        dd_osc = ClustererFactory.create_clusterer(ClusteringMethod.DENSITY_DRIVEN_ONLINE_SPHERICAL)
        scores = dd_osc.compute_anomaly_scores(features)
        print(f"   [通过] 枚举创建成功，分数形状: {scores.shape}")
    except Exception as e:
        print(f"   [失败] 枚举创建失败: {e}")
        return False

    print("\n4. 测试获取可用方法...")
    methods = ClustererFactory.get_available_methods()
    print(f"   可用方法: {methods}")
    if "dd_osc" in methods and "tc_osc" in methods:
        print("   [通过] 包含dd_osc和tc_osc")
    else:
        print("   [失败] 缺少dd_osc或tc_osc")
        return False

    print("\n5. 测试获取方法信息...")
    for method in ["dd_osc", "tc_osc"]:
        info = ClustererFactory.get_method_info()
        if info:
            print(f"   [通过] {method}信息获取成功")
            print(f"     名称: {info['name']}")
        else:
            print(f"   [失败] {method}信息获取失败")
            return False

    print("\n[通过] 工厂模式集成测试通过！")
    return True

def test_algorithm_comparison():
    """算法对比测试"""
    print("\n\n算法对比测试...")
    print("="*60)

    # 创建测试数据
    np.random.seed(42)
    n_samples = 100
    n_features = 512
    features = np.random.randn(n_samples, n_features)
    features = features / np.linalg.norm(features, axis=1, keepdims=True)

    # 添加一些异常点
    n_anomalies = 10
    anomaly_indices = np.random.choice(n_samples, n_anomalies, replace=False)
    for idx in anomaly_indices:
        features[idx] = features[idx] + np.random.randn(n_features) * 0.5
        features[idx] = features[idx] / np.linalg.norm(features[idx])

    # 导入并测试两个算法
    sys.path.append('src')
    from clustering.clusterer_factory import ClustererFactory

    results = {}

    for method_name in ["tc_osc", "dd_osc"]:
        print(f"\n测试 {method_name.upper()} 算法:")
        print("-"*40)

        try:
            clusterer = ClustererFactory.from_string(method_name)
            scores = clusterer.compute_anomaly_scores(features)

            results[method_name] = {
                'scores': scores,
                'mean': np.mean(scores),
                'std': np.std(scores),
                'max': np.max(scores),
                'min': np.min(scores)
            }

            print(f"  均值: {np.mean(scores):.4f}")
            print(f"  标准差: {np.std(scores):.4f}")
            print(f"  范围: [{np.min(scores):.4f}, {np.max(scores):.4f}]")

            # 检查异常点是否被检测到
            anomaly_scores = scores[anomaly_indices]
            normal_scores = np.delete(scores, anomaly_indices)

            if len(anomaly_scores) > 0 and len(normal_scores) > 0:
                mean_diff = np.mean(anomaly_scores) - np.mean(normal_scores)
                print(f"  异常点分数均值: {np.mean(anomaly_scores):.4f}")
                print(f"  正常点分数均值: {np.mean(normal_scores):.4f}")
                print(f"  均值差异: {mean_diff:.4f}")

        except Exception as e:
            print(f"  [失败] 测试失败: {e}")
            return False

    # 对比两个算法
    print("\n算法对比:")
    print("-"*40)
    if "tc_osc" in results and "dd_osc" in results:
        tc_mean = results["tc_osc"]['mean']
        dd_mean = results["dd_osc"]['mean']
        tc_std = results["tc_osc"]['std']
        dd_std = results["dd_osc"]['std']

        print(f"TC-OSC均值: {tc_mean:.4f} (±{tc_std:.4f})")
        print(f"DD-OSC均值: {dd_mean:.4f} (±{dd_std:.4f})")
        print(f"均值差异: {abs(tc_mean - dd_mean):.4f}")

        if tc_std < dd_std:
            print("TC-OSC分数更稳定（标准差更小）")
        else:
            print("DD-OSC分数更稳定（标准差更小）")

    print("\n[通过] 算法对比测试通过！")
    return True

def main():
    """主测试函数"""
    print("DD-OSC算法集成验证测试")
    print("="*60)

    all_passed = True

    # 测试1: DD-OSC独立运行
    if not test_dd_osc_standalone():
        all_passed = False

    # 测试2: 工厂模式集成
    if not test_factory_integration():
        all_passed = False

    # 测试3: 算法对比
    if not test_algorithm_comparison():
        all_passed = False

    print("\n" + "="*60)
    if all_passed:
        print("[通过] 所有测试通过！DD-OSC算法集成成功。")
        print("\n下一步建议:")
        print("1. 运行完整的视频分析: python run_single_video.py --method both --visualize")
        print("2. 调整DD-OSC参数以获得更好的异常检测效果")
        print("3. 对比两个算法在不同视频上的表现")
    else:
        print("[失败] 部分测试失败，请检查代码。")

    return 0 if all_passed else 1

if __name__ == "__main__":
    sys.exit(main())