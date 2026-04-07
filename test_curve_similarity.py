#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
测试不同参数下异常分数曲线的相似性
验证参数是否只改变比例，不改变走向
"""

import os
import sys
import subprocess
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.spatial.distance import cosine
import json


def load_anomaly_scores_from_npz(npz_file):
    """从npz文件加载异常分数"""
    data = np.load(npz_file)
    return data['anomaly_scores']


def run_with_params(params):
    """使用指定参数运行一次测试"""
    cmd = [
        sys.executable, "run_single_video.py",
        "--video_name", "v=0yHBkMBE8r4__#1_label_B1-0-0",
        "--feature_dir", "D:/桌面/毕业设计/features/test/XDTestClipFeatures",
        "--method", "tc_osc",
        "--normalize_l2",
        "--visualize",
        "--tc_osc_alpha", str(params['alpha']),
        "--tc_osc_gamma", str(params['gamma']),
        "--tc_osc_cluster_lr", str(params['cluster_lr']),
        "--tc_osc_novel_threshold", str(params['novel_threshold']),
        "--tc_osc_confirm_window", str(params['confirm_window']),
        "--tc_osc_max_clusters", str(params['max_clusters'])
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode == 0:
        # 找到生成的npz文件
        output_dir = "output_single_video"
        npz_files = [f for f in os.listdir(output_dir) if f.endswith(".npz")]
        if npz_files:
            latest_npz = sorted(npz_files, key=lambda x: os.path.getmtime(os.path.join(output_dir, x)))[-1]
            scores = load_anomaly_scores_from_npz(os.path.join(output_dir, latest_npz))
            return scores, True
    return None, False


def compare_curves(curve1, curve2):
    """比较两条曲线的相似性"""
    # 1. 皮尔逊相关系数（形状相似性）
    if len(curve1) == len(curve2):
        pearson_corr, _ = stats.pearsonr(curve1, curve2)
    else:
        # 如果长度不同，截断到较短的长度
        min_len = min(len(curve1), len(curve2))
        pearson_corr, _ = stats.pearsonr(curve1[:min_len], curve2[:min_len])

    # 2. 余弦相似性（方向相似性）
    if len(curve1) == len(curve2):
        cos_sim = 1 - cosine(curve1, curve2)
    else:
        min_len = min(len(curve1), len(curve2))
        cos_sim = 1 - cosine(curve1[:min_len], curve2[:min_len])

    # 3. 均方根误差（RMSE，尺度差异）
    if len(curve1) == len(curve2):
        rmse = np.sqrt(np.mean((curve1 - curve2) ** 2))
    else:
        min_len = min(len(curve1), len(curve2))
        rmse = np.sqrt(np.mean((curve1[:min_len] - curve2[:min_len]) ** 2))

    # 4. 最大差异
    if len(curve1) == len(curve2):
        max_diff = np.max(np.abs(curve1 - curve2))
    else:
        min_len = min(len(curve1), len(curve2))
        max_diff = np.max(np.abs(curve1[:min_len] - curve2[:min_len]))

    # 5. 标准化后的相关系数（去除尺度影响）
    curve1_norm = (curve1 - np.mean(curve1)) / np.std(curve1) if np.std(curve1) > 0 else curve1
    curve2_norm = (curve2 - np.mean(curve2)) / np.std(curve2) if np.std(curve2) > 0 else curve2

    if len(curve1_norm) == len(curve2_norm):
        norm_corr, _ = stats.pearsonr(curve1_norm, curve2_norm)
    else:
        min_len = min(len(curve1_norm), len(curve2_norm))
        norm_corr, _ = stats.pearsonr(curve1_norm[:min_len], curve2_norm[:min_len])

    return {
        'pearson_correlation': pearson_corr,
        'cosine_similarity': cos_sim,
        'normalized_correlation': norm_corr,
        'rmse': rmse,
        'max_difference': max_diff,
        'mean_curve1': np.mean(curve1),
        'mean_curve2': np.mean(curve2),
        'std_curve1': np.std(curve1),
        'std_curve2': np.std(curve2)
    }


def test_extreme_parameters():
    """测试极端参数组合"""
    print("测试极端参数组合下的曲线相似性")
    print("="*80)

    # 基准参数（默认）
    baseline_params = {
        'alpha': 0.2,
        'gamma': 0.15,
        'cluster_lr': 0.05,
        'novel_threshold': 0.8,
        'confirm_window': 5,
        'max_clusters': 10
    }

    # 极端参数组合
    extreme_combinations = [
        {
            'name': '保守参数（低灵敏度）',
            'params': {
                'alpha': 0.5,      # 强平滑
                'gamma': 0.3,      # 宽核
                'cluster_lr': 0.01, # 慢学习
                'novel_threshold': 0.85, # 高阈值
                'confirm_window': 10, # 长确认窗口
                'max_clusters': 5   # 少簇
            }
        },
        {
            'name': '激进参数（高灵敏度）',
            'params': {
                'alpha': 0.1,      # 弱平滑
                'gamma': 0.1,      # 窄核
                'cluster_lr': 0.2, # 快学习
                'novel_threshold': 0.65, # 低阈值
                'confirm_window': 3, # 短确认窗口
                'max_clusters': 20  # 多簇
            }
        },
        {
            'name': '中等参数',
            'params': {
                'alpha': 0.3,
                'gamma': 0.2,
                'cluster_lr': 0.1,
                'novel_threshold': 0.75,
                'confirm_window': 7,
                'max_clusters': 15
            }
        }
    ]

    # 运行基准测试
    print("运行基准测试（默认参数）...")
    baseline_scores, success = run_with_params(baseline_params)
    if not success:
        print("基准测试失败")
        return

    print(f"基准曲线长度: {len(baseline_scores)}")
    print(f"基准曲线统计: 均值={np.mean(baseline_scores):.4f}, 标准差={np.std(baseline_scores):.4f}")

    results = []

    # 测试每个极端组合
    for combo in extreme_combinations:
        print(f"\n测试 {combo['name']}...")
        print(f"参数: {combo['params']}")

        scores, success = run_with_params(combo['params'])
        if success:
            comparison = compare_curves(baseline_scores, scores)
            results.append({
                'name': combo['name'],
                'params': combo['params'],
                'comparison': comparison,
                'scores_mean': np.mean(scores),
                'scores_std': np.std(scores)
            })

            print(f"  曲线长度: {len(scores)}")
            print(f"  统计: 均值={np.mean(scores):.4f}, 标准差={np.std(scores):.4f}")
            print(f"  皮尔逊相关系数: {comparison['pearson_correlation']:.4f}")
            print(f"  标准化相关系数: {comparison['normalized_correlation']:.4f}")
            print(f"  RMSE: {comparison['rmse']:.4f}")
        else:
            print(f"  测试失败")

    return baseline_scores, results


def visualize_comparisons(baseline_scores, results):
    """可视化比较结果"""
    if not results:
        return

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # 1. 原始曲线对比
    ax1 = axes[0, 0]
    ax1.plot(baseline_scores, 'b-', linewidth=2, label='基准曲线 (默认参数)')

    colors = ['r-', 'g-', 'm-']
    for i, result in enumerate(results):
        # 需要重新运行获取分数（这里简化显示）
        ax1.plot([0, len(baseline_scores)-1], [result['scores_mean'], result['scores_mean']],
                colors[i][0] + '--', alpha=0.5, label=f"{result['name']} 均值")

    ax1.set_xlabel('时间片段')
    ax1.set_ylabel('异常分数')
    ax1.set_title('不同参数下的异常分数曲线（示意图）')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. 相关系数对比
    ax2 = axes[0, 1]
    names = [r['name'] for r in results]
    pearson_corrs = [r['comparison']['pearson_correlation'] for r in results]
    norm_corrs = [r['comparison']['normalized_correlation'] for r in results]

    x = np.arange(len(names))
    width = 0.35

    ax2.bar(x - width/2, pearson_corrs, width, label='皮尔逊相关系数')
    ax2.bar(x + width/2, norm_corrs, width, label='标准化相关系数')

    ax2.set_xlabel('参数组合')
    ax2.set_ylabel('相关系数')
    ax2.set_title('曲线相似性比较')
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=45, ha='right')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')

    # 3. 统计量对比
    ax3 = axes[1, 0]
    baseline_mean = np.mean(baseline_scores)
    baseline_std = np.std(baseline_scores)

    means = [r['scores_mean'] for r in results]
    stds = [r['scores_std'] for r in results]

    # 添加基准线
    ax3.axhline(y=baseline_mean, color='b', linestyle='--', alpha=0.5, label='基准均值')
    ax3.axhline(y=baseline_mean + baseline_std, color='b', linestyle=':', alpha=0.3, label='基准均值±标准差')
    ax3.axhline(y=baseline_mean - baseline_std, color='b', linestyle=':', alpha=0.3)

    ax3.bar(x, means, width, yerr=stds, capsize=5, alpha=0.7)
    ax3.set_xlabel('参数组合')
    ax3.set_ylabel('异常分数均值±标准差')
    ax3.set_title('统计量对比')
    ax3.set_xticks(x)
    ax3.set_xticklabels(names, rotation=45, ha='right')
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')

    # 4. RMSE对比
    ax4 = axes[1, 1]
    rmses = [r['comparison']['rmse'] for r in results]

    ax4.bar(x, rmses, width, color='orange', alpha=0.7)
    ax4.set_xlabel('参数组合')
    ax4.set_ylabel('RMSE')
    ax4.set_title('均方根误差（与基准的差异）')
    ax4.set_xticks(x)
    ax4.set_xticklabels(names, rotation=45, ha='right')
    ax4.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig('parameter_curve_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()

    print(f"\n可视化图表已保存: parameter_curve_comparison.png")


def test_parameter_individual_effect():
    """测试单个参数的影响"""
    print("\n" + "="*80)
    print("测试单个参数对曲线的影响")
    print("="*80)

    # 基准参数
    baseline_params = {
        'alpha': 0.2,
        'gamma': 0.15,
        'cluster_lr': 0.05,
        'novel_threshold': 0.8,
        'confirm_window': 5,
        'max_clusters': 10
    }

    # 运行基准测试
    baseline_scores, success = run_with_params(baseline_params)
    if not success:
        print("基准测试失败")
        return

    # 测试每个参数单独变化
    param_tests = [
        ('alpha', [0.1, 0.3, 0.5]),
        ('gamma', [0.1, 0.2, 0.3]),
        ('cluster_lr', [0.01, 0.1, 0.2]),
        ('novel_threshold', [0.65, 0.75, 0.85]),
        ('confirm_window', [3, 7, 10]),
        ('max_clusters', [5, 15, 20])
    ]

    individual_results = {}

    for param_name, values in param_tests:
        print(f"\n测试参数 {param_name}:")
        param_results = []

        for value in values:
            test_params = baseline_params.copy()
            test_params[param_name] = value

            print(f"  {param_name}={value}...")
            scores, success = run_with_params(test_params)

            if success:
                comparison = compare_curves(baseline_scores, scores)
                param_results.append({
                    'value': value,
                    'mean': np.mean(scores),
                    'std': np.std(scores),
                    'pearson_corr': comparison['pearson_correlation'],
                    'norm_corr': comparison['normalized_correlation'],
                    'rmse': comparison['rmse']
                })

                print(f"    均值: {np.mean(scores):.4f}, 相关系数: {comparison['pearson_correlation']:.4f}")
            else:
                print(f"    测试失败")

        individual_results[param_name] = param_results

    # 分析单个参数的影响
    print("\n" + "="*80)
    print("单个参数影响分析")
    print("="*80)

    for param_name, results in individual_results.items():
        if results:
            print(f"\n{param_name}:")

            # 计算参数变化对统计量的影响
            means = [r['mean'] for r in results]
            corrs = [r['pearson_corr'] for r in results]
            values = [r['value'] for r in results]

            # 均值变化范围
            mean_range = max(means) - min(means)

            # 相关系数最小值（最不相似的情况）
            min_corr = min(corrs)

            print(f"  均值变化范围: {mean_range:.4f}")
            print(f"  最小相关系数: {min_corr:.4f}")

            if min_corr > 0.95:
                print(f"  → 参数对曲线形状影响很小（相关系数>0.95）")
            elif min_corr > 0.8:
                print(f"  → 参数对曲线形状有一定影响")
            else:
                print(f"  → 参数对曲线形状影响显著")

    return individual_results


def main():
    """主函数"""
    print("TC-OSC参数对曲线走向影响测试")
    print("="*80)

    # 测试极端参数组合
    baseline_scores, extreme_results = test_extreme_parameters()

    if extreme_results:
        # 可视化比较
        visualize_comparisons(baseline_scores, extreme_results)

        # 分析结果
        print("\n" + "="*80)
        print("结论分析")
        print("="*80)

        for result in extreme_results:
            corr = result['comparison']['pearson_correlation']
            norm_corr = result['comparison']['normalized_correlation']

            print(f"\n{result['name']}:")
            print(f"  皮尔逊相关系数: {corr:.4f}")
            print(f"  标准化相关系数: {norm_corr:.4f}")

            if corr > 0.95 and norm_corr > 0.95:
                print(f"  → 曲线形状几乎相同，参数主要改变比例")
            elif corr > 0.8:
                print(f"  → 曲线形状相似，但有明显差异")
            else:
                print(f"  → 曲线形状差异显著")

    # 测试单个参数的影响
    individual_results = test_parameter_individual_effect()

    print("\n" + "="*80)
    print("总体结论")
    print("="*80)

    # 基于测试结果给出建议
    print("\n基于测试结果的建议:")
    print("1. 如果参数只改变曲线比例，不改变走向:")
    print("   - 网格搜索可以更关注异常分数的统计特性（均值、标准差）")
    print("   - 可以简化参数搜索空间")
    print("   - 重点优化异常检测的灵敏度（阈值选择）")

    print("\n2. 如果参数显著改变曲线走向:")
    print("   - 需要完整的网格搜索")
    print("   - 关注曲线形状与标注的对齐度")
    print("   - 可能需要更复杂的评分函数")

    print("\n3. 下一步行动:")
    print("   - 运行更全面的参数影响测试")
    print("   - 分析异常分数与真实标注的相关性")
    print("   - 根据结果调整网格搜索策略")


if __name__ == "__main__":
    main()