# VadCLIP 项目结构

## 项目概述

VadCLIP (Video Anomaly Detection with CLIP) - 基于CLIP的视频异常检测系统，支持多种在线聚类算法。

---

## 根目录文件

| 文件/文件夹 | 说明 |
|------------|------|
| `run_single_video.py` | **主脚本**：单视频聚类分析，支持TC-OSC和DD-OSC两种聚类算法，两阶段可视化（collect_only + replay_visualization） |
| `extract_enhanced_features.py` | 提取增强特征脚本 |
| `extract_enhanced_features_simple.py` | 简化版特征提取 |
| `run_analysis.py` | 分析脚本 |
| `test_tc_osc.py` | TC-OSC算法测试 |
| `test_dd_osc_integration.py` | DD-OSC集成测试 |
| `test_curve_similarity.py` | 曲线相似度测试 |
| `test_extract.py` / `test_enhance_simple.py` | 特征提取相关测试 |
| `fix_cpu_mode.py` | CPU模式修复脚本 |
| `cluster_anomaly_detection.py` | 聚类异常检测主逻辑 |
| `visualize_false_positives.py` | 误报可视化 |

---

## 核心源码目录 `src/`

```
src/
├── clustering/           # 聚类算法模块
├── visualization/       # 可视化模块
├── clip/               # CLIP模型相关
├── utils/              # 工具函数
├── model.py            # 主模型
├── crop.py             # 裁剪相关
└── *_train/test.py     # 训练/测试脚本
```

### `src/clustering/` - 聚类算法

| 文件 | 说明 |
|------|------|
| `base_clusterer.py` | 聚类器基类接口 |
| `clusterer_factory.py` | 聚类器工厂，统一的算法创建入口 |
| `tc_osc.py` | **TC-OSC算法** (Temporally-Coherent Online Spherical Clustering) - 时序一致性在线球面聚类 |
| `dd_osc.py` | **DD-OSC算法** (Density-Driven Online Spherical Clustering) - 密度驱动在线球面聚类 |

### `src/visualization/` - 可视化模块

| 文件 | 说明 |
|------|------|
| `tsne_visualizer.py` | t-SNE可视化器，包含`compute_tsne_with_pca()`函数用于预计算t-SNE坐标 |
| `incremental_visualizer.py` | 增量可视化回调器，支持两阶段可视化（数据收集+回放），`replay_from_data()`方法支持使用预计算坐标 |
| `data_collector.py` | 数据收集器，CollectedData类保存帧索引、异常分数、特征和t-SNE坐标到pkl文件 |

### `src/clip/` - CLIP模型

| 文件 | 说明 |
|------|------|
| `clip.py` | CLIP模型实现 |
| `model.py` | 模型定义 |
| `simple_tokenizer.py` | 分词器 |

### `src/utils/` - 工具函数

| 文件 | 说明 |
|------|------|
| `dataset.py` | 数据集处理 |
| `layers.py` | 网络层定义 |
| `lr_warmup.py` | 学习率预热 |
| `tools.py` | 通用工具 |
| `xd_detectionMAP.py` / `ucf_detectionMAP.py` | mAP计算 |

---

## 数据目录

### `list/` - 标注和列表文件

| 文件 | 说明 |
|------|------|
| `annotations_multiclasses.txt` | 多类别标注文件 |
| `annotations.txt` | 标注文件 |
| `xd_CLIP_rgbtest.csv` / `ucf_CLIP_rgbtest.csv` | CLIP特征CSV列表 |
| `gt.npy` / `gt_label.npy` | 地面真值数据 |
| `make_gt_*.py` / `make_list_*.py` | 数据制作脚本 |

### `features/` - 特征存储

| 文件夹 | 说明 |
|--------|------|
| `enhanced/` | 增强特征存储目录 |
| `test/` | 测试集特征 |

### `model/` - 模型权重

| 文件 | 说明 |
|------|------|
| `model_xd.pth` | XD数据集预训练模型 |

---

## 输出目录

### `collected_data/` - 两阶段可视化数据

保存为`.pkl`文件，包含：
- `frame_indices`: 帧索引列表
- `anomaly_scores`: 异常分数列表
- `features`: 原始特征列表
- `tsne_coords`: 预计算的t-SNE 2D坐标
- `method`: 算法名称
- `video_name`: 视频名称

### `incremental_viz/` - 增量可视化输出

按时间戳分组的文件夹结构：
```
incremental_viz/
├── v=xxx_tc_osc_clip_2026-04-01_22-18/
│   ├── frames/           # PNG帧图片
│   │   ├── frame_00000.png
│   │   └── ...
│   └── videos/           # 合成的视频
│       └── xxx_replay.mp4
└── ...
```

### `output_single_video/` - 静态图和NPZ结果

| 文件 | 说明 |
|------|------|
| `*_results.npz` | 聚类结果（异常分数、标签等） |
| `*_all_algorithms_results.npz` | 所有算法结果 |
| `*_analysis_*.png` | 静态可视化图（异常曲线+t-SNE散点图） |

---

## 使用流程

### 两阶段可视化（推荐）

**阶段1：收集数据**
```bash
python run_single_video.py --collect_only --video_name <视频名>
```

**阶段2：回放可视化+生成视频**
```bash
python run_single_video.py --replay_visualization --generate_video
```

### 一次性生成静态图
```bash
python run_single_video.py --visualize
```

---

## 算法说明

### TC-OSC (Temporally-Coherent Online Spherical Clustering)
- 特点：特征EMA平滑 + 球面余弦距离 + 高斯核映射 + 延迟确认机制
- 参数：`alpha`(EMA平滑), `gamma`(高斯核宽度), `cluster_lr`, `novel_threshold`, `confirm_window`, `max_clusters`

### DD-OSC (Density-Driven Online Spherical Clustering)
- 特点：微聚类 + 全局密度衰减 + 距离×密度双因子评分
- 参数：`radius`, `decay_rate`, `theta_sparse`, `theta_normal`, `gamma`, `k`, `lr`, `epsilon`

---

## 关键代码路径

| 功能 | 代码位置 |
|------|----------|
| 聚类器创建 | `ClustererFactory.from_string()` |
| 异常分数计算(静态图) | `clusterer.compute_anomaly_scores()` |
| 异常分数计算(增量) | `clusterer.process_frame()` / `partial_fit()` |
| t-SNE坐标预计算 | `compute_tsne_with_pca()` |
| 数据收集 | `DataCollector.on_single_point_processed()` |
| 可视化回放 | `IncrementalVisualizationCallback.replay_from_data()` |
