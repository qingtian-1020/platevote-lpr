# 多地区检测数据集审计 · datasets/multiregion_v1

构建脚本：`experiments/multiregion/scripts/build_dataset.py`（可重复执行；统计底稿 `experiments/multiregion/audit/dataset_build_stats.json`）

## 1. 数据集定义

- 任务：YOLO Detect 目标检测，单类别 `0: license_plate`，标签为归一化 `cls cx cy w h`。
- `data.yaml`：`datasets/multiregion_v1/data.yaml`（`path: datasets/multiregion_v1`，`train: images/train`，`val: images/val`）。
- 划分：按图片内容 MD5 去重后随机 80/20 分层到 train / val（seed=42）；**原始 `dataset/`（dev210、test90、blind30）完全未参与训练与验证**。

## 2. 数据来源、许可与规模

| 来源 | 许可 | 原始规模 | train | val | 说明 |
|---|---|---:|---:|---:|---|
| CCPD 1k（HuggingFace `zenitsu09/ccpd-100k-yolo` → `ccpd_test_1k.zip`） | Apache-2.0 | 1000 | 850 | 150 | 大陆蓝牌/绿牌/夜间/模糊/倾斜/远距/遮挡；bbox 由 CCPD 文件名第 3 段解码 |
| Roboflow Vehicle Registration Plates（HuggingFace `keremberke/license-plate-object-detection` → `valid.zip`） | CC BY 4.0 | 1765 | 1377 | 388 | 多国/外国车牌，多车牌场景，COCO 转 YOLO |
| **合计** | | **2765** | **2227** | **538** | 覆盖：大陆蓝牌、新能源绿牌、外国牌、夜间/低照度、远距小目标、倾斜/模糊/遮挡 |

CCPD 1k 子分布：ccpd_base 592、ccpd_challenge 104、ccpd_tilt 96、ccpd_blur 67、ccpd_fn 64、ccpd_green 39（新能源绿牌）、ccpd_db 38（暗光）。

## 3. 校验结果

| 检查项 | 结果 |
|---|---|
| 图片↔标注一一对应 | 通过（空标签/缺图 0，不可解码图片 0） |
| 坐标越界 | 0 条越界（越界框被记录并剔除；实际 0 条） |
| 宽高为正 | 0 条非正宽高 |
| 空标签/无效标签 | 0 条进入数据集 |
| 图片 MD5 完全重复 | 0 条重复（重复即跳过并记录） |
| 分组防泄漏 | 以图片 MD5 唯一分组后随机划分，同一图片不跨 train/val |
| 未验证合成数据 | 0 张（仅真实公开标注图片） |
| 原始人工标签 | 未修改（`dataset/annotations/ground_truth.csv` SHA256 保持不变） |
| test90 | 封存，未参与任何训练/验证/调参 |

## 4. 已知限制（如实披露）

1. **澳门黑牌 / 香港车牌没有外部可用的合法标注训练集**：本项目本地港澳车辆标注属于 dev/test 评测侧，严禁入训；公开可下载的港澳黑牌车辆级 YOLO 标注集未找到明确许可来源，故未下载。本轮模型对澳门黑牌（v287/v289）的检测能力只能由「多国车牌 + 大陆数据」的通用检测能力迁移，以及阶段 F 的自适应重试/有限困难搜索来评估与补救，不能保证达到港澳专项召回目标——将在阶段 G 如实报告，不用滑窗 OCR 文本或未验证合成数据粉饰。
2. Roboflow 数据含较多小/多牌与低分辨率图，存在标签噪声可能；保留原样并在阶段 D 做困难样本分析。
3. 训练/验证集仅来自外部公开集；另有 `experiments/multiregion/eval/dev210_bbox`（165 张）与 `dev_c7`（31 张）作为本项目域内验收集，`test90_bbox_SEALED`（73 张）冻结后仅测一次。

## 5. 分组统计表（外部训练集）

| 维度 | train | val |
|---|---:|---:|
| 图片总数 | 2227 | 538 |
| 标注框总数 | 3663 | 554+（多车牌） |
| 中国大陆（ccpd） | 850 | 150 |
| 外国/多国（roboflow） | 1377 | 388 |

> 详细逐项计数见 `experiments/multiregion/audit/dataset_build_stats.json`。