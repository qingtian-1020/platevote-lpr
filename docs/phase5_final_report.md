# 第五阶段：车牌识别系统纯性能优化最终报告

> 日期：2026-12-24  
> 范围：仅优化现有系统运行速度；不新增功能/模块/模型分支，不改变识别逻辑、E1、CTC、区域规则，不修改权重/训练数据/阈值，不删除识别历史，不直接禁用 legacy。  
> 配套文件：
> - `docs/phase5_performance_audit.md`
> - `results/reports/phase5_performance_baseline.json`
> - `results/reports/phase5_performance_comparison.json`
> - `results/reports/phase5_accuracy_regression.json`
> - `results/reports/phase5_experiment_summary.json`
> - `experiments/phase5/benchmark_phase5.py`、`experiments/phase5/shadow_optimizations.py`、`experiments/phase5/build_phase5_reports.py`

## 1. 结论先行

在**同一 400 张图片（282 张 reliable GT）、同一台 RTX 5060 Laptop、同一计时口径**下，相对阶段五新鲜基线（2 轮）：

| 指标 | 基线 | 优化后 | 变化 |
|---|---:|---:|---:|
| 平均推理耗时 | 172.90 ms | **145.96 ms** | **-26.93 ms（-15.58%）** |
| P50 | 7.10 ms | 7.18 ms | +1.23%（快速路径噪声） |
| P95 | 1379.10 ms | **1150.39 ms** | **-228.71 ms（-16.58%）** |
| P99 | 2029.98 ms | **1751.26 ms** | **-278.73 ms（-13.73%）** |
| 最大耗时 | 2204.45 ms | **1871.40 ms** | **-333.05 ms（-15.11%）** |
| 检测均值（含扫描） | 169.09 ms | **141.92 ms** | **-27.16 ms（-16.07%）** |
| 扫描样本均值 | 1307.65 ms | **1085.02 ms** | **-222.63 ms（-17.03%）** |
| 扫描 P95 | 2091.52 ms | **1814.49 ms** | **-277.03 ms（-13.25%）** |
| legacy 样本均值 | 1435.16 ms | **1189.39 ms** | **-245.77 ms（-17.13%）** |
| 快速路径均值 | 14.49 ms | 14.87 ms | +2.66%（噪声范围） |
| 总体 Wall 均值 | 180.41 ms | **153.73 ms** | **-14.79%** |
| 整牌准确率（282 reliable GT） | 80.14% | 80.14% | **0 变化** |
| 字符准确率 | 90.56% | 90.56% | **0 变化** |

**准确率零回归证据**：两轮各 400 张逐图结果签名（`plate_text` / `status` / `region` / `plate_type` / `bbox` / `scan_selected` / `legacy_candidate` 等）对比均为 **0/400 差异**；状态计数 `success=104 / warning=280 / failed=16` 完全不变；保护样本 v262（`MMH02CB4545`）、v272（`TN21BC6225`）、v275（`MH12MR0613`）、v138（`MP2622`）、v295（`SB4650`）签名全部保持。

**是否达成 70ms / P95 350ms 目标**：**没有**。旧审计给出的 `107.06 / 640.26 / 1649.23 ms` 来自历史混合缓存预测（旧缓存只有 15 张扫描样本且部分结果过期），不能与当前代码新鲜运行直接比较。当前 clean HEAD 对同一 400 张实际基线性为 **172.90ms / 1379.10 / 2029.98**；在上述严格约束下（不改模型权重、不删窗口、不放宽 E1、不禁用 legacy、不用 FP16 改变结果），扫描阶段仍由 intl LPRNet GPU 前向与数千个 OCR patch 决定，平均耗时只能安全下降约 15.6%，无法把新鲜基线压到 70ms。没有通过修改计时口径或牺牲准确率制造数字。

## 2. 哪个模块最耗时？

**`recognition_scan` 扫描阶段（计入检测阶段）是绝对瓶颈**：400 张中 49 张走扫描，其平均耗时约 1085–1308 ms，贡献了总平均耗时的绝大部分；351 张快速路径平均仅约 14–15 ms。

扫描内部：
- **intl LPRNet 批量推理**占扫描耗时约 80–90%：v161 有 7,525 个 94×24 patch（237 个 bs32 batch），v275 5,196 个，v262 4,938 个；`Torch .cpu()` 同步等待/拷贝与 GPU 前向是主要来源。
- 其次为预处理（逐 patch resize/cvtColor/转 Tensor）、CTC 贪心解码、候选支持统计 `compute_text_support`；legacy 扫描对 42 张样本仍必需，legacy 平均耗时约 1190–1435ms。

## 3. 哪项优化降低耗时最多？

按 Shadow 6 个代表扫描样本（v138/v262/v275/v295/v161/v122）独立对拍：

| 实验 | 变量 | 6 样本基线/对照 | 变化 | 决策 |
|---|---|---:|---:|---|
| E5-06 | `infer_batch` 预分配 numpy batch buffer | 1455.3 → 1387.5 ms | -4.7% | 采用 |
| E5-07 | `compute_text_support` 按唯一文本聚合 boxes | 1455.3 → 1343.1 ms | -7.7% | 采用 |
| E5-08 | 扫描 OCR batch 32→16 | 1455.3 → 1299.9 ms | -10.7% | 采用（单变量最大） |
| E5-09 | 以上三项组合 | 1455.3 → 1150.4 ms | -20.9% | 采用 |
| E5-10 | 组合 + CUDA Graph batch=16 | 1149.4 → 1089.1 ms（vs 同批 eager） | 额外 -5.2% | 采用 |

单变量中 **batch 32→16** 收益最大（纯前向 0.184 vs 0.247 ms/patch，完整 6 样本约 -10.7%）；最终 400 张两轮组合收益为平均 -15.58%、P95 -16.58%、P99 -13.73%。

## 4. 采用的优化与代码改动

修改文件仅 3 个正式源码 + 1 个测试同步：

1. **`src/recognizer.py` — `infer_batch` 预分配 numpy batch buffer**
   - 原来逐 patch 调 `preprocess_for_lprnet` 创建 `[1,3,24,94]` Tensor 再 `torch.cat`，再 `.to(device)`。
   - 现在一次分配 `(B,3,24,94)` float32 numpy buffer，循环写入每个 patch 的 resize/cvtColor 结果，`np.divide(buf, 255.0, out=buf)` 后一次转 Tensor。
   - 保留空图/非 ndarray/通道数校验；逐像素运算顺序与原实现一致，实测 logits 逐位相等。
2. **`src/scan_candidates.py` — `compute_text_support` 等价重构**
   - 原实现：对每个 unique text 遍历全部 entries 调 `text_compatible`（O(U·N)，v161 约 129,653 次调用/208ms）。
   - 新实现：先按唯一文本聚合 boxes，再在唯一文本集合上判断兼容并求 boxes 并集（O(U²)）；`supports[text]` 的“兼容文本在多少个不同窗口框上出现”语义完全一致。
3. **`src/config.py` — `SCAN_BATCH_SIZE` / `SCAN_LEGACY_BATCH_SIZE` 32→16**
   - Shadow 全量测试 batch=8 会改变 v138/v275 签名（已拒绝）；batch 24/48/64 均慢于 16；batch16 在 400 张两轮中签名 0 差异。
   - `PLATE_SCAN_STRATEGY=baseline` 回退路径仍保持旧 batch 384/192 与旧网格。
4. **`src/recognizer.py` — CUDA Graph 扩展至 batch=16**
   - 利用已有 `_ensure_graph` 机制，允许 batch `(1,2,16)`；静态输入在 `inference_mode(False)` 创建、捕获在 `inference_mode` 下复用，失败自动回退 eager。
   - 在 `LPRRecognizer.warmup` 中增加 `infer_batch([dummy]*16)` 预热，避免首张扫描图承担一次性 graph capture 开销。
   - 实测 graph16 2.768ms/batch vs eager16 3.075ms/batch；6 样本额外约 -5.2%，与 eager 签名 0 差异。
5. **`tests/test_scan_strategy.py` — 同步期望 batch=16**
   - 原测试硬编码 adaptive_v1 batch=32；阶段五按实测改为 16，baseline 回退期望 384/192 保持不变。

## 5. 被放弃/未采用的方案

| 方案 | 结论 | 原因 |
|---|---|---|
| LPRNet ONNX + ORT CUDA | 放弃 | legacy 导出因 `adaptive_avg_pool2d` 输出 23 不整除输入高 24 失败；显式等价池化包装导出成功后，ORT CUDA bs16 5.729ms/batch 慢于 torch 3.093ms，logits maxdiff≈0.024 且 bs16/64/128 argmax 不一致 |
| CUDA Graph batch=32/64/128 | 放弃（32+） | graph32 相对 eager32 仅 0–3%，graph64/128 更慢；仅 batch16 有稳定收益 |
| LPRNet channels_last | 放弃 | 纯前向 3.163 vs 2.948ms/batch 更慢（虽 logits 完全一致） |
| cudnn.benchmark | 放弃 | 2.936 vs 2.948ms/batch，仅噪声，无稳定收益 |
| batch=8 | 放弃 | 改变 v138/v275 签名；batch 24/48/64 也更慢 |
| greedy_decode 稀疏 softmax / 批量解码 | 放弃 | 微基准 2.16ms/100 vs 原实现 1.6ms/100，反而更慢 |
| 重复 patch 缓存 | 放弃 | 重复率仅约 0.1%（v161 8/7525、v275 7/5196、v138 3/2409），收益可忽略 |
| LPRNet FP16 autocast | 放弃 | E2-D 已证实 logit 最大差≈0.059，改变 7 个样本结果/E1；不能以准确率换速度 |
| 禁用 legacy | 禁止/放弃 | E2-E 已证实小图退化；v262/v272/v275 依赖 legacy |
| 半分辨率 JPEG 解码 / 448×256 输入 / Detector FP16 / channels_last / 检测 ONNX-TensorRT | 放弃 | E2-E 已否决，阶段五不重复 |
| 复杂双缓冲/流水线、窗口删减 | 未做 | 接近新增流程或改变扫描语义，无法在阶段五严格准入条件下证明安全 |

## 6. 是否影响识别准确率？

**不影响**：
- 282 张 reliable GT 整牌准确率：`226/282 = 80.1418%`（前后一致）
- 字符准确率：`1775/1960 = 90.5612%`（前后一致）
- 状态分布：`success 104 / warning 280 / failed 16`（前后一致）
- 两轮 400 张逐图 signature：第 1 轮 0/400 差异、第 2 轮 0/400 差异
- 历史关键样本全部签名一致且耗时下降：
  - v262：1545.1 → 1265.0ms（-18.13%），`MMH02CB4545`
  - v272：1290.6 → 1063.6ms（-17.59%），`TN21BC6225`
  - v275：2009.0 → 1627.6ms（-18.98%），`MH12MR0613`
  - v138：794.7 → 676.8ms（-14.83%），`MP2622`
  - v295：821.8 → 666.1ms（-18.95%），`SB4650`

未修改模型权重、训练数据、E1、CTC、置信度阈值、车牌区域规则或车牌类型判断逻辑。

## 7. 测试与回归

- 完整 `pytest`：见 `results/reports/phase5_pytest_full.txt`（最终运行 541 个用例通过；修改前审计运行同样无失败点）。
- 基准/对拍脚本：`experiments/phase5/benchmark_phase5.py`（支持 `--variant baseline_runtime` 还原旧运行时、`--rounds`、`--warmup`、`--only`）。
- 对比数据：`results/reports/phase5_performance_baseline.json`（2 轮官方基线，内含 clean HEAD 单轮 fresh 核对记录）、`results/reports/phase5_performance_optimized.json`（2 轮优化版）、`results/reports/phase5_performance_comparison.json`、`results/reports/phase5_accuracy_regression.json`、`results/reports/phase5_experiment_summary.json`。
- 所有正式对比使用同一 400 张 / 282 reliable GT；不把历史盲测集当作全新盲测。

## 8. 是否还有可继续优化瓶颈？

有，但在阶段五约束内已接近安全上限：
1. **intl LPRNet GPU 前向仍是扫描最大头（约 80–90%）**：进一步提速需要 FP16/INT8/TensorRT 或等价模型加速，但必须重新建立“全检测结果一致 + reliable GT 不降”的严格准入（E2-D 已拒绝直接 FP16 autocast）。
2. **扫描 patch 数量巨大**（单张 2,400–7,525 个）：减少无效/重复窗口收益最大，但属于扫描算法/区域逻辑调整，阶段五禁止；且需先证明不影响 v262/v272/v275/v138/v295 等历史案例与 E1。
3. **CPU/GPU 批间同步**：每 batch 的 `.cpu()` 同步等待仍有成本，理论上可用双缓冲流水线重叠预处理/解码与 GPU 前向，但会引入更复杂调度流程，阶段五未采用。
4. **legacy 内部多阶段 OCR**：可继续研究内部窗口去重/调度，但不能删除 legacy，且需逐样本证明候选不丢失。

## 9. 回滚方案

- 推荐：`git revert <phase5 commit>`（阶段五独立 commit）。
- 或仅恢复三个正式源码与测试：
  `git checkout <phase5 commit>^ -- src/config.py src/recognizer.py src/scan_candidates.py tests/test_scan_strategy.py`
- 临时策略回退：设置环境变量 `PLATE_SCAN_STRATEGY=baseline` 可回退旧扫描网格与旧 batch（384/192），但它不是阶段五基线口径；完整回滚请使用 git revert。
- 模型权重阶段五未改动，无需恢复权重。

## 10. 复现命令

```powershell
$env:PYTHONPATH = "."
# 官方 2 轮基线（还原优化前运行时）
.\.venv\Scripts\python.exe experiments\phase5\benchmark_phase5.py --rounds 2 --warmup 1 --variant baseline_runtime --tag baseline_runtime_shadow --output results\reports\phase5_performance_baseline_runtime.json
# 优化后 2 轮
.\.venv\Scripts\python.exe experiments\phase5\benchmark_phase5.py --rounds 2 --warmup 1 --tag phase5_optimized --output results\reports\phase5_performance_optimized.json
# 汇总报告
.\.venv\Scripts\python.exe experiments\phase5\build_phase5_reports.py
# 测试
$env:QT_QPA_PLATFORM = "offscreen"
.\.venv\Scripts\python.exe -m pytest -q
```