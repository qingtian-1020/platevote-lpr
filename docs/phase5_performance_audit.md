# 第五阶段：车牌识别系统纯性能优化只读审计

> 审计日期：2026-12-24  
> 目标：不新增功能、不改变识别逻辑/E1/CTC/区域规则、不降低可靠 GT 准确率、不禁用 legacy、不破坏历史关键样本，降低真实端到端耗时与 P95/P99。  
> 本文档记录修改正式代码前的只读审计结论；正式修改与最终结果见 `docs/phase5_final_report.md`。

## 1. 仓库、环境与基线状态

- 分支：`feat/round5-traceability`
- 审计开始时 HEAD：`8b425a3 fix: unify GUI history stats with image/batch/version identity and add accuracy audit`
- 工作区已有上一阶段未提交的数据标注修改（`dataset/annotations/README.md`、`dataset_stats.json`、`ground_truth.csv`、`docs/dataset_analysis.md`、`scripts/prepare_dataset.py`）以及已暂存删除的两个 HTML 文档；阶段五不触碰这些文件，阶段五提交只包含性能优化相关文件。
- GPU：NVIDIA GeForce RTX 5060 Laptop
- Python / 运行时：项目 `.venv`；PyTorch `2.9.1+cu128`，CUDA 可用；`onnxruntime 1.22.0`（TensorRT/CUDA/CPU provider 可用，`tensorrt` Python 包不可导入）；`onnx 1.24.0`，无 `onnxscript`。
- 模型权重 SHA-256（审计时记录，阶段五未修改任何模型权重）：
  - `models/yolov11-pose.pt`：`A56057239F0C294190C2D5ABE83B488A251A65B35AE83F979EA9F25ED1822BA9`
  - `models/LPRnet.pt`：`6FA7461ECF297D48FD12DB3A4C3A108CA7D6B7177A9D4BAC81D884887F95DDCA`
  - `models/LPRnet_intl.pt`：`60E461957138B44EA48FD3BAA8DF3CE30A858F2D8CC86781883F78EC24772840`
- 修改前完整 `pytest` 已运行，无失败点（约 541 个用例；环境 safe-delete hook 会返回 exit 1 并吞掉 summary，输出见 `results/reports/phase5_pytest_full.txt` 审计前记录）。

### 1.1 计时口径（保持不变）

`total_inference_time_ms` 仍为核心阶段和：

```
detection_time_ms + perspective_time_ms + enhancement_time_ms + recognition_time_ms
```

其中 recognition_scan 的耗时计入 `detection_time_ms`（`detection_scan.elapsed_ms`）；不把读图、写盘、画图算入核心推理。阶段五没有调整计时公式、起止点或统计样本集合。

### 1.2 与用户给出的 107.06ms 旧基线的口径差异

用户给出的旧审计基线：平均 `107.06 ms`、P95 `640.26 ms`、P99 `1649.23 ms`、检测均值 `103.34 ms`、字符识别 `1.73 ms`。该数据来自上一轮基于**混合缓存预测**的审计，缓存中旧 dev 批次只有 15 张扫描样本且部分结果已过时（例如 v138 旧缓存为 failed，而当前正式代码为 warning / `MP2622`）。

在 clean HEAD 上使用同一套 `PlateRecognitionPipeline.recognize_vehicle`（`enable_enhancement=True, enhancement_mode="adaptive", region_hint=None, save_prediction=False, return_images=False`）对 `ground_truth.csv` 全部 400 张重新运行，得到的新鲜基线为：

| 指标 | 旧审计口径 | 阶段五新鲜基线（clean HEAD 单轮） |
|---|---:|---:|
| 平均耗时 | 107.06 ms | **175.12 ms** |
| P50 | — | 7.03 ms |
| P95 | 640.26 ms | **1394.86 ms** |
| P99 | 1649.23 ms | **2064.71 ms** |
| 最大耗时 | — | 2285.72 ms |
| 检测均值 | 103.34 ms | 171.28 ms |
| 透视均值 | — | 1.45 ms |
| 增强均值 | — | 0.86 ms |
| 识别均值 | 1.73 ms | 1.53 ms |
| Wall 均值 | — | 183.40 ms |

样本结构：400 张中 **49 张**走 `recognition_scan`（开发测试 34、独立测试 11、最终盲测 4；其中 **42 张**触发 legacy），**351 张**走快速车辆路径；状态 `success=104 / warning=280 / failed=16`；282 张 reliable GT 整牌准确率 `226/282 = 80.14%`，字符准确率 `1775/1960 = 90.56%`。

因此阶段五所有优化收益以**同一 400 张的新鲜基线**比较，不虚报“107→70ms”的达成情况；后续为满足多轮波动统计，使用 shadow `baseline_runtime` 还原优化前运行时重新测 2 轮作为官方基线（`results/reports/phase5_performance_baseline.json`，均值 172.90ms / P95 1379.10 / P99 2029.98）。

## 2. 只读热点剖析

### 2.1 顶层热点（v161 cProfile，总 2.66s）

| 函数/位置 | 累计耗时 | 说明 |
|---|---:|---|
| `LPRRecognizer.infer_batch` | 1.956 s | 其中 `Tensor.cpu` 1.291 s、`_forward_logits` 0.447 s、`model.forward` 0.441 s |
| `select_topk_candidates` | 0.211 s | 候选排序/去重 |
| `compute_text_support` | 0.208 s | 129,653 次 `text_compatible` 调用占 0.186 s |
| `preprocess_for_lprnet` | 0.162 s | 逐 patch resize + cvtColor + 转 Tensor |
| `greedy_decode` | 0.160 s | 15,050 次调用（2 次运行总量） |
| `imdecode` | 0.052 s | 读图 |

代表样本扫描规模：

| 样本 | patches | OCR batches (bs=32) | scan 耗时 | legacy 耗时 | 备注 |
|---|---:|---:|---:|---:|---|
| v138 | 2,409 | 76 | ~745–779 ms | — | 小图；关键样本 |
| v295 | 2,406 | — | ~766–825 ms | — | 关键样本 |
| v262 | 4,938 | — | ~1,533 ms | ~571 ms | 关键样本 |
| v275 | 5,196 | 166 | ~1,930–1,964 ms | ~584–628 ms | 关键样本，小图 legacy 必需 |
| v287 | 5,743 | — | ~1,936 ms | ~926 ms | — |
| v161 | 7,525 | 237 | ~2,116–2,175 ms | ~1,002–1,025 ms | 当前最慢 |
| v122 | 4,152 | — | ~1,176–1,199 ms | ~451 ms | — |

结论：扫描耗时几乎全部落在 intl LPRNet 批量推理（GPU 前向 + `.cpu()` 同步拷贝），其次是预处理、CTC 贪心解码与候选支持统计；legacy 规模巨大但**不能直接禁用**（E2-E 已证明会导致小图外国牌识别退化，v262/v272/v275 等保护样本依赖它）。

### 2.2 infer_batch 内部拆分

- v138：预处理约 47ms（插桩重复计数时显示约 94ms）、`torch.cat` + `.to(device)` 18.4ms、`_forward_logits` CPU 侧 283ms、`.cpu()` 等待+拷贝 434ms。
- v275：预处理约 112ms、fwd 620ms、`.cpu()` 923ms。
- 说明 GPU 异步前向/回传同步与 CPU 侧逐 patch Tensor 创建/拼接均有成本。

### 2.3 LPRNet intl 纯 GPU 前向微基准

| batch | ms/batch | ms/patch |
|---:|---:|---:|
| 1 | 1.561 | 1.561 |
| 16 | **3.093** | **0.1933** |
| 32 | 8.037 | 0.2511 |
| 64 | 15.779 | 0.2466 |
| 128 | 31.937 | 0.2495 |
| 256 | 64.195 | 0.2508 |

batch=16 在纯前向中明显更快；需完整扫描端到端验证（后续 E5-08 做了对照）。

### 2.4 重复计算与可优化点核查

- **重复 patch**：v161 重复 8/7,525、v275 7/5,196、v138 3/2,409（约 0.1%），缓存收益可忽略。
- **重复图像缩放**：主扫描工作图长边 960，legacy 工作图长边 520，各自独立 resize；收益很小。
- **重复候选处理**：`compute_text_support` 对每个唯一文本遍历全部 entries 调 `text_compatible`（O(U·N)），同一文本出现大量窗口时严重重复；可等价改为按唯一文本聚合 boxes（O(U²)）。
- **逐 patch Tensor 创建与 `torch.cat`**：`infer_batch` 对每个 patch 调 `preprocess_for_lprnet` 创建 `[1,3,24,94]` Tensor 再 concat，可预分配 numpy NCHW batch buffer，一次转 Tensor。
- **OCR batch 大小**：当前 32/32 并非纯前向最优；后续 shadow 测 8/16/24/32/48/64。
- **CPU/GPU 传输**：每 batch 一次 `.cpu()` 同步不可避免（解码在 CPU numpy）；本轮不做复杂双缓冲/流水线（接近新增流程，风险高）。
- **select_topk_candidates**：约 0.2s / 2s，占比较小，且聚类/去重语义敏感，阶段五不做高风险重写。

## 3. 已否决或不可行方向（审计记录）

1. **LPRNet ONNX + ORT CUDA**：
   - 默认 dynamo 导出因缺 `onnxscript` 失败；`dynamo=False` 导出因 `adaptive_avg_pool2d(f, (1, 23))` 输出 23 不是输入高 24 的整除因子被 legacy ONNX symbolic 拒绝。
   - 用等价显式切片均值包装导出成功（`experiments/phase5/models/lprnet_{intl,mainland}_fp32.onnx`），但 ORT CUDA 在 bs16 为 5.729ms/batch，慢于 torch 3.093ms/batch；logits maxdiff≈0.024，bs16/64/128 argmax_eq=False。**否决**。
2. **CUDA Graph batch=32/64/128**：
   - 需在 `inference_mode` 上下文捕获、`static_in` 在 `inference_mode(False)` 创建；捕获成功后 graph32 与 eager32 结果完全一致，但 5 个代表样本仅约 0–3% 变化（v138 746.2 vs 743.4ms、v295 743.5 vs 766.8、v275 1867.8 vs 1930.4、v161 2066.5 vs 2115.7、v122 1156.9 vs 1175.9ms）；graph64/128/eager64 普遍更慢。**batch32+ 否决**（后续单独验证 batch16）。
3. **LPRNet channels_last**：微基准 3.163 vs 2.948ms/batch（更慢），虽然 logits 完全一致，**否决**。
4. **cudnn.benchmark**：2.936 vs 2.948ms/batch，噪声范围，**否决**。
5. **LPRNet FP16 autocast**：E2-D 已验证 logit max abs diff≈0.059，改变 v138/v141/v148/v275/v293/v295/v297 等 7 个样本结果/E1，**否决**。
6. **半分辨率 JPEG 解码、448×256 输入、Detector FP16、Detector channels_last、Detector ONNX/TensorRT**：E2-E 已否决，阶段五不重复。
7. **直接禁用 legacy**：用户明确禁止，且 E2-E 已证实小图退化，**否决**。
8. **greedy_decode 重写**：稀疏 softmax/批量解码微基准 2.16ms/100 条，慢于原实现 1.6ms/100 条，**否决**。

## 4. 审计结论与优化计划

1. 热点集中在扫描 OCR：GPU 前向本身约 0.18–0.25 ms/patch，叠加每 batch 的预处理、Tensor 组装与 `.cpu()` 同步；不改窗口/不删功能/不改模型/不改 E1 的前提下，安全收益来自：
   - E5-06：`infer_batch` 预分配 numpy batch buffer（数值逐位一致）；
   - E5-07：`compute_text_support` 唯一文本聚合（集合语义等价）；
   - E5-08：扫描 OCR batch 32→16（需全 400 张签名对拍；batch8 已发现会改变 v138/v275，拒绝）；
   - E5-10：CUDA Graph batch=16（需全 400 张签名对拍）。
2. 所有改动先做独立 shadow 对拍，再组合；正式对比使用同一 400 张 / 282 reliable GT、多轮预热统计。
3. 预计仅靠上述安全优化无法把新鲜基线平均 172.9ms 压到旧口径下的 70ms 目标：49 张扫描样本平均仍含数千 patch，GPU 纯前向已占扫描约 80–90%。真实收益与未达标原因将在最终报告中如实披露，不用改计时口径或牺牲准确率换数字。