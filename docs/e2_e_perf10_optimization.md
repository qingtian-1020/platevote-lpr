# E2-E 10ms 识别耗时优化尝试总结

## 目标
把车牌识别耗时优化到 10 ms 以内；允许尝试模型权重/推理链路改动，若无法在保持现有识别结果的前提下稳定达成，则保留其它稳定优化，不改动默认识别语义。

## 最终结果（dev 280 单轮 profile）
| 分组 | 优化前中位/均值 | 当前中位/均值 | 当前 P95 | 说明 |
|---|---:|---:|---:|---|
| ALL n=280 | 13.21 / 166.29 ms | **10.43 / 164.20 ms** | 1279.31 ms | mean/P95 仍由 33 张 YOLO 漏检滑窗兜底主导 |
| FAST_VEH n=161 | 13.29 / 15.31 ms | **10.15 / 12.15 ms** | 15.86 ms | 常规车辆图（快速检测命中、无兜底） |
| CROP 直通 n=63 | 8.07 / 8.09 ms | 9.79 / 9.90 ms | 12.10 ms | 独立微基准约 5 ms；全量 profile 末尾段受 GC/系统停顿扰动 |
| 兜底/扫描组 n=56 | 791.38 / 778.34 ms | 777.04 / 774.92 ms | 1711.58 ms | 滑窗和检测重试路径，非本次可压到 10ms 的范围 |

FAST_VEH 阶段中位：detection 3.16 ms、perspective 1.31 ms、quality 1.59 ms、enhancement 0.69 ms、recognition 0.96 ms、total_inference 6.41 ms。

**结论：在保持全部识别结果/状态/地区判定/准确率完全不变的前提下，常规车辆图 FAST_VEH 中位从 13.29 ms 降到约 10.15 ms（约 -23.6%），但尚未稳定压到 10 ms 以内；剩余主要下限为 CPU JPEG 解码约 2 ms + GPU 检测前向约 2–3 ms + 透视图 1320×420 超采样 warp+area resize 约 1.3 ms，属于像素语义敏感路径。**

## 保留的稳定优化（语义零差）
1. `src/detector.py`：`_fast_decode` 改为单次整张预测 `.cpu().numpy()` + NumPy 筛选/NMS（与 ultralytics TorchNMS float32 语义对齐）；`_LetterboxBuffer` 复用预分配画布；`detect_fast` 去掉 stream 顺序下多余的设备 `_sync`。
2. `src/plate_region.py`：`classify_plate_color`/`assess_plate_style` 改 `cv2.inRange` 与 `_uint8_median` 精确直方图中位数；`classify_region` 支持复用 `plate_color_info`。
3. `src/plate_validator.py`：复用底版颜色分类结果（`plate_color_info`）。
4. `src/pipeline.py`：`plate_style` 只算一次并透传；可靠大陆蓝/绿样式直接返回大陆结果、跳过境外模型丢弃结果；8 位文本延迟 `classify_region` 计算；`_recognize_best` 去掉不影响 region 的重复 `plate_bgr` 颜色统计；耗时增强图用后台线程将 `assess_plate_style` 与增强重叠。
5. `src/recognizer.py`：预处理先 `cv2.resize` 再做 BGR→RGB、原地归一化，单候选免 `torch.cat`；移除 forward 前后冗余 `_sync`（`.cpu()` 已同步）。
6. `src/image_quality.py`：拉普拉斯绝对值原地化 + uint16 零拷贝视图求直方图中位数。
7. `src/perspective.py`：`rectify_plate`/`rectify_with_fallback` 复用已做的 `corner_check`，避免重复角点校验。
8. `src/visualize.py`：`imread_bgr` 用 `Path.read_bytes()+np.frombuffer` 替代 `np.fromfile`，保持错误语义与像素一致。

## 已实验但否定/回退的方案
- **半分辨率 JPEG 解码（`IMREAD_REDUCED_COLOR_2`）检测 + 后台全分辨率解码重叠**：原型 FAST_VEH 中位约 9.81 ms，但缩放后的检测框偏移导致 161 张中 21 张 `plate_text/status` 变化（如 v075/v052/v064），准确率构成改变，已回退。
- **GPU JPEG 解码（torchvision CUDA）**：40 张中 1 张状态变化，且 CPU BGR 转换/同步开销抵消解码收益，未采用。
- **条件 TTA（基准置信度 ≥0.97 跳过 gamma 候选）**：280 语义零差，但低置信样本变成两次单批前向，161 张中位反而 10.34–10.68 ms（对照 10.24–10.51），已回退。
- **检测输入降分辨率 448×256**：慢速节省约 0.4 ms 但 33/161 语义变化（v022/v055/v074 等状态/文本变化），未采用。
- **增强后质量分析后台化**：无净收益（线程竞争抵消），已回退。
- **无条件 style 线程**：此前已实测首 40 张变慢，改为仅耗时增强图触发。
- **UPSCALE=2/1、Detector FP16、channels_last、ONNX/TensorRT、Sobel 预筛等**：此前 E2-D 已确认存在准确率/输出变化或收益不足。

## 验证
- 全量 280 语义对拍（`tools/tmp/perf10_profile.json` vs `perf10_profile_before.json`）：`status/plate_text/input_mode/fallback/detection_source/dual` **0 差异**。
- dev 195 reliable：整牌 `162/195=83.08%`、字符 `1294/1357=95.36%`；mainland `146/175=83.43%`、字符 `96.13%` — 与 E2-D 基线完全一致。
- 全量 pytest：`533 passed, 11 warnings`（70.15s）。
- `src/config.py` 无改动（`UPSCALE=3` 保持）。

## 回退说明
未执行到“昨天下午前稳定版本”（`ead3908`，2026-12-22）的大回退：当前保留的改动与既有 E1/追溯/境外模型/扫描策略完全兼容且语义零差；直接回退会丢失昨日/今日新增的准确率与追溯能力。如需按指定 commit 回退识别链路，请确认目标 commit 与保留范围。