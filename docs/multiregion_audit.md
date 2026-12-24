# 多地区车牌检测升级 · 阶段 A 完整审计报告

生成时间：2026-12-24｜执行分支：`experiment/multiregion-adaptive`｜基线 commit：`e313c4138fe3cf86c7590b418bda1a164a5ebe2e`（创建分支时工作区干净，0 个未提交修改）

## 1. 安全保护与备份

| 项目 | 状态 / 路径 |
|---|---|
| Git 分支 | `experiment/multiregion-adaptive`（自 `feat/round5-traceability` 创建），原 `main` / `feat/round5-traceability` 未改动 |
| commit | `e313c4138fe3cf86c7590b418bda1a164a5ebe2e` |
| 备份清单 | `experiments/multiregion/audit/backup_manifest.json`（含 3 个原始权重、8 个核心源码/配置、6 个标注元文件、402 个 dataset 图片逐文件 SHA256） |
| 可核验哈希表 | `experiments/multiregion/audit/backup_manifest.sha256.txt` |
| 原始数据/权重 | 全部只读，未覆盖、未改写；所有新产物只写入 `experiments/multiregion/`、`datasets/multiregion_v1/`、`models/multiregion/` |
| 配置保留 | `src/phase6_profiles.py` 的 A/B/C 三套配置原样保留，B 仍为默认；未提交任何生产代码变更 |
| test90 | 封存：未用于训练/调参；仅在最终模型冻结后的阶段 G 一次性运行（本次审计只读其元数据做统计） |

### 原始权重 SHA256

| 文件 | 大小 | SHA256 |
|---|---:|---|
| `models/yolov11-pose.pt`（原生产权重，只读） | 19,752,904 | `a56057239f0c294190c2d5abe83b488a251a65b35ae83f979ea9f25ed1822ba9` |
| `models/LPRnet.pt` | 4,106,181 | `6fa7461ecf297d48fd12db3a4c3a108ca7d6b7177a9d4bac81d884887f95ddca` |
| `models/LPRnet_intl.pt` | 3,895,805 | `60e461957138b44ea48fd3baa8df3ce30a858f2d8cc86781883f78ec24772840` |
| `models/multiregion/yolo11n.pt`（**新增**官方 Detect 预训练权重，AGPL-3.0，Ultralytics assets v8.3.0） | 5,613,764 | `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` |

## 2. 运行环境与硬件

| 项目 | 实测值 |
|---|---|
| OS | Windows 11 (10.0.26300) |
| Python | 3.13.14（项目 `.venv`） |
| PyTorch / CUDA build | 2.9.1+cu128 / CUDA 12.8，`cuda.is_available()=True` |
| Ultralytics | 8.4.253 |
| OpenCV | 5.1.0 |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU，显存 8123.4 MiB（审计时空闲 7043.0 MiB / 已用 1080.4 MiB），Compute Capability 12.0，驱动 616.92 |
| 训练可用显存 | 约 6.8 GiB（扣除桌面占用）；YOLO11n @640 batch=32 AMP 实测可运行 |

## 3. 当前 YOLO 权重与模型结构

| 项目 | 实测值 |
|---|---|
| 权重 | `models/yolov11-pose.pt`（原仓库 `yolov11-lprnet-ccpd/inference/weights/yolov11-pose.pt` 副本） |
| 模型类型 | **Pose**（`ultralytics.nn.tasks.PoseModel`，检测头 `Pose`），**不是 Detect** |
| 关键点 | `kpt_shape = [4, 3]`（车牌四角点 x,y,visibility） |
| 类别 | 单类：`{0: "license_plate"}` |
| 参数量 / stride | 9,715,447 / 32 |
| 训练来源 | 参考仓库 `yolov11-lprnet-ccpd/yolov11-pose/src/train.py`：`YOLO(yolo11s-pose.pt, task="pose")` 在 CCPD 上训练；`configs/data.yaml` 单类 license_plate + kpt_shape [4,3]；默认 epochs 30 / imgsz 640 / batch 64 / AdamW lr0 0.003 |
| 结论 | 原 Pose 权重不能当作普通 Detect 直接微调（head 输出 4 角点通道，损失/解码不同）。迁移学习采用官方 **YOLO11n Detect** 预训练权重 `yolo11n.pt`（`Detect` head，2,590,035 参数，单类），在 `models/multiregion/` 下独立保存；未覆盖原权重。 |

## 4. 当前推理调用链与 B/C 配置

- `gui/worker.py` → `src.phase6_profiles.recognize_vehicle_default()` → `get_default_pipeline()`（默认 `PLATE_PROFILE=B`）→ `ProfileBPipeline` → `FastPlateDetector`。
- `FastPlateDetector(PlateDetector)`：
  - 继承 CUDA Graph 快速路径：letterbox 到固定 **480×288**，`conf=0.25`，无检出时复用同一预测张量以 `fallback_conf=0.10` 再解码一次（low_conf，不再前向）；
  - **覆写 `_retry_for_missing_detection()` 返回空**：禁用 960 高分辨率重试与 ±15°/±30° 旋转重试；
  - **覆写 `_scan_plate_with_intl()` 返回 None**：禁用 `recognition_scan` 与 legacy 滑窗兜底。
- `ProfileBPipeline` 还关闭了自适应增强、原图/车牌质量分析（`skip_quality=True`），保留完整透视几何（3× upscale）、倾斜双几何、E1 几何校验、LPRNet（大陆 + 国际权重）、CTC、格式/地区校验。
- C 版（`ProfileCPipeline` = 原 `PlateRecognitionPipeline`）保留扫描/重试/增强/质量分析；A 版在 B 基础上去掉倾斜双几何并降 upscale 至 1。三者均原样保留。
- 因此 B 版下检测失败样本（如截图 5 张）在 3–4 ms 内以 `failed_fast` 返回「未检测到车牌」。

## 5. 数据集与 C7 标签审计

- `dataset/`：400 张 = 车辆 300（dev 210 / test 90）+ 车牌裁剪 100（dev 70 / blind 30）。
- 真实检测可用标签（原有 `has_bbox=1, bbox_space=image`）：**车辆 221 张** = CCPD 190（C1 50 / C2 50 / C3-DB 20 / C5 40 / C6 30）+ AMVD 31（全部 C7）；C4 40、C3 adverse 17、港澳车辆 22 无框。车牌裁剪 100 张不是车辆场景检测框，不能直接做检测召回 GT。
- **新发现（非 AI 猜测，来自原有人工裁剪元数据）**：P3 港澳车牌裁剪的 `bbox` 字段即人工在原图定位裁剪的原始坐标（裁剪尺寸 == 框尺寸；同 `group_id` 一一配对），据此可无歧义恢复 **澳门 12 辆车**框（含 v287/v289 及夜间 v138/v140），香港 P3 8 个裁剪经模板匹配（score 0.996–0.9998，loc 与 bbox 完全一致）对应 **5 帧**车辆图（v293/v294/v296/v297/v300，其中 3 帧含 2 块牌）。共新增 17 张真实框标注，存于 `experiments/multiregion/eval/eval_manifest.json`（不改原 CSV，仅评测用；含 v287/v289 的 test 框封存至阶段 G）。
- 恢复后检测可用集：dev210 = 165 张（原 154 + 11）；test90 = 73 张（原 67 + 6）；**C7 dev = 31 张**（AMVD 21 + 澳门 5 + 香港 5），**C7 test = 15 张**（AMVD 10 + 澳门 5）。
- C7 标签等级：weak 31（AMVD 参考文本）、reliable 10（澳门人工辨读）、none 9；来源：AMVD 31 / Macau 11 / HK 8。

### 各分组统计（原始 GT）

| 分组 | 总数 | 原 bbox | dev / test | 来源 |
|---|---:|---:|---|---|
| C1 正常正面 | 50 | 50 | 35 / 15 | CCPD |
| C2 倾斜 | 50 | 50 | 35 / 15 | CCPD |
| C3 夜间暗光 | 40 | 20 | 28 / 12 | CCPD-DB 20 / adverse 17 / Macau 3 |
| C4 雨雾 | 40 | 0 | 28 / 12 | DAWN 18 / adverse 22 |
| C5 模糊远距 | 40 | 40 | 28 / 12 | CCPD |
| C6 遮挡反光 | 30 | 30 | 21 / 9 | CCPD |
| C7 港澳外国 | 50 | 31（AMVD） | 35 / 15 | AMVD 31 / Macau 11 / HK 8 |
| 合计 | 300 | 221 | 210 / 90 | |

### 训练数据可用性结论

- 项目自有 400 张全部属于验收/评测侧（dev/test/blind），**不能也未被用于训练**，否则会污染 dev210 / test90。
- 训练数据必须来自独立公开数据：已选定并记录了许可的 CCPD 1k（Apache-2.0，自文件名解码框，含 39 张绿牌）与 Roboflow Vehicle Registration Plates valid（CC BY 4.0，1765 张，COCO 转 YOLO，多国车牌/多车牌）。详见 `docs/dataset_audit.md`。
- 港澳本地黑牌的真实车辆级训练框：本地唯一配对标注属于评测侧，未用于训练；外部公开数据无明确许可的澳门黑牌车辆集，按「不下载许可不明数据」规则不采用。此为本轮对澳门黑牌的真实数据限制，将在阶段 D/G 如实报告，不以合成数据或滑窗 OCR 文本冒充解决。

## 6. 阶段 A 结论

1. 原权重是 YOLO11-Pose（CCPD 单类），已选用官方 YOLO11n Detect 权重做迁移学习，未触碰原权重。
2. B 版为了 10 ms 延迟关闭了失败重试与滑窗；这解释了 C7 失败样本 3–4 ms 直接 failed 的现象。
3. 检测可用标注仅 221 张（+17 恢复框仅用于评测）；训练必须靠独立公开数据；所有原始文件、test90、B/C 配置均已保护。