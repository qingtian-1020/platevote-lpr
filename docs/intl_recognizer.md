# 港澳 / 外国车牌识别模型说明

## 目标与边界

原有大陆 LPRNet（`models/LPRnet.pt`，65 字符：31 省简称 + 24 字母 + 10 数字）**完全保留不动**，
用于保证国内车牌识别效果。新增独立模型 `models/LPRnet_intl.pt` 负责香港、澳门与外国车牌，
避免改写大陆字符集或解码规则带来的回归风险。

## 模型结构

- 网络：沿用项目 `LPRNet`（输入 94×24，时间步 23，CTC）。
- 字符集：`0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ`（36 类，包含大陆模型没有的 `I/O`）
  + blank = 36，共 37 类。
- 初始化：从大陆 `LPRnet.pt` 加载 58/66 个形状兼容的骨干层，分类头重新初始化。
- 训练脚本：`scripts/train_intl_recognizer.py`
  - 真实样本：`ground_truth.csv` 中 `eval_split=dev` 的 P3/P4/C7 裁剪图（49 张）；
  - 合成样本：随机生成港澳/欧美常见格式、白/黄/黑/蓝底版、蓝条、不同字体与字符间距，
    并叠加透视、旋转、光照、模糊、低分辨率、噪声、运动模糊与反光遮挡；
  - 真实样本按 80–100 倍过采样，与合成样本混合训练；
  - 验证集只用 `blind + test` 的 P3/P4（22 张），不参与训练。

复现命令：

```powershell
.\.venv\Scripts\python.exe scripts\train_intl_recognizer.py `
  --epochs 24 --synthetic 16000 --real-repeat 80 --out models\LPRnet_intl.pt `
  --metrics experiments\intl_recognizer\metrics.json
```

## 运行时接入

1. `src/recognizer.py`：`LPRRecognizer` 支持自定义字符集/类别数，`greedy_decode` 接受
   可选 `chars/blank_idx`；不传时与旧版大陆行为完全一致。
2. `src/pipeline.py`：
   - 启动时若 `models/LPRnet_intl.pt` 存在则加载为 `intl_recognizer`；不存在则自动退回大陆单模型。
   - `_recognize_best` 分派：
     - 显式 `region_hint=hongkong/macau/foreign` → 强制非大陆模型；
     - `region_hint=mainland` → 只走大陆模型；
     - `auto` → 同时得到两个候选；蓝/绿底版且大陆文本以省简称开头时强保护大陆结果；
       白/黑底可信时允许非大陆候选略占优切换；黄底要求非大陆候选有明显置信度优势；
       大陆结果格式非法或置信度接近时选择非大陆候选；
     - 结果新增 `recognizer_branch` 字段（`mainland` / `intl`）记录实际分支。
   - YOLO 对低对比度小尺寸港澳/外国牌可能漏检：无检出且非大陆模型可用时，执行
     `_scan_plate_with_intl`（粗扫 → top3 细化 → 边界多候选复识别），命中后仍走正常透视矫正与校验。
3. `src/plate_region.py` / `src/plate_validator.py`：仅当 `intl_supported=True` 时把港澳/外国
   视为受支持地区；外国车牌按 `A-Z0-9`、3–12 位通用格式校验。直接旧调用不传该参数时行为不变。
4. `region_supported` 用于 GUI/历史记录的“支持性”判断；非大陆结果仍可能因画质/置信度给出
   warning，**格式合法不等于识别一定正确**。

## 当前效果（2026-12-23）

验证集（P3/P4 blind+test 共 22 张裁剪图，字符集含 I/O）：

- 整牌完全正确：5/22 = **22.7%**
- 位置字符准确率（近似）：**57.0%**
- 许多错误仅 1 个字符（如 `JAG2UAR→JA62UAR`、`OX65AMD→0X65NND` 等强相似字符混淆）。

车辆图 C7（35 dev / 15 test；大陆模型基线均为 0）：

| 划分 | 自动分派整牌正确 | 基线（大陆单模型） |
|---|---:|---:|
| dev | 16 / 35（45.7%） | 0 / 35 |
| test | 5 / 15（33.3%） | 0 / 15 |

典型样例（`experiments/intl_recognizer/eval_summary.json`）：

| 图片 | 结果 | 分支/兜底 |
|---|---|---|
| v272 | `TN21BC6225` | intl / recognition_scan |
| v273 | `B2228HM` | intl / high_res_960 |
| v274 | `AB44887` | intl / 正常检测 |
| v275 | `MH12MR0613` | intl / recognition_scan |
| v280 | `G526JHD` | intl / 正常检测 |

国内效果保护验证（C1/C2/C5/C6 已标注车辆图，自动分派 vs 关闭非大陆模型的基线）：

| 划分 | 样本数 | 自动分派正确 | 基线正确 | 结果变化数 |
|---|---:|---:|---:|---:|
| dev | 119 | 106 | 106 | 0 |
| test | 51 | 43 | 43 | 0 |

## 已知限制

- 非大陆真实标注仍然很少（22 张验证、50 张 C7），模型泛化有限；完全正确率仍偏低，
  下一步应补充港澳/欧洲/北美真实车牌数据并继续微调，而不是继续只堆合成数据。
- 强相似字符（`0/O`、`1/I`、`5/S`、`8/B`）仍会混淆；目前没有地区字典/语言模型纠错。
- 外国车牌没有统一版式；当前只做通用 `A-Z0-9` 格式校验，仍需人工复核高风险结果。