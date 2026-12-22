# 第三方组件、数据与许可说明（THIRD_PARTY_LICENSES）

> 本文档列出「基于 YOLOv11-Pose 与 LPRNet 的多场景智能车牌识别系统」所使用的**开源模型权重、参考仓库、外部数据集与运行依赖**及其许可信息，并说明本项目代码的许可建议与合规注意事项。
>
> **重要声明**：本文档基于仓库内 `LICENSE`、权重元数据、各数据集 README 与公开仓库的常见许可信息整理，**不构成法律意见**；许可条款以各官方仓库/数据页面最新文本为准。凡未经联网核验的条目已标注「未核验」。本项目为课程/课程设计性质的学术实践，**不用于商业用途**；如计划商用或再分发，请按第 6 节逐项完成合规复核。

---

## 1. 上游参考仓库与模型权重

### 1.1 参考仓库整体

| 项目 | 事实 | 来源 |
|---|---|---|
| 仓库根 `LICENSE` | **MIT License**，`Copyright (c) 2025`（**未署名作者**），标准 MIT 全文 1,056 B | 本工作区 `LICENSE`（实测） |
| README 自述上游 | 称项目克隆/参考自 `https://github.com/Auroral0810/yolov11-LPRnet`（并称上游采用 MIT 许可） | `README.md`；**该上游仓库的存在性、内容与许可未联网核验（未核验）** |
| 仓库内两份权重 | `inference/weights/yolov11-pose-best.pt`（YOLOv11-Pose 检测+4 角点）与 `inference/weights/lprnet-best.pt`（LPRNet 字符识别），均为原训练产物（`best/` 前缀、`_orig_mod.` 键）的改名副本 | `docs/repository_analysis.md` §1、§3 |
| 权重是否单独声明许可 | 仓库未对两份权重单独声明许可；YOLO 权重内嵌 `AGPL-3.0` 许可串 | `docs/repository_analysis.md` §10 |

### 1.2 Ultralytics YOLO（YOLOv11-Pose 权重与代码）

| 项目 | 说明 |
|---|---|
| 组件 | `yolov11-pose-best.pt` 权重（由 Ultralytics `yolo11s-pose.yaml` 训练而来，内嵌 `ultralytics 8.4.14`、`license "AGPL-3.0 (https://ultralytics.com/license)"`）；运行时依赖 `ultralytics` 包 |
| 许可 | **GNU Affero General Public License v3.0（AGPL-3.0）**；Ultralytics 另提供商业许可选项 |
| 来源 | 权重内嵌元数据（`train_args`、`license` 字段）；Ultralytics 官方仓库 `https://github.com/ultralytics/ultralytics`（许可文本以其 `LICENSE` 为准） |
| 使用方式 | 本项目**不重新训练**该权重，仅在推理阶段加载执行检测与 4 角点回归；`ultralytics` 以 `pip install ultralytics` 安装 |
| 合规提示 | AGPL-3.0 对「通过网络提供修改版服务」有源代码开放要求；若将本系统对外提供服务或再分发含该权重的镜像，需评估 AGPL 义务，或向 Ultralytics 取得商业许可。**本仓库根 MIT 声明与 YOLO 权重的 AGPL-3.0 存在许可张力**（见 §6） |

### 1.3 LPRNet（字符识别权重与参考实现）

| 项目 | 说明 |
|---|---|
| 组件 | `lprnet-best.pt` 权重（LPRNet 结构 + CTC 解码，65 字符集：0–9、A–Z 去 I/O、31 个省级简称 + blank） |
| 许可 | 按上游仓库整体 **MIT License**（`Copyright (c) 2025`，无作者名）推断；权重未单独声明许可。**若上游原仓库另有许可，以其官方为准（未核验）** |
| 参考论文 | Zherzdev S., Gruzdev A. *LPRNet: License Plate Recognition via Deep Neural Networks*, 2018（arXiv:1806.10447）——论文本身不构成代码/权重许可 |
| 使用方式 | 本项目**不重新训练**该权重；`src/recognizer.py` 为本项目**独立重写**的推理实现（结构按权重键名对齐、greedy CTC 解码），仅加载权重；原仓库 `LPRnet/src/test.py` 的评测代码未作为本项目运行路径 |
| 数据集 | 原仓库 README 提及 CCPD 及其扩展集（CCPD-Green / CCPD-Blur / CCPD-Challenge / CCPD-DB / CCPD-FN / CCPD-Rotate / CCPD-Tilt 等）用于训练/测试；本项目未使用原仓库训练流程 |

> 说明：上述两个权重是「开源模型与原仓库」的产物；本项目的自主开发部分（`src/` 推理流水线、质量感知增强、地区-格式-可信度校验、人工复核闭环、PySide6 GUI、实验与文档）见 `README.md` 与 `docs/technical_report.md` 第 3、8 章。**README 自述 95.37%、权重内嵌指标、本项目实测三套口径互不相同，不可混用**（见 `docs/repository_analysis.md` §8）。

---

## 2. 数据集来源与许可

本项目使用的 400 张图片（300 车辆 + 100 车牌）来自以下公开数据源，经筛选、重命名、统一划分后放入 `dataset/`，原始来源与许可如下（详见 `dataset/README.md`、`docs/dataset_analysis.md` §1.1）：

| 代码 | 数据集 / 页面 | 许可 | 本项目用量 | 备注 |
|---|---|---|---|---|
| `CCPD` | CCPD 中文车牌数据集（Kaggle 镜像 `zenitsu09/ccpd-subset-30k`；CCPD 官方为 MIT） | **MIT**（以官方为准） | 车辆 190、车牌 60 | 用于 C1/C2/C3(DB)/C5/C6 车辆与 P1/P2/P5 裁剪图；皖牌 224/250 |
| `adverse` | `adverse_lpr`（Kaggle `yusufmorsi/adverse-condition-image-restoration-for-lpr`） | **MIT** | 车辆 39 | C3 Night 17 + C4 Foggy 22；无标注 |
| `DAWN` | DAWN 驾驶环境数据集（Kaggle `shuvoalok/dawn-dataset`） | **CC BY-NC-SA 4.0（署名-非商业性使用-相同方式共享）** | 车辆 18 | C4 雨天 12 + 雾天 6；**仅限非商业用途**，再分发需署名并同许可 |
| `HK` | Hong Kong Cars License Plates 视频（Kaggle） | **CC0** | 车辆 8、车牌 8 | 单段 56.9 秒视频；车辆帧无文本、无 bbox；全部划入 dev |
| `Macau` | Roboflow 澳门车牌项目 | **CC BY 4.0** | 车辆 14、车牌 12 | 夜间雨街 3 + 街景 11 + 车牌 12；需署名 |
| `AMVD` | `andrewmvd/car-plate-detection`（Kaggle） | **CC0** | 车辆 31、车牌 20 | 400–600 px 压缩图；仅「人工辨读约…」弱参考文本，**不作准确率真值** |

### 2.1 香港 / 澳门及外国样本的人工辨读说明

- 香港、澳门车牌（P3 共 20 张、C7 中港澳车辆 19 张）的**文本真值并非来自官方标注**，而是项目成员**对照原图人工辨读**所得，记录在 `dataset/manifest.csv` 的 `plate_text` / `note` 字段（`label_level=reliable` 或 `weak`，详见 `docs/dataset_analysis.md` §4）。
- 人工辨读可能存在误读（如 `AA-55-48`、`GIBEON` 等特殊格式）；其在实验中**不计入大陆整牌/字符准确率**，仅用于「待扩展标记率、地区判定、格式校验、输出样例、人工修正」等用途。
- AMVD 外国车牌的 51 行参考文本为**弱参考**，只能报告「参考一致率（探索性）」，**不能称为准确率**。
- 香港/澳门/外国车牌图片的版权归原数据源与拍摄者所有；本项目仅按各自许可（CC0 / CC BY 4.0 / CC0）在课程实践范围内使用，**不再分发原始图片**时需遵守对应许可的署名/非商用要求。

### 2.2 数据使用边界

- 本项目数据仅用于教学与科研实验；**DAWN 非商用**、**Macau 需署名**、**CCPD 官方要求学术用途**（Kaggle 镜像标注 MIT，以 CCPD 官方页面为准）。若将本仓库公开或商用，请先核对各数据源最新条款，必要时从仓库中移除受限图片并仅保留脚本与清单。
- 数据集不含真实「雨雾夜间」的可靠真值与 bbox（C4 40 张、adverse Night 17 张、港澳车辆 22 张均无可靠真值），因此本项目**不报告**这些场景的准确率，也不将其结果外推为「全场景通用准确率」。

---

## 3. 运行依赖与许可（Python 包）

`requirements.txt` 的版本以本机 `.venv`（Python 3.13）`pip freeze` 为准；下表为直接依赖的用途与常见许可（**以各项目官方仓库为准；标注「待核验」者未逐条核对许可文本**）：

| 包 | 本项目用途 | 许可（常见） | 备注 |
|---|---|---|---|
| `ultralytics` | 加载 YOLOv11-Pose 权重做检测与角点回归 | **AGPL-3.0**（另有商业许可） | 与 YOLO 权重同源，注意 AGPL 义务 |
| `torch` / `torchvision` | LPRNet 推理、张量计算、GPU 加速 | **BSD-3-Clause** | 本机通过 PyTorch 官方 `cu128` 源安装（见 `requirements.txt` 注释）；CPU 环境可改用 CPU 源 |
| `PySide6`（Qt for Python） | GUI 桌面界面 | **LGPL-3.0 / GPL-3.0 双许可**（以官方为准） | 动态链接使用；再分发时保留 LGPL 声明与替换库的权利 |
| `opencv-python` | 图像读写、透视变换、CLAHE、去噪等 | **Apache-2.0**（部分构建含 MIT 组件） | 以官方 wheel 的许可为准 |
| `numpy` | 数值计算 | **BSD-3-Clause** | |
| `pandas` | 实验汇总与结果表导出（若实验脚本使用） | **BSD-3-Clause** | |
| `matplotlib` | 报告插图与实验图 | **PSF-based / BSD 兼容**（Matplotlib license） | 仅开发/报告阶段使用，不随推理产物分发 |
| `Pillow` | 图像读取与 GUI 图标/缩略图 | **HPND**（Historical Permission Notice and Disclaimer） | |
| `python-docx` | 报告 DOCX 构建 | **MIT** | 仅文档构建使用 |
| `openpyxl` | 读取/生成 `数据集清单.xlsx` 与 Excel 结果 | **MIT** | |
| `pytest` | 单元测试 | **MIT** | 仅开发测试使用 |
| `onnx` / `onnxruntime` | 可选导出/推理加速（若启用） | **Apache-2.0 / MIT** | 本项目默认路径**不使用**；仅在 `requirements.txt` 中列出可选安装 |
| `PyYAML` / `tqdm` / `requests` 等 | ultralytics 传递依赖 | MIT / MPL-2.0 / Apache-2.0 等 | 以 `pip freeze` 与各包元数据为准 |
| `lxml` 等 | python-docx 传递依赖 | BSD-3-Clause | |

> 说明：GPU 版 PyTorch 的安装源（`--index-url https://download.pytorch.org/whl/cu128`）与 CUDA 运行时许可（NVIDIA CUDA Toolkit EULA）由用户环境自行遵守；本项目不打包 CUDA 运行时。

---

## 4. 字体与文档素材

| 素材 | 用途 | 许可/来源 |
|---|---|---|
| 宋体（SimSun）、微软雅黑（Microsoft YaHei） | DOCX 正文与标题字体 | Windows 系统自带字体，**不随仓库分发字体文件**；仅在生成的 DOCX 中引用字体名 |
| Consolas | 代码块字体 | Windows 系统自带字体 |
| MATLAB/Matplotlib 默认字体回退（DejaVu Sans 等） | 实验图坐标轴中文回退 | 若未安装微软雅黑/黑体，matplotlib 中文可能缺字；本项目脚本 `scripts/make_report_figures.py` 与实验绘图脚本均显式优先 `Microsoft YaHei` / `SimHei` |
| 系统/仓库自带图标 | GUI 使用 Qt 标准图标或代码绘制，无第三方图标素材 | — |

---

## 5. 本项目代码许可建议

| 范围 | 建议 |
|---|---|
| 本项目自主开发代码（`src/` 推理流水线、`gui/`、`run.py`、`scripts/`、`tests/`、`docs/`） | 建议以 **MIT License** 发布（与原仓库 `LICENSE` 声明的 MIT 保持一致），并在 `LICENSE` 中补充项目名与年份；**但须注意**：`src/detector.py` 通过 `ultralytics` 加载 AGPL-3.0 权重、仓库分发/引用两份第三方权重时，整体分发物可能受 AGPL-3.0 约束（见 §6）。 |
| 两份第三方权重（`inference/weights/*.pt`） | **不属于本项目原创**：YOLO 权重受 Ultralytics AGPL-3.0 约束；LPRNet 权重按上游仓库 MIT 声明推断。**建议不将权重纳入本项目 MIT 许可范围**，在 `NOTICE`/`THIRD_PARTY_LICENSES.md` 中单独列明；公开仓库时可为权重单独声明来源与许可，或改为「用户自行获取」。 |
| 数据集图片（`dataset/` 下 400 张图） | **不纳入代码许可**；按 §2 各来源许可使用，公开仓库时建议仅保留 `manifest.csv` 与下载/准备脚本，或明确标注各子集来源与许可。 |
| 实验产物（`results/`）与报告（`docs/`） | 建议与代码同许可（MIT）或注明「仅用于课程实践」；报告引用的数据图与截图来自本项目运行结果，可随报告分发。 |

---

## 6. 合规注意事项（Checklist）

1. **许可张力**：根目录 `LICENSE` 为 MIT（`Copyright (c) 2025`，无作者名），但 YOLO 权重内嵌 `AGPL-3.0` 且 `ultralytics` 为 AGPL-3.0。**对外分发/商用前**必须以 Ultralytics 官方许可为准，或取得商业许可；不要仅凭根 MIT 声明将权重按 MIT 再分发。
2. **上游来源未核验**：README 自述的上游仓库 `Auroral0810/yolov11-LPRnet` 未联网核验；若需引用，请补充其当前 URL、commit 与 `LICENSE` 原文。
3. **数据许可**：DAWN（CC BY-NC-SA 4.0）**禁止商业使用**；Macau（CC BY 4.0）需署名；CCPD 官方为学术用途；香港视频（CC0）与 AMVD（CC0）无署名要求但仍建议注明来源。公开发布数据子集前逐项核对。
4. **人工辨读真值**：港澳/外国样本文本为人工辨读，存在误读风险；对外报告须标注「人工辨读、不计入大陆准确率、不作全场景准确率」。
5. **AGPL 网络服务条款**：若将本系统包装为在线服务并允许外部访问，需评估是否构成 AGPL 意义上的「向公众提供修改版」；课程演示建议仅在本地运行。
6. **依赖许可**：`PySide6` 为 LGPL-3.0/GPL-3.0 双许可；以动态链接方式使用并保留声明，避免静态链接与闭源分发冲突；`opencv-python` 以 Apache-2.0 为主，部分构建含 MIT/BSD 组件。
7. **字体**：DOCX 仅引用 Windows 自带字体名，不嵌入字体文件；跨平台打开可能替换为近似字体。
8. **论文/报告引用**：引用 Ultralytics YOLO、LPRNet 论文、CCPD 论文（Xu et al., 2018）及 DAWN/AMVD 等数据集时，请按学术规范在 `docs/technical_report.md` 参考文献中列出出处。
9. **不虚构许可**：本文件对未核验条目已标注「未核验/以官方为准」；请勿在对外材料中将其表述为已取得授权。

---

## 7. 相关文档

- `README.md`：项目简介、运行方式、交付清单、已知限制。
- `docs/repository_analysis.md` §10：仓库许可、权重来源与限制的实测证据。
- `docs/dataset_analysis.md` §1、§4：数据来源、配额、许可与真值等级。
- `docs/technical_report.md`：第 3 章（系统组成与开源/自主边界）、第 9 章（实验口径与局限）、第 10 章（合规与未来工作）。
- `requirements.txt`：实际安装版本与来源命令。

---

*文档版本：2026-12-22；维护：report-dev（技术报告与交付文档）；许可信息如有更新，以官方页面与本文件修订记录为准。*
