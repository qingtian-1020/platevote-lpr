# 原仓库 `yolov11-lprnet-ccpd` 深度分析

> 分析对象：`yolov11-lprnet-ccpd/`（只读，未修改任何文件）。
> 分析时间：2026-12-22。方法：逐文件静态阅读；AST 比对字符集；`.pt` 归档与 `data.pkl` 的无 torch 内省（系统 Python 3.8 的 `zipfile`/`pickletools`/自定义 Unpickler，脚本存于 `docs/repo_notes/`）；PowerShell `Get-FileHash` 计算 SHA256；JPEG 尺寸与标签坐标互验。
> **未执行**任何 `torch` 权重加载或推理；凡涉及运行结果、精度、报错行为的判断均标注「未实测/未验证」，由本项目的 pipeline 实测确认。
> 路径约定：除特别注明外，路径相对仓库根 `yolov11-lprnet-ccpd/`；`:行号` 为 1-based 行号，多行用 `-`。

## 0. 关键结论速览

1. 仓库是 **两阶段中文车牌识别** 示例：YOLOv11-pose（检测框 + 4 角点）→ 透视矫正/固定增强 → LPRNet（CTC 序列识别）。核心可运行入口只有一个 464 行的脚本 `inference/plate_recognition_pipeline_demo.py`，**没有** CLI、批处理、GUI、配置系统与测试。
2. 预训练权重实际位于 `inference/weights/`（YOLO 19,752,904 B；LPRNet 4,106,181 B），但 demo 默认路径指向 `inference/` 根目录（`inference/plate_recognition_pipeline_demo.py:40-42`），**默认参数必然找不到权重**；README 的“`cd inference` 后直接运行”说明与代码不一致（`README.md:121-126`）。
3. 字符集 **65 字符 + 1 blank = 66 类**，顺序为 **10 数字 → 24 字母（无 I、O，含 Q）→ 31 省简称**；`LPRnet/datasets/CCPD_LPRNet/characters_list.txt`、demo 的 `CHARS`（`inference/plate_recognition_pipeline_demo.py:24-35`）与本项目 `src/config.py` 三者**逐位一致**（AST 比对 65/65，0 处错位）；blank 索引 = **65**；与权重 `container.0.weight` 输出通道 66 互证。
4. 权重与仓库模型定义存在 **state_dict 键名不一致**：`LPRnet.pt` 的键为 `_orig_mod.container.0.weight/bias`（训练时是 `nn.Sequential(nn.Conv2d)`），而 `LPRnet/src/model.py:81` 是裸 `nn.Conv2d`（`container.weight/bias`）。`test.py`/`train.py` 的“同名同形过滤 + 静默跳过”会丢掉最后一层而不报错。demo 的 Sequential 结构才与权重匹配。
5. 权重内嵌元数据与 README 指标 **不一致**：`LPRnet.pt` 内 `epoch=105, val_acc=0.9393`，README 自述 `best_val_acc=0.9537, total_epochs=126`；`yolov11-pose.pt` 内 `mAP50(B)=0.99408 / mAP50-50:95=0.78325`，README 表为 `0.99424 / 0.78494`。两者大概率不是同一次训练/同一权重，**指标只能当“原仓库自述”**，不能当本项目结果。
6. **能力边界（严格）**：7 位中国大陆普通车牌（以蓝牌为主）在训练域内，可支持；8 位新能源绿牌结构上可表示（字符集含 D/F、解析支持 8 位、T=23），但训练集是否含 CCPD-Green **未验证**；香港、澳门、外国车牌与 使/领/警/学/挂 等特殊车牌**不支持**——字符集无港澳台/特殊汉字、无 `-`、无 I/O，训练域仅 CCPD 中国大陆车牌，且解码无格式/长度校验。
7. 训练/推理预处理存在不一致：训练 `data_loader.py:61` 把 BGR 转 **RGB**，demo `preprocess_for_lprnet`（`:186-191`）直接喂 **BGR**；是否影响精度需 lead 用两种通道顺序实测（权重实际训练时的 data_loader 版本未验证）。
8. demo 的主要缺陷包括：默认权重路径错、`output_dir=None` 时必崩（`:441`→`:285`）、每次调用重复加载模型、忽略检测置信度与多牌排序、无置信度/质量评估、`sort_corners` 启发式局限、无异常/中文路径处理、`weights_only=False`、硬编码字符集/类别、静默丢权重、固定增强不区分图像质量、`max_len=8` 声明但未约束解码。
9. 原 demo 的“多车牌”只是循环遍历全部检测，**没有**置信度过滤、最佳牌选择或 NMS 参数控制；保存的 `cropped_` 与 `rectified_` 编号还可能错位。
10. 仓库自带 MIT `LICENSE`（`Copyright (c) 2025`，无作者名），README 自述上游 `Auroral0810/yolov11-LPRnet`；但 YOLO 权重内嵌 `AGPL-3.0`（Ultralytics 8.4.14）许可串，**许可存在张力，需以官方为准**（本报告不作法律结论）。

---

## 1. 项目概述与整体目录结构

### 1.1 概述

- 任务：两阶段中文车牌识别。阶段一 `yolov11-pose` 用 YOLOv11-Pose 检测 1 类 `license_plate` 并回归 4 个角点；阶段二 `LPRnet` 对透视矫正后的 94×24 车牌图做 CTC 字符序列识别。
- 数据：CCPD（ECCV 2018，`README.md:9`），标注编码在文件名中；仓库只带 **3 组示例**（YOLO 原图 3 张 + LPRNet 94×24 裁剪 3 张 + 标签），**不含**完整训练集。
- 训练与推理的资产已打包：两个 `.pt` 权重 + 推理 demo；训练脚本（YOLO、LPRNet 及数据转换/校验/可视化）齐全，但依赖外部数据集与预训练 `yolo11s-pose.pt`（仓库未附带）。
- 代码规模：12 个 `.py`（约 2,400 行）、4 个 `.md`、2 个 `.yaml`、2 个权重；无 `.git` 目录（无法核对上游 diff/提交历史，未验证）。

### 1.2 目录树（实测文件与大小）

```
yolov11-lprnet-ccpd/
├── README.md                          # 5,268 B  总说明/指标/上游
├── CONTRIBUTING.md                    # 2,622 B  贡献指南（含过时引用）
├── LICENSE                            # 1,056 B  MIT License
├── requirements.txt                   # 332 B    统一依赖（无 PySide6）
├── .gitignore                         # 743 B    权重白名单、输出忽略
├── inference/
│   ├── plate_recognition_pipeline_demo.py   # 18,860 B / 464 行，唯一端到端入口
│   └── weights/
│       ├── yolov11-pose.pt            # 19,752,904 B  检测+关键点权重
│       └── LPRnet.pt                  # 4,106,181 B   识别权重
├── yolov11-pose/                      # 阶段一：检测
│   ├── README.md                      # 5,128 B
│   ├── configs/data.yaml              # 422 B    数据集/关键点/flip 配置
│   ├── src/train.py                   # 4,367 B  YOLO 训练入口
│   ├── src/utils/
│   │   ├── ccpd2pose.py               # 5,343 B  CCPD 文件名 → YOLO-Pose 标签
│   │   ├── data_check.py              # 7,014 B  图片/标签一致性、MD5 去重
│   │   ├── visualize_labels.py        # 7,459 B  标签/矫正可视化
│   │   └── output/                    # 示例输出（2 张 jpg：408,516 B / 50,214 B）
│   └── datasets/CCPD/{train,val,test}/{images,labels}/   # 各 1 张示例+标签（720×1160）
└── LPRnet/                            # 阶段二：识别
    ├── README.md                      # 5,268 B
    ├── configs/train.yaml             # 225 B    路径/字符集配置（仅 data 段）
    ├── src/{model,train,test}.py      # 3,809 / 11,379 / 7,675 B
    ├── src/utils/{data_loader,decoder,generate_labels,preprocess_ccpd}.py
    └── datasets/CCPD_LPRNet/
        ├── characters_list.txt        # 192 B / 65 字符
        ├── images/{train,val,test}/   # 各 1 张 94×24 示例 jpg（2,860–3,201 B）
        └── labels/{train,val,test}/   # 各 1 个车牌号文本
```

### 1.3 文件性质分类

| 类别 | 内容 | 说明 |
|---|---|---|
| 原始代码/配置 | 12 个 `.py`、`configs/data.yaml`、`configs/train.yaml`、`requirements.txt` | 可读、可复用；部分脚本默认路径为占位符或作者机器路径（`/root/autodl-tmp/...`） |
| 文档 | 根 `README.md`、`LPRnet/README.md`、`yolov11-pose/README.md`、`CONTRIBUTING.md`、`LICENSE`、`.gitignore` | 文档与代码存在多处不一致（见 §7、§10） |
| 预训练权重 | `inference/weights/yolov11-pose.pt`、`LPRnet.pt` | 训练产物改名副本（归档前缀 `best/`，见 §3）；`.gitignore` 白名单纳入版本管理 |
| 示例数据 | `yolov11-pose/datasets/CCPD/...` 3 图 + 3 标签；`LPRnet/datasets/CCPD_LPRNet/...` 3 图 + 3 标签 + 字符集 | 只是同源 3 个样本；**不是** 80k/10k/20k 训练集 |
| 示例输出 | `yolov11-pose/src/utils/output/original_with_points.jpg`、`rectified_000.jpg` | 由 `visualize_labels.py` 生成的演示图（特征点+矫正结果），非模型推理产物 |
| 缺失但文档提到 | `yolov11-pose/weights/yolo11s-pose.pt`（预训练）、`LPRnet/weights/best.pt`（训练产物）、`runs/`、完整 CCPD | 仓库未附带；训练/复现需自行准备 |

---

## 2. 各重要文件作用

### 2.1 `inference/plate_recognition_pipeline_demo.py`（464 行，逐函数）

模块常量：`CHARS` 65 字符、`NUM_CLASSES=66`、`BLANK_IDX=65`（`:24-35`）；`CODE_ROOT`、`YOLO_MODEL_PATH`、`LPR_MODEL_PATH`（`:40-42`）；`RECTIFY_W, RECTIFY_H = 440, 140`、`UPSCALE=3`（`:45-46`）；`LPR_INPUT_SIZE=(94, 24)`（`:49`）。

| 函数/类 | 行号 | 签名 | 关键逻辑 |
|---|---|---|---|
| `SmallBasicBlock` | 56–73 | `__init__(ch_in, ch_out)`；`forward(x)` | 1×1 → 3×1 → 1×3 → 1×1 残差块，`mid=ch_out//4`，`shortcut` 为 1×1 卷积或 Identity（`:60-70`） |
| `LPRNet` | 76–131 | `__init__(class_num=NUM_CLASSES, dropout_rate=0.25)`；`forward(x)` | backbone 22 层（4 路分支 2/6/10/22，`:121`）；`F.adaptive_avg_pool2d(f,(1,23))` 后拼接（`:129`）；`container` 为 `nn.Sequential(nn.Conv2d(642, class_num, 1))`（`:115-118`，**注释明确要求保持 `container.0.*` 键名**）；输出 `(B, 23, class_num)`（`:130-131`） |
| `sort_corners` | 138–144 | `(pts: np.ndarray) -> np.ndarray` | `pts.reshape(4,2)`；按 y 升序取前 2 为上边、后 2 为下边；上边按 x 得 TL/TR，下边按 x 得 BL/BR；返回 `[tl, tr, br, bl]` |
| `enhance_plate` | 147–156 | `(img: np.ndarray) -> np.ndarray` | `fastNlMeansDenoisingColored(h=6,hColor=6,7,21)` → BGR2LAB → CLAHE(`clipLimit=2.0, tile 4×4`) 作用于 L → LAB2BGR → 高斯模糊 `sigmaX=1.5` → `addWeighted(1.6, -0.6)` 非锐化 |
| `rectify_plate` | 159–183 | `(image, src_pts, target_w=440, target_h=140, upscale=3, enhance=True) -> np.ndarray` | `sort_corners` → 整图 LANCZOS4 放大 3× → 角点 ×3 → `dst=[[0,0],[tw-1,0],[tw-1,th-1],[0,th-1]]`（`tw,th=1320,420`）→ `getPerspectiveTransform` + `warpPerspective(INTER_LANCZOS4, BORDER_REPLICATE)` → 可选 `enhance_plate` → `INTER_AREA` 缩回 440×140 |
| `preprocess_for_lprnet` | 186–191 | `(img, input_size=(94,24)) -> torch.Tensor` | `cv2.resize` → `/255.0` → `transpose(2,0,1)` → `unsqueeze(0)`；**未做 BGR→RGB**，注释即写“BGR 图像” |
| `load_yolo` | 198–199 | `(model_path: str) -> YOLO` | `YOLO(model_path)`，无 task/device 参数 |
| `load_lprnet` | 202–215 | `(model_path: str, device: torch.device) -> LPRNet` | `LPRNet(66).to(device).eval()`；`torch.load(..., weights_only=False)`（`:206`）；`ckpt.get("state_dict", ckpt.get("model", ckpt))`；去 `_orig_mod.` 前缀；仅保留同名同形键（`:211-213`）；`load_state_dict(..., strict=False)`（`:214`） |
| `detect_plate` | 222–224 | `(yolo, image) -> results[0]` | 直接 `yolo(image)[0]` |
| `decode_ctc` | 227–235 | `(logits: torch.Tensor) -> str` | `argmax(dim=-1)`；相邻去重且跳过 `BLANK_IDX`；`CHARS[idx]` 拼接 |
| `recognize_plate` | 238–244 | `(lprnet, plate_img, device) -> str` | 预处理 → 送入模型 → `torch.no_grad()` → `logits[0]`（23×66）→ `decode_ctc` |
| `save_pipeline_images` | 251–367 | `(image, results, records, output_dir: str, prefix="", quality=95) -> dict[str, list[str]]` | `os.makedirs(output_dir)`（`:285`）；保存 `original.jpg`、`yolo_annotated.jpg`（框+四边形+TL/TR/BR/BL）、`cropped_{i:02d}.jpg`（关键点 min/max ±10 px）、`rectified_{i:02d}.jpg`（来自 `records`） |
| `run_pipeline` | 373–442 | `(image_path, yolo_path=YOLO_MODEL_PATH, lpr_path=LPR_MODEL_PATH, output_dir=None) -> list[dict]` | 选设备 → 加载两模型 → `cv2.imread` → 检测 → 无 keypoints 返回 `[]`（`:408-410`）→ 遍历 `results.keypoints.xy` → `rectify_plate` → 可选存 `plate_{i:03d}.jpg`（quality=100）→ `recognize_plate` → 记录 `{plate_text, rectified_img, saved_path}` → **无条件** `save_pipeline_images(...)`（`:441`）→ 返回 records |
| `__main__` | 449–464 | — | `IMAGE_PATH="path/to/image.jpg"`、`OUTPUT_DIR="path/to/output_dir"` 占位符；无 argparse |

关键代码摘录（`inference/plate_recognition_pipeline_demo.py`）：

```python
# :138-144  sort_corners：仅按 y 分上下、按 x 分左右
top, bottom = pts[np.argsort(pts[:, 1])][:2], pts[np.argsort(pts[:, 1])][2:]
tl, tr = top[np.argsort(top[:, 0])]
bl, br = bottom[np.argsort(bottom[:, 0])]
return np.float32([tl, tr, br, bl])

# :227-235  decode_ctc：贪心、无置信度、无长度约束
pred = logits.argmax(dim=-1).cpu().numpy()
for idx in pred:
    if idx != last and idx != BLANK_IDX:
        text.append(CHARS[idx])
    last = idx

# :373-376  run_pipeline 默认参数使用错误路径；output_dir 默认 None
def run_pipeline(image_path: str,
                 yolo_path: str = YOLO_MODEL_PATH,
                 lpr_path: str  = LPR_MODEL_PATH,
                 output_dir: str | None = None) -> list[dict]:
```

### 2.2 `yolov11-pose/`（检测阶段）

| 文件 | 行号 | 作用与关键逻辑 |
|---|---|---|
| `yolov11-pose/src/train.py` | 15–31 默认值；77–169 `train()` | 默认 `DEFAULT_DATA="configs/data.yaml"`、`DEFAULT_PRETRAINED="weights/yolo11s-pose.pt"`、`epochs=30`、`imgsz=640`、`batch=64`、`fraction=0.7`、`lr0=0.003`、`lrf=0.01`、`warmup=3.0`、`wd=0.0005`、`patience=5`、`workers=8`；`YOLO(str(pretrained), task="pose")`（`:98`）；`model.train(task="pose", data=..., epochs=..., imgsz=..., batch=..., fraction=..., optimizer="AdamW", ...)`（`:101-130`）；损失权重 `POSE_WEIGHT=12.0 / BOX_WEIGHT=7.5 / CLS_WEIGHT=0.5 / DFL_WEIGHT=1.5` |
| `yolov11-pose/configs/data.yaml` | 1–12 | `path` 占位符；`train/val/test` 指向 `datasets/CCPD/{split}/images`；`names: {0: license_plate}`；`kpt_shape: [4, 3]`（4 关键点 × (x,y,visibility)）；`flip_idx: [1, 0, 3, 2]`（水平翻转映射，顺序 TL,TR,BR,BL） |
| `yolov11-pose/src/utils/ccpd2pose.py` | 23–46 解析；48–54 排序；56–78 归一化；80–110 写标签 | 按 `-` 切分：`parts[2]="x1&y1_x2&y2"` 为 bbox，`parts[3]="x1&y1_..._x4&y4"` 为四点；`sort_corners` 同 demo 的 y/x 启发式；bbox→`(cx,cy,w,h)/W,H`，关键点→`x/W,y/H`；标签行：`0 cx cy w h x1 y1 2.0 x2 y2 2.0 x3 y3 2.0 x4 y4 2.0`（类别 0，可见度 2.0）；默认清空 labels 目录（`--keep-existing` 保留）；不校验越界/退化点 |
| `yolov11-pose/src/utils/data_check.py` | 16–24、37–76、78–112、114–141、144–162 | 统计 images↔labels 一一对应并写 `missing_labels.txt` / `missing_images.txt`；MD5 去重（重复图及同名标签一并删除）；按 `missing_labels.txt` 删除无标签图；`--check-only`/`--remove-only` 等模式 |
| `yolov11-pose/src/utils/visualize_labels.py` | 14–18、49–60、62–88、90–104、106–162 | 读 label 首行 `values[5:]` 每 3 个取 `(x,y)` 且 `vis>0`；`sort_corners`；`rectify_plate`（440×140、3×、增强同 demo）；画框/角点/四边形并保存 `original_with_points.jpg`、`rectified_{idx:03d}.jpg`（`output/` 下两张示例即此脚本产物） |

示例标签（实测 `yolov11-pose/datasets/CCPD/test/labels/0254310344828-90_81-139&501_467&581-490&599_131&591_135&489_494&497-0_0_12_1_30_30_33-145-155.txt`）：

```
0.000000 0.420833 0.466379 0.455556 0.068966 0.187500 0.421552 2.000000 0.686111 0.428448 2.000000 0.680556 0.516379 2.000000 0.181944 0.509483 2.000000
```

### 2.3 `LPRnet/`（识别阶段）

| 文件 | 行号 | 作用与关键逻辑 |
|---|---|---|
| `LPRnet/src/model.py` | 14–19、43–94、97–110 | `DEFAULT_CLASS_NUM=66`、`DEFAULT_DROPOUT=0.25`、`DEFAULT_LPR_MAX_LEN=8`；`FEATURE_INDICES=(2,6,10,22)`；backbone 同 demo；`self.container = nn.Conv2d(64+128+384+class_num, class_num, kernel_size=1)`（`:81`，**与权重键名不一致**）；`lpr_max_len`/`phase` 仅存参数，**forward 未使用**；输出 `(B,23,C)` |
| `LPRnet/src/train.py` | 31–32、35–54、87–102、105–287 | `CTCLoss(blank=blank_idx, zero_infinity=True)`（`:162`）；`AdamW(fused=True)`（`:163-168`，需 CUDA）；`OneCycleLR`（`:169-178`）；`GradScaler("cuda")` 与 `autocast("cuda")`（`:179,205,240`，实际需 CUDA）；训练用贪心解码统计 train_acc，验证用 **beam search（宽度 10）**（`:119-120,242`）；`torch.compile` 可选（`:141-145`）；`best.pt` 同时写 `weights/best.pt`（含 optimizer，`:264-267`）与 `runs/run_*/best.pt`（仅 epoch/model/val_acc，`:268`）；早停、`metrics.csv`、`summary.json` |
| `LPRnet/src/test.py` | 20–26、29–36、39–56、59–173、176–207 | 默认 `DEFAULT_DATA_ROOT="/root/autodl-tmp/license_plate_lprnet/datasets/CCPD_LPRNet"`（作者机器路径）；`_load_weights`：`torch.load`（`:44`）→ 去 `_orig_mod.` → 同名同形过滤 → `model_state.update(filtered)` → `load_state_dict(model_state)`（strict 默认 True，但未匹配层保留模型自身初始化，**静默**）；`char_accuracy` 为逐字符位置比较（`:29-36`）；整牌准确率 `p == t`（`:120-121`）；按真值长度分组统计（`:124-130`）；写 `summary.json`/`details.csv`；解码为 **greedy**（`:94`） |
| `LPRnet/configs/train.yaml` | 1–8 | 只有 `data.root`（占位符）、`chars_file`、三个 split 名；**训练脚本并未读取该 yaml**（`train.py` 用 argparse 默认值/命令行），仅作说明性配置 |
| `LPRnet/src/utils/data_loader.py` | 20、25–97、100–118、121–138 | `IMAGE_SHAPE=(3,24,94)`；读 `characters_list.txt`（空格分隔）建 `char2idx`，`blank_idx=len(chars)`（`:45-48`）；`cv2.imread` 后 **BGR→RGB**（`:61`）；train：ColorJitter(brightness 0.3/contrast 0.3/saturation 0.2/hue 0.05) + 30% 概率高斯模糊(radius 1) + `to_tensor`（`:63-74`）；val/test：RGB 转 CHW `/255`（`:75-76`）；坏图/坏标签静默回退为全零图 / `[0]`（`:77-95`）；`drop_last=True`（`:137`） |
| `LPRnet/src/utils/decoder.py` | 18–111、114–127 | `CTCDecoder`：`greedy` 与 prefix `beam search`（`beam_width=10`）；greedy 逻辑与 demo 的 `decode_ctc` 等价（log_softmax 的 argmax = logits 的 argmax）；`decode_labels` 还原 packed 标签 |
| `LPRnet/src/utils/preprocess_ccpd.py` | 23–38、41–53、56–121、164–217 | 从 YOLO-Pose 标签读 4 个可见点（**不再 `sort_corners`**，直接依赖标签 TL,TR,BR,BL 顺序）；整图放大 3×；warp 目标 `tw=94×3=282, th=24×3=72`；`enhance_plate`（与 demo 参数相同）→ `INTER_AREA` 缩到 **94×24**；`DEFAULT_MAX_TRAIN=80000 / VAL=10000 / TEST=20000`；按 split 随机抽样（`random.shuffle` + 截断，支持 `--seed`）；生成可视化 |
| `LPRnet/src/utils/generate_labels.py` | 27–37、40–71、74–80、116–193 | `PROVINCE_CHARS`（31，CCPD 编码顺序）+ `ALPHABET_CHARS`（34：A–Z 去 I/O + 0–9）；`parse_plate_from_filename`：从后向前找由 `_` 分隔且 **长度 7 或 8、全为数字** 的段，`province=PROVINCE_CHARS[code[0]]`，其余查 `ALPHABET_CHARS` → 字符串（因此**解析层面支持 8 位**，但是否有 8 位样本取决于数据）；`write_characters_list`：`sorted(set(PROVINCE+ALPHABET))` 写空格分隔文件（得到 65 字符，即按 Unicode 排序：数字→字母→省简称）；解析失败图片可自动删除；默认根路径为 `/root/autodl-tmp/...` |

示例标签（实测）：`train` = `皖AAQ720`，`val` = `皖AV518S`，`test` = `皖ANB669`（全部 7 位、省简称开头、无 8 位/绿牌样本）。

### 2.4 README / requirements / CONTRIBUTING

- 根 `README.md`：项目简介（`:1-3`）、CCPD 与子集说明（`:9-15`，提到 CCPD-Base、CCPD-DB/Blur/FN/Rotate/Tilt/Challenge、CCPD-Green）、结构（`:36-62`）、环境与训练命令（`:79-117`）、Pipeline 使用（`:119-130`）、指标表（`:134-157`）、许可（`:173-175`）。
- `requirements.txt`：`torch>=2.0.0`、`torchvision>=0.15.0`、`ultralytics>=8.0.0`、`opencv-python>=4.8.0`、`numpy>=1.24.0`、`Pillow>=10.0.0`、`pyyaml>=6.0`、`matplotlib>=3.7.0`、`tqdm>=4.66.0`；**无 PySide6、pytest 等**（本项目自行追加）。
- `CONTRIBUTING.md`：建议 Python 3.8+（`:47`）与 `pip install -r LPRnet/requirements.txt` / `yolov11-pose/requirements.txt`（`:54-55`，**这两个文件不存在**）；记录 Ultralytics 8.4.14（`:61`）；提到 `plate_recognition_pipeline.py`（`:89`，实际文件名为 `plate_recognition_pipeline_demo.py`）。
- `LPRnet/README.md`：自述“支持 7 位普通车牌与 8 位新能源绿牌”（`:5`）；训练数据来自 YOLO-Pose 阶段 CCPD（`:11`）；预处理/训练/测试命令；`weights/best.pt` 说明（`:148`）。
- `yolov11-pose/README.md`：CCPD 简介、数据组织、`ccpd2pose`/`data_check` 命令、训练与输出说明；提到 `weights/yolo11s-pose.pt` 需自行放入（仓库未带）。

---

## 3. 预训练权重

### 3.1 文件、大小、SHA256（PowerShell `Get-FileHash -Algorithm SHA256`）

| 文件 | 大小 | SHA256 | zip 归档特征 |
|---|---|---|---|
| `inference/weights/yolov11-pose.pt` | 19,752,904 B（≈18.84 MiB） | `A56057239F0C294190C2D5ABE83B488A251A65B35AE83F979EA9F25ED1822BA9` | Ultralytics zip，`data.pkl` 内为 PoseModel；归档前缀 `best/`（551 项） |
| `inference/weights/LPRnet.pt` | 4,106,181 B（≈3.92 MiB） | `6FA7461ECF297D48FD12DB3A4C3A108CA7D6B7177A9D4BAC81D884887F95DDCA` | 普通 torch zip，归档前缀 `best/`（72 项，66 个张量）；顶层键 `epoch/model/val_acc` |

> 说明：两文件均为 **zip 重命名**，均带 `best/` 目录前缀，符合由训练产出的 `best.pt` 改名复制的特征；权重来源/训练日志不在仓库内，**未验证**。

### 3.2 内嵌元数据（无 torch 内省，`docs/repo_notes/unpickle_ckpt.py` 等）

**`yolov11-pose.pt`**（`data.pkl` 顶层）：

- `ultralytics 8.4.14`，`date 2026-02-22T01:41:22`，`license "AGPL-3.0 (https://ultralytics.com/license)"`，`model.yaml=yolo11s-pose.yaml`，`task=pose`；
- `nc=1`，`names={0: 'license_plate'}`，`kpt_shape=[4, 3]`；
- `train_args`：`epochs=60`、`patience=30`、`batch=64`、`imgsz=640`、`fraction=0.6`、`optimizer=AdamW`、`lr0=0.003`、`lrf=0.01`、`warmup_epochs=3.0`、`weight_decay=0.0005`、`pose=12.0`、`box=7.5`、`cls=0.5`、`dfl=1.5`、`seed=0`、`deterministic=True`、`close_mosaic=10`、`save_period=10`、`cos_lr=True`、`amp=True`；`project=/root/autodl-tmp/license_plate/runs/pose`、`name=license_plate_pose`、`data=/root/autodl-tmp/license_plate/configs/data.yaml`、预训练 `/root/autodl-tmp/license_plate/weights/yolo11s-pose.pt`；
- 内嵌 `train_metrics`：`precision(B)=0.99426`、`recall(B)=0.9897`、`mAP50(B)=0.99408`、`mAP50-95(B)=0.78325`、`precision(P)=0.98986`、`recall(P)=0.98613`、`mAP50(P)=0.9919`、`mAP50-95(P)=0.98052`；`val/box_loss=0.98064`、`val/pose_loss=0.15321`、`val/kobj_loss=0.00138`、`val/cls_loss=0.30221`、`val/dfl_loss=1.14141`、`fitness=1.76377`、`train_results` 共 60 个 epoch；
- **与 README 不一致**：README（`:138-147`）列的是另一次运行/另一权重的指标（precision(B)=0.99581、recall(B)=0.99101、mAP50(B)=0.99424、mAP50-95(B)=0.78494、precision(P)=0.99007、recall(P)=0.98753、mAP50(P)=0.99224、mAP50-95(P)=0.98149）。训练脚本默认值（30 epoch / fraction 0.7 / patience 5）也与权重 `train_args`（60 / 0.6 / 30）不同。

**`LPRnet.pt`**（stub Unpickler 还原）：

- 顶层 `{'epoch': 105, 'model': OrderedDict, 'val_acc': 0.9393446180555556}`——**无 optimizer**，字段与 `LPRnet/src/train.py:268` 写的 `runs/run_*/best.pt` 完全一致（而 `weights/best.pt` 含 optimizer，`:264-267`）；因此它更可能来自 `run_*/best.pt` 而非 README 指示的 `weights/best.pt`；
- `state_dict` 66 项，全部带 `_orig_mod.` 前缀（`torch.compile` 产物）；`backbone.0.weight=(64,3,3,3)`、`backbone.20.weight=(66,384,3,1)`、**`container.0.weight=(66,642,1,1)`、`container.0.bias=(66,)`**；`642=64+128+384+66`；
- **与 README 不一致**：README（`:153-156`）自述 `best_val_acc=0.9537`、`total_epochs=126`、`epochs=150/batch=1024/lr=0.009/dropout=0.5/patience=20`；若权重来自该次训练，`epoch=105` 的 `val_acc` 应为 0.9537，实际为 0.9393 → 权重与 README 指标大概率非同一运行。**以哪个为准需实测；报告引用时只能写“原仓库自述 95.37%（CCPD val）”。**

### 3.3 代码硬编码路径 vs 实际位置

| 位置 | 代码/文档写法 | 实际 | 影响 |
|---|---|---|---|
| `inference/plate_recognition_pipeline_demo.py:40-42` | `YOLO_MODEL_PATH=inference/yolov11-pose.pt`；`LPR_MODEL_PATH=inference/LPRnet.pt` | `inference/weights/*.pt` | 默认参数 `run_pipeline(image)` 会在 `load_yolo` 处失败（`YOLO` 找不到权重；是否尝试联网下载未实测）；README `:121-126` 声称 `cd inference` 后可直接运行，实际不行 |
| `README.md:106`、`:117` | 训练后将 `best.pt` 复制到 `inference/weights/...` | 已提供且位置正确 | 说明权重已放对，但 demo 代码未同步改路径 |
| `LPRnet/src/model.py:81` | `container=nn.Conv2d(...)` → 键 `container.weight/bias` | 权重键 `container.0.weight/bias` | 用 `LPRnet/src/test.py` 加载该权重时容器层被静默跳过（静态推断；见 §7 B19） |
| `LPRnet/src/test.py:20` / `generate_labels.py:20-21` | `/root/autodl-tmp/license_plate_lprnet/...` 作者机器路径 | 本工作区不存在 | 直接运行 `test.py`/`generate_labels.py` 默认参数会找不到数据；需显式传 `--data-root` 等 |
| `.gitignore` 白名单 | 含 `weights/inference/weights/...` 等路径 | 实际为 `inference/weights/` | 陈旧路径，无功能影响；实际 `inference/weights/*.pt` 已被白名单纳入 |
| `CONTRIBUTING.md:54-55`、`:89` | 引用不存在的 `requirements.txt`、`plate_recognition_pipeline.py` | 只有根 `requirements.txt` 与 `..._demo.py` | 文档过时 |

---

## 4. 模型结构

### 4.1 YOLOv11-Pose（检测 + 四角点）

| 项 | 事实 | 依据 |
|---|---|---|
| 骨干/规模 | Ultralytics `yolo11s-pose`（`model.yaml=yolo11s-pose.yaml`）；仓库 README 与文件名写作“YOLOv11-pose”，Ultralytics 官方命名为 `yolo11s-pose` | 权重 `data.pkl`；`yolov11-pose/src/train.py:16` |
| 输入 | 3 通道 RGB；Ultralytics 默认 letterbox 到 `imgsz=640`（demo 未显式传 `imgsz`，用默认值）；实际推理时原图 720×1160 会被缩放后推理，输出坐标映射回原图 | 权重 `train_args.imgsz=640`；`yolo(image)`（demo `:224`）；默认值未实测 |
| 输出 | `results[0].boxes`（xyxy、conf、cls，N 个候选）与 `results[0].keypoints`（`xy` 形状 `(N,4,2)`、`conf` 形状 `(N,4)`）；demo 只用 `keypoints.xy` | demo `:312-333`、`:408-421` |
| 关键点形状 | `kpt_shape: [4, 3]`：4 个关键点，每个 `(x, y, visibility)`；类别数 `nc=1`（`license_plate`） | `yolov11-pose/configs/data.yaml:8-12`；权重 `data.pkl` |
| 关键点顺序 | **TL, TR, BR, BL**（左上、右上、右下、左下）；由 `ccpd2pose.py` 按该顺序写标签；推理时 demo 又用 `sort_corners` 重排一次 | `ccpd2pose.py:48-54,103-109`；`configs/data.yaml:12` 注释 |
| 翻转映射 | `flip_idx: [1, 0, 3, 2]`（水平翻转时 TL↔TR、BR↔BL 对应交换） | `configs/data.yaml:12`；权重顶层未见该键（训练时由 data.yaml 提供，未验证是否写入 ckpt） |
| 损失权重 | `pose=12.0, box=7.5, cls=0.5, dfl=1.5`（训练脚本 `:101-130`） | 权重 `train_args`；README 未列 |
| 单图车牌数 | CCPD 每图 1 块车牌；模型为单类检测器，理论上可输出多检测（NMS 后），demo 循环处理全部 | `README.md:9`；demo `:416` |

关键点语义链：CCPD 文件名第 4 段给出 4 个顶点 → `ccpd2pose.sort_corners` 排成 `[TL,TR,BR,BL]` 并归一化 → 训练；推理时 YOLO 回归 4 点 → demo 再 `sort_corners` → `rectify_plate` 映射到目标矩形四角。**`sort_corners` 是启发式（按 y 分上下），并非几何最优**；大旋转/强透视时可能改变 YOLO 已学到的顺序（见 §7 B6）。

### 4.2 LPRNet（字符序列识别）

| 项 | 事实 | 依据 |
|---|---|---|
| 输入 | `(B, 3, 24, 94)`，值域 `[0,1]`，`/255`，**无均值/方差归一化**；demo 输入 **BGR**，训练代码读入后转 **RGB**（见 §4.3） | `data_loader.py:20,61,76`；demo `:186-191`；`model.py:4` |
| 输出 | logits `(B, 23, 66)`：`T=23` 个时间步、66 类（65 字符 + blank） | demo `:129-131`；权重 `container.0.weight=(66,642,1,1)` |
| 结构 | `SmallBasicBlock` 残差 + 4 路多尺度特征（backbone 第 2/6/10/22 层）；各分支 `adaptive_avg_pool2d((1,23))` → 拼接 642 通道 → 1×1 卷积 → squeeze/permute | `model.py:43-94`；demo `:76-131` |
| 形状推演（输入 94×24） | 分支 0 `64×24×94`；分支 1 `128×24×94`；分支 2 `384×12×47`；分支 3 `66×1×20` → 池化到 `(1,23)` 后拼接 `642×1×23` → `66×1×23` → `(23,66)` | 按 `model.py:56-93` 逐层计算；与权重 `container.0.weight=(66,642,1,1)` 一致 |
| `max_len` | `DEFAULT_LPR_MAX_LEN=8` 仅作构造参数保存，**forward 与 CTC 解码均未使用**；demo 解码可输出 0–23 个字符 | `model.py:16,50,83-94`；`test.py`；demo `:227-235` |
| 训练损失 | `CTCLoss(blank=65, zero_infinity=True)`；`input_lengths=logits.size(1)=23`；`log_probs.permute(1,0,2)` | `train.py:162,206-209` |
| 解码 | 训练/测试/演示均为贪心（去重+去 blank）；训练验证阶段用 beam search 宽度 10；`utils/decoder.py` 另有 prefix beam search 实现 | `train.py:119-120,242`；`test.py:94`；demo `:227-235`；`decoder.py:18-111` |

**字符集（65 字符，逐位核对）**：

- 数字（10）：`0 1 2 3 4 5 6 7 8 9` → 索引 0–9
- 字母（24）：`A B C D E F G H J K L M N P Q R S T U V W X Y Z` → 索引 10–33；**不含 I、O；包含 Q**
- 省简称（31）：`云 京 冀 吉 宁 川 新 晋 桂 沪 津 浙 渝 湘 琼 甘 皖 粤 苏 蒙 西 豫 贵 赣 辽 鄂 闽 陕 青 鲁 黑` → 索引 34–64（按 Unicode 码点升序）
- **blank = 65**，类别数 = 66；`CHARS` 顺序即 `characters_list.txt` 顺序，即 `generate_labels.write_characters_list` 的 `sorted(set(PROVINCE_CHARS + ALPHABET_CHARS))` 结果。

核对结果（`docs/repo_notes/check_chars.py`，AST 提取 demo `CHARS` 与 `src/config.py` 比较）：`characters_list.txt` = demo `CHARS` = 本项目 `src/config.py` 的 `CHARS`，**三者长度均 65、逐位相同（0 处错位）**；`characters_list.txt` 为空格分隔单行（192 B）；`src/config.py` 的 `NUM_CLASSES=66, BLANK_IDX=65` 与权重输出通道 66 相符。`generate_labels` 的 `PROVINCE_CHARS` 顺序（皖、沪、津、…）只是 CCPD 文件名的**编码顺序**，用于解码车牌号；写入字符集时会 `sorted(set(...))`，因此与类别索引顺序一致。

> 扩展提示：类别数由 `container` 输入/输出通道绑定（`(class_num, 64+128+384+class_num, 1, 1)`）。从 66 类扩到 `C` 类时旧 `container.0.weight` 形状 `(66,642,1,1)` 与新结构不兼容，**不能只改字符表复用旧权重**；需重训识别头/模型或按地区分派独立 recognizer。

### 4.3 训练-推理预处理一致性核对

| 环节 | 训练/数据生成 | 推理 demo | 结论 |
|---|---|---|---|
| 颜色通道 | `data_loader.py:61` BGR→RGB（train 用 PIL/`to_tensor`；val 用 RGB tensor）；`preprocess_ccpd.py` 读 BGR、矫正/增强/存 jpg（色彩操作在 BGR 上，与 demo 同） | `preprocess_for_lprnet` 直接 BGR→tensor，无 cvtColor | **不一致**：若 `LPRnet.pt` 由当前 `data_loader.py` 训练，则推理通道反序；需 lead 用同图 BGR vs RGB 两组实测（未验证） |
| 增强 | `preprocess_ccpd`：warp 到 282×72 → `enhance_plate` → resize 94×24 | `rectify_plate`：warp 到 1320×420 → `enhance_plate` → resize 440×140 → `preprocess_for_lprnet` resize 94×24 | 增强算子/参数一致；**几何重采样链不同**（282×72 直接 → 94×24 vs 1320×420 → 440×140 → 94×24），最终尺寸相同，细节略有差异 |
| 角点来源 | 标注真值（`ccpd2pose` 排序后的文件名四点） | YOLO 预测（再经 `sort_corners`） | 域差异：标注是人工/精确坐标，预测含回归误差；`preprocess_ccpd` 依赖标签顺序正确 |
| 归一化 | `/255`，无 mean/std | `/255`，无 mean/std | 一致 |
| 输入尺寸 | 94×24（`IMAGE_SHAPE=(3,24,94)`） | 94×24 | 一致 |

---

## 5. 完整原始推理流程

**文字步骤**（对应 `inference/plate_recognition_pipeline_demo.py`）：

1. **配置**：`run_pipeline(image_path, yolo_path, lpr_path, output_dir)`；`device = cuda if available else cpu`（`:394`）。
2. **加载模型**（每次调用都重新加载）：`load_yolo(yolo_path)` → `YOLO(model_path)`（`:397`）；`load_lprnet(lpr_path, device)` → 构造 `LPRNet(66)`、`torch.load(weights_only=False)`、去 `_orig_mod.`、同名同形过滤、`strict=False` 加载（`:398,202-215`）。
3. **读图**：`cv2.imread(image_path)`，失败抛 `FileNotFoundError`（`:401-403`）。
4. **YOLO 检测**：`yolo(image)[0]`，取 `boxes` 与 `keypoints`（`:406,222-224`）。
5. **无关键点判定**：`results.keypoints is None or len(results.keypoints.xy)==0` → 打印“未检测到车牌”，返回 `[]`（`:408-410`）。
6. **逐检测处理**（`:416-440`）：对每个 `kpts`（`keypoints.xy`），若 `<4` 点则跳过；`pts=kpts[:4]`。
7. **角点排序**：`rectify_plate` 内 `sort_corners`（`:166`）→ `[TL,TR,BR,BL]`。
8. **透视矫正**（`:159-183`）：原图 3× LANCZOS4 放大（720×1160 → 2160×3480）→ 角点 ×3 → `getPerspectiveTransform(src_up, dst)`，`dst` 为 `1320×420` 矩形 → `warpPerspective(INTER_LANCZOS4, BORDER_REPLICATE)` → `enhance_plate`（去噪 → CLAHE → 非锐化）→ `INTER_AREA` 缩到 `440×140`。
9. **可选保存**：`plate_{i:03d}.jpg`（JPEG quality=100，`:426-428`）。
10. **LPRNet 识别**：`preprocess_for_lprnet(rectified)` → resize 94×24、`/255`、CHW、BGR → `.to(device)` → `torch.no_grad()` → `logits = lprnet(tensor)[0]`（`(23,66)`）→ `decode_ctc`（argmax、去重、去 blank=65）→ 字符串（`:431,238-244,227-235`）。
11. **记录**：`{"plate_text","rectified_img","saved_path"}` 追加到 `records`（`:433-437`）；打印结果（`:439-440`）。
12. **保存阶段图**：循环结束后**无条件**调用 `save_pipeline_images(image, results, records, output_dir)`（`:441`）→ 保存 `original.jpg`、`yolo_annotated.jpg`、`cropped_{i:02d}.jpg`（关键点外接框 ±10 px）、`rectified_{i:02d}.jpg`；返回 `saved` 字典（未使用）。
13. **返回**：`records`（若 `output_dir=None`，第 12 步先抛 `TypeError`，`records` 无法返回——见 §7 B2）。

**Mermaid 流程图**：

```mermaid
flowchart TD
    A["输入图片<br/>cv2.imread(image_path)"] --> B["YOLO('yolov11-pose.pt')<br/>Ultralytics 默认 imgsz=640 / conf / iou"]
    B --> C["results[0].boxes / keypoints.xy<br/>N 个检测 × 4 关键点"]
    C --> D{"keypoints 存在且非空?"}
    D -- 否 --> Z["打印 未检测到车牌<br/>return []"]
    D -- 是 --> E["遍历每个检测的 4 个关键点<br/>kpts.shape[0] >= 4"]
    E --> F["sort_corners<br/>按 y 分上下、按 x 分左右 → TL,TR,BR,BL"]
    F --> G["rectify_plate<br/>原图 3x 放大 → 角点 x3 → 透视变换到 1320x420<br/>→ enhance_plate 去噪/CLAHE/非锐化 → resize 440x140"]
    G --> H["preprocess_for_lprnet<br/>resize 94x24, /255, HWC→CHW, BGR 通道"]
    H --> I["LPRNet forward<br/>4 分支池化拼接 642 → 1x1 卷积 → logits (23,66)"]
    I --> J["decode_ctc<br/>argmax + 相邻去重 + 去 blank(65) → 字符串"]
    J --> K["records 追加<br/>plate_text / rectified_img / saved_path"]
    K --> L{"还有下一个检测?"}
    L -- 是 --> E
    L -- 否 --> M["save_pipeline_images(...)<br/>original / yolo_annotated / cropped_XX / rectified_XX"]
    M --> N["return records"]
```

**实测示例数据**（仓库自带，供流程核对）：

- YOLO 样本：`yolov11-pose/datasets/CCPD/test/images/0254310344828-...jpg`，720×1160（宽×高）；标签给出的四角点归一化坐标 → 原图约 TL(135,489)、TR(494,497)、BR(490,599)、BL(131,591)；bbox 归一化 `(0.420833, 0.466379, 0.455556, 0.068966)`（由 `(139,501)-(467,581)` 计算，与标签一致）。
- 对应 LPRNet 样本：`LPRnet/datasets/CCPD_LPRNet/images/test/0254310344828-...jpg`（94×24），标签 `皖ANB669`。
- 运行期尺寸链：原图 720×1160 → YOLO 内部 letterbox 到 640 → keypoints 映射回原图 → demo 整图放大到 2160×3480 → warp 到 1320×420 → 增强 → 440×140 → LPRNet 94×24。

> 关键点：**没有**检测置信度阈值过滤、没有区域/格式判断、没有置信度输出、没有质量评估、没有增强前后对比图；识别结果字符串直接作为最终车牌号。

---

## 6. 当前支持的车牌类型与能力边界（严格判定）

判定依据：字符集（65 字符，无港澳台、无特殊汉字、无 `-`、无 I/O）、序列长度（T=23，输出可 0–23 位，无硬约束）、训练数据（CCPD，中国大陆车牌；仓库仅 3 个 7 位皖牌样本）、解码与后处理（无格式校验）。以下“支持”指**在训练域内、格式可表示且模型有对应学习信号**；“未验证”指仓库内没有足够证据。

| 车牌类型/格式 | 字符集与长度依据 | 数据/训练依据 | 结论 |
|---|---|---|---|
| 中国大陆 7 位蓝牌（省简称 + 字母 + 5 位字母数字，如 皖ANB669） | 字符完全覆盖；长度 7 可被 CTC 输出；3 个示例标签均为 7 位 | CCPD-Base 是主要训练/验证集（`README.md:13`）；示例均为蓝牌场景 | **支持**（原模型的目标域） |
| 中国大陆 7 位黄牌/其他 7 位普通牌（大型车等） | 字符/长度与 7 位格式兼容 | CCPD 以蓝牌为主；仓库未说明包含黄牌；模型不输出颜色类别；无黄牌样本 | **部分支持/未验证**：格式与字符可表示，但训练域是否覆盖、实际精度未验证，不能断言支持 |
| 新能源 8 位绿牌（省简称 + 字母 + 6 位字母数字，如 皖AD12345） | 字符集含 D/F 与全部数字/字母，8 位可表示；`generate_labels` 解析 7/8 位；T=23、`max_len=8` 仅为声明，解码不限制 | README 提到 CCPD-Green（`README.md:15`），`LPRnet/README.md:5` 声称支持 8 位；但 `ccpd2pose.py`/`preprocess_ccpd.py` 无绿牌专用分支，训练数据抽样未说明含 Green；仓库 3 个示例均为 7 位 | **未验证 / 取决于训练数据**：结构与字符集层面可表示；若训练 80k/10k/20k 未混入 CCPD-Green，则实际不可用。**不得写成“已验证支持 8 位绿牌”** |
| 香港车牌（如 1–2 字母 + 1–4 数字；无省简称；具体规则以官方为准，未验证） | 无省简称；输出无长度约束；字符集**不含 I、O**（含 Q）；无香港规则/后处理 | 训练域为 CCPD 中国大陆车牌，无香港数据 | **不支持 / 不可靠**：即使字符（如 AB1234）都在字符集内，模型学的是“省简称开头 7 位”分布，无格式校验；含 I/O 的牌号永远无法输出 |
| 澳门车牌（如 `MP-26-22`） | 字符集无 `-`；`M/P/2/6` 虽在字符集内，但模型不懂澳门格式 | 无澳门数据 | **不支持**：原始连字符无法输出；规范化成 `MP2622` 也只是字符可表示，无训练域与格式依据 |
| 外国车牌（非中国大陆格式/字符） | 字符集仅 31 省简称 + 24 字母 + 10 数字；不含非拉丁字母/变音符号/其他文字；无国外格式规则 | 训练域仅 CCPD 中国大陆车牌 | **不支持**：字符集与训练域均不匹配；纯 A–Z/0–9 的牌号虽字符可表示，也无域内学习信号与格式校验 |
| 使/领/警/学/挂/港/澳/试/超 等特殊车牌/字符 | 这些汉字**不在** 65 字符集（省简称仅 31 个，不含 港/澳/台 及特殊字）；无法被 argmax 输出 | 无相关训练数据 | **不支持**：属于字符集外字符，模型不可能正确输出；需扩字符集并重训 |
| 粤Z 港澳入出境车牌（如 粤Z1234港/澳） | `粤`、`Z`、数字/字母在字符集内，但末位 `港`/`澳` 不在；无对应格式校验 | 无相关训练/示例 | **未验证/不可靠**（末位特殊字符不可输出，通常只能得到截断/错误结果） |

**能力边界（除车牌类型外）**：

- 仅 1 类检测目标 `license_plate`，**不输出车牌颜色/类型/地区**；无法区分蓝/黄/绿牌，也无法识别“使/领/警”等特殊牌。
- **无拒识机制**：任何检测都会产生一个非空或空的字符串，没有“非车牌/不支持地区/低质量”的判定与提示。
- **无置信度**：argmax 之后的概率信息被丢弃，无法按置信度分流人工复核。
- **无格式/长度校验**：可输出任意 0–23 位字符串；`max_len=8` 未生效。
- **训练域单一**：CCPD 中国大陆、单车牌、720×1160 停车场场景；跨域（夜间/雨雾/大角度/低分辨率/截图/视频帧）无保证，需本项目实验验证。
- **单图单次、无批量/视频/摄像头/GUI**；每调用一次重新加载模型。

**为什么必须做“多地区车牌识别扩展框架”**（对应本项目，依据 `docs/architecture_contract.md` §3.6–3.7）：

1. **字符集扩展**：港/澳/特殊字符/外国字母不在 66 类中；扩类需改 `container` 结构并重训（无法热插拔），必须支持“字符集版本 + 识别模型版本”管理。
2. **格式校验与地区判定**：原模型不校验格式；需按地区规则（大陆 7/8 位、香港、澳门、外国）判定“格式合法 ≠ 识别正确”，对不支持地区给出明确提示。
3. **地区路由与分派**：对港澳/外国牌，正确做法是标记 `region_supported=False`、`needs_review=True`，未来按 `region` 分派独立字符集/识别模型（`register_region` 扩展点）。
4. **置信度与人工复核**：原模型无置信度输出；需从 CTC 帧级 softmax 构造识别评分，并结合检测置信度、格式合法性、图像质量得到启发式可信度，驱动绿/黄/红分流与人工修正。
5. **质量与增强**：固定增强对正常图可能过处理；需要质量分析 + 自适应增强 + 原固定增强对照（`legacy_fixed`）。

---

## 7. 原 demo 代码问题清单

> 位置均指 `inference/plate_recognition_pipeline_demo.py`（除非另注）。级别：高=直接影响正确运行/结果可信度；中=特定场景或扩展受阻；低=维护性/体验。运行期结论为静态推断，未实测。

| 编号 | 位置 | 问题 | 影响/触发条件 | 级别 |
|---|---|---|---|---|
| B1 | `:40-42` | 默认权重路径指向 `inference/yolov11-pose.pt`、`inference/LPRnet.pt`，实际在 `inference/weights/` | 默认参数 `run_pipeline(image)` 在加载 YOLO 时失败；README `:121-126` 的“直接运行”不成立 | 高 |
| B2 | `:441` → `:285` | `output_dir=None` 时仍无条件调用 `save_pipeline_images(..., output_dir)`；`os.makedirs(None)` 抛 `TypeError`（`:412,426` 有 `if output_dir` 守卫，`:441` 漏掉） | 识别完成后崩溃，调用者拿不到 `records`（且可能已写出 `plate_*.jpg`）；`run_pipeline(image)` 默认参数必现（静态推断） | 高 |
| B3 | `:394-398` | 每次调用重新 `YOLO()` 与 `load_lprnet()`，无缓存/依赖注入 | 批量 N 张 = N 次加载，延迟与显存/内存抖动；GUI/视频不可用 | 高 |
| B4 | `:224,408-421` | `yolo(image)` 未传 `conf/iou/imgsz`（用 Ultralytics 默认）；无按检测框置信度排序/过滤/取最优；未用 `keypoints.conf`；多牌时所有候选一律识别 | 低置信度误检也会被识别；多牌无“主牌”概念；阈值不可配置 | 中 |
| B5 | `:227-235,433-437` | 仅 argmax 贪心解码；记录只有 `plate_text/rectified_img/saved_path`；无 softmax 概率、字符置信度、整牌置信度、质量评估 | 无法区分高/低可信结果，无法驱动人工复核；不符合“可信度评分”需求 | 高 |
| B6 | `:138-144`（另 `ccpd2pose.py:48-54`） | `sort_corners` 以 y 升序前 2 为上边，假设车牌近似水平；大旋转/强透视时上下边错位；`argsort` 并列不稳定；无凸性/面积/共线检查；`rectify_plate:166` 会覆盖 YOLO 已按 TL,TR,BR,BL 学到的顺序 | 极端姿态下角点错序 → 透视扭曲/翻转；`ccpd2pose` 同样逻辑可能把大旋转样本标签写错（实际比例未验证）；重复/共线点使变换退化 | 中-高 |
| B7 | `:159-183` | 无角点越界 clamp/退化检查；整图 3× 上采样（720×1160 → 2160×3480）再 warp 到 1320×420，计算/内存开销大；固定 440×140；固定 `enhance_plate` 不区分图像质量 | 角点在图外 → `BORDER_REPLICATE` 拖影；重复点 → 变换异常（未实测）；4K/多牌慢；正常图被过度增强 | 中 |
| B8 | `:206` | `torch.load(..., weights_only=False)` 反序列化任意 pickle | 加载不可信权重可执行任意代码；安全风险；`state` 结构无校验 | 中（安全） |
| B9 | `:210-214` | 只保留同名同形键 + `strict=False`，不打印 matched/missing；类别数/字符集/结构不匹配时静默随机初始化 | 用 `model.py` 结构或扩类权重时输出乱码却无报错；扩展与排障困难 | 高 |
| B10 | `:24-35,204` | 字符集/类别数硬编码；与 `characters_list.txt` 各维护一份；无运行时一致性校验 | 扩展字符集需同步多处；旧权重类别数固定 66；不一致时静默错位/丢弃 | 中 |
| B11 | `:401,296,336,355,362,428` | 直接用 `cv2.imread/cv2.imwrite`；Windows 下 OpenCV 对含中文路径常失败（工作区 `D:\项目\数据结构-车牌识别\...` 含中文） | 读图/存图失败；未用 `np.fromfile + imdecode` / `imencode + tofile`（按 OpenCV 常见行为与本项目契约 §0 约定；未实测） | 高（本工作区） |
| B12 | `:426-428,354-364` | 同一矫正图保存两次（`plate_XXX.jpg` q=100 与 `rectified_XX.jpg` q=95）；`cropped_` 用 `keypoints.xy` 索引 `i`、`rectified_` 用 `records` 索引，跳过无效点后编号可能错位；crop 用关键点而非 bbox；未保存增强前图/对比图；`saved` 返回值未用 | 输出文件冗余/错位；无法做增强前后对比；调用者不知道保存了哪些文件 | 中 |
| B13 | `:394-403,449-457` | 无异常处理（读图/推理/写盘异常直接抛）；`cv2.imwrite` 返回值不检查；无 CLI/argparse，`IMAGE_PATH`/`OUTPUT_DIR` 为占位符；无 warmup、无 dtype/半精度、设备仅自动选择；空检测 `[]` 与失败无法区分 | 误操作/坏图直接崩；无法集成到 GUI/批处理；`python plate_recognition_pipeline_demo.py` 必失败 | 中 |
| B14 | `:227-235`；`model.py:16,50` | 解码无长度/格式/地区校验，可输出 0–23 位任意串；`max_len=8` 声明但未使用 | 输出结果不会被约束为合法车牌；不支持地区也会硬给结果，易误报 | 高（业务） |
| B15 | demo `:186-191` vs `data_loader.py:61` | 训练 BGR→RGB、推理 BGR，通道顺序不一致 | 若权重由当前 `data_loader.py` 训练，则推理精度受损；需实测 BGR/RGB 两组（未验证） | 中 |
| B16 | demo `:159-183` vs `preprocess_ccpd.py:98-116` | 训练在 282×72 上 warp+增强后缩到 94×24；推理在 1320×420 上 warp+增强→440×140→94×24；且训练用真值角点、推理用预测角点 | 重采样链与角点误差分布不同，可能造成精度差（影响程度未验证） | 低-中 |
| B17 | `LPRnet/src/model.py:81`；`test.py:39-56`；`train.py:87-102` | `model.py` 的 `container` 为裸 `Conv2d`（`container.*`），权重为 `container.0.*`；`test.py`/`train.py` 按同名同形过滤后静默跳过该层 | 用仓库自带 `test.py` 评估 `LPRnet.pt` 时最后一层为随机初始化 → 结果不可信（静态推断）；demo 的 Sequential 定义才匹配 | 高（复现/评估） |
| B18 | `:369-442` | 端到端只做“检测→矫正→识别→存图”；无车牌颜色/类型、无地区判定、无格式校验、无批量/视频、无日志（仅 print） | 不满足多场景/多地区/可复核系统的功能要求 | 高（相对本项目） |
| B19 | `README.md:72-73,138-156`、`CONTRIBUTING.md:47,54-55,89`、`.gitignore` | README 指标与权重内嵌不一致；CONTRIBUTING 引用不存在的 requirements/脚本，称 Python 3.8+ 但 demo `:376` 用 `str | None`（需 ≥3.10）；`.gitignore` 有陈旧白名单路径 | 复现者被误导；直接运行兼容性问题 | 低-中 |

**补充说明（保证清单准确性）**：

- 多车牌：demo **确实**循环处理多个检测（`:416`），不是完全忽略；问题在于**没有置信度过滤/排序/主牌选择**，且 crop/保存/记录索引可能不一致，故表述为“忽略检测置信度、多牌无筛选”。
- `output_dir=None` 的崩溃路径：`:408-410` 无车牌时提前 `return []`，不会触发；**只要检测到车牌并完成识别**，`:441` 必触发 `os.makedirs(None)` 的 `TypeError`（Python 静态语义确定；未运行验证）。
- 权重路径问题：即使把 `IMAGE_PATH` 改成真实图片，默认 `yolo_path` 仍指向不存在的 `inference/yolov11-pose.pt`；因此 README 示例按字面无法跑通，需显式传 `yolo_path=str(Path('weights')/'yolov11-pose.pt')` 等。
- 训练-推理 RGB/BGR 问题不影响 LPRNet 的**接口**（仍是 3 通道 94×24），但可能影响**精度**；本项目 `src/recognizer.py` 按契约沿用 demo 的 BGR；建议 lead 用示例图做 BGR vs RGB 对照后定稿并在报告披露。

---

## 8. 现有功能 vs 本项目待开发功能对照

> “本项目待开发”依据 `docs/architecture_contract.md`（团队契约 v1）；本表只陈述差距，不评价实现进度。

| 能力 | 原仓库现状 | 本项目目标（契约） | 差距/说明 |
|---|---|---|---|
| 单图两阶段识别 | demo 脚本级可跑（修路径后） | `src/pipeline.py` 统一返回结构（bbox/keypoints/矫正/增强/文本/置信度/评分/状态/耗时/多检测/错误） | 需重写编排、错误处理与字段 |
| 检测 | YOLO-Pose 单类；无显式阈值/排序/置信度输出 | `PlateDetector`：`conf/iou/imgsz` 可配、按置信度降序、多候选、`raw_keypoints`、耗时、warmup | 需封装与参数化 |
| 关键点排序与校验 | `sort_corners` 启发式；无校验 | `order_keypoints` + `validate_corners`（面积/共线/越界/回退 bbox） | 保留 y/x 排序并补校验 |
| 透视矫正 | 固定 440×140、3×、Lanczos、BORDER_REPLICATE；与增强耦合 | `perspective.py` 纯矫正（不增强）+ 异常拒绝 + 回退 | 需拆分与加固 |
| 增强 | 固定 `fastNlMeans+CLAHE+unsharp` | 质量分析 + 自适应增强 + `legacy_fixed` 对照 + `none` + 增强前后对比图 | 固定增强保留为对照组 |
| 识别 | 贪心 CTC 文本；权重静默加载 | `LPRRecognizer`：Sequential 结构、全量键校验（matched/missing/unexpected）、贪心 + 字符/整牌置信度、耗时 | 置信度来自 CTC 帧 softmax |
| 可信度与状态 | 无 | `plate_validator`：`trust_score` 公式、`success/warning/failed`、`needs_review`、`issues/warnings` | 启发式评分，非校准概率 |
| 地区与格式 | 无 | `plate_region`：大陆/香港/澳门/外国/未知分类、格式校验、颜色启发式、`register_region` 扩展 | 不支持地区明确置 `region_supported=False` |
| 车牌颜色/类型 | 无（仅检测框） | `classify_plate_color` + `plate_type` | 启发式，颜色不可靠时兜底 |
| 图像质量 | 无 | `image_quality.analyze_quality`（亮度/对比度/清晰度/噪声/评分） | 阈值需数据分布校验 |
| 批量/视频/摄像头 | 无 | GUI 批量识别、逐张进度、失败不中断；单张/批量保存 | 需线程与队列 |
| GUI | 无 | PySide6 深色界面：导入、缩放、检测框/角点、矫正/增强对比、号码编辑、状态徽章、可信度、耗时、历史、CSV 导出 | 需新开发 |
| 日志/异常/耗时 | print；无 | 分阶段耗时（GPU 同步）、统一错误结果、日志 | 需新开发 |
| 实验/评测/报告 | 训练脚本自带 `metrics.csv`/`summary.json`/`details.csv`；无本项目数据评测 | 12 项实验、逐样本 CSV、性能报告与图表、真值表 | 需新开发 |
| 训练/数据工具 | 较完整：`ccpd2pose`、`data_check`、`visualize_labels`、`preprocess_ccpd`、`generate_labels`、YOLO/LPRNet 训练与测试 | 可选：扩展字符集重训、数据准备 | 可复用（需修路径/容器层） |

**可复用组件清单**：

| 组件 | 位置 | 复用方式与注意 |
|---|---|---|
| 字符集与类别映射 | `LPRnet/datasets/CCPD_LPRNet/characters_list.txt`；demo `:24-35`；`generate_labels.py:27-37,74-80` | 已核对 65 字符逐位一致；作为 `src/config.py` 唯一依据；扩字符集需重训并更新 `NUM_CLASSES/BLANK_IDX` |
| LPRNet 结构（Sequential 容器版） | demo `:56-131` | **必须**沿用 Sequential 容器以匹配 `LPRnet.pt`；并做全量键校验（禁止 `strict=False` 静默） |
| 训练/推理预处理 | demo `:186-191`；`preprocess_ccpd.py:41-53,98-116` | 94×24、`/255`、无 mean/std；增强算子可作为 `legacy_fixed_enhance`；BGR/RGB 需实测确认 |
| 透视矫正与排序 | demo `:138-183`；`visualize_labels.py:25-88` | 复用 3× 放大 + warp + 增强 + `INTER_AREA` 思路；补角点校验/回退/异常；`sort_corners` 保留兼容 |
| 贪心解码 | demo `:227-235`；`decoder.py:54-65` | 与契约 `greedy_decode` 规则一致；扩展为返回字符概率（取解码字符首次出现帧的 softmax 最大值） |
| Beam Search | `LPRnet/src/utils/decoder.py:67-111` | 可选：扩展识别的精度提升/对照；demo 未用 |
| 权重 | `inference/weights/{yolov11-pose,LPRnet}.pt` | 复制到 `models/` 使用；SHA256 见 §3；加载时校验键匹配 |
| YOLO 权重/训练配置 | `yolov11-pose/configs/data.yaml`；`train.py` | 4 点顺序、`flip_idx`、损失权重；重训时参考 |
| CCPD 数据工具 | `ccpd2pose.py`、`data_check.py`、`visualize_labels.py`、`preprocess_ccpd.py`、`generate_labels.py` | 重训/扩类时复用；注意 `ccpd2pose.sort_corners` 同源局限、`preprocess_ccpd` 依赖标签顺序、默认路径需覆盖 |
| LPRNet 训练/测试 | `LPRnet/src/train.py`、`test.py`、`model.py` | 重训扩类时参考；需把 `container` 改成与权重一致的 Sequential 并修静默加载；CUDA 依赖（fused/AMP/GradScaler） |
| 文档/图表思路 | 各 README 的流程与命令 | 参考，不照抄指标（与权重不一致） |

**不建议直接复用/需重写的部分**：`load_yolo`/`load_lprnet`/`run_pipeline`/`save_pipeline_images`（路径、缓存、异常、输出语义均不满足）；`__main__` 占位入口；硬编码 `CHARS` 副本（由 `src/config.py` 统一）。

---

## 9. 数据集/训练配置的已知事实（仅“原仓库自述”，非本项目实验结果）

> 以下数字**只作为原仓库 README/权重元数据的记录**，不能当成本项目在 400 张数据集上的实验结果。本项目实验以 `results/` 实际输出为准。

| 项目 | 原仓库自述/元数据 | 证据与限定 |
|---|---|---|
| 数据集 | CCPD（ECCV 2018），>30 万张真实停车场图；含模糊、倾斜、旋转、暗光、雨雪、遮挡、新能源绿牌等 | `README.md:9-15`；下载地址 `https://github.com/detectRecog/CCPD`（`README.md:17`） |
| YOLO 数据划分 | train 221,900 / val 32,020 / test 67,018 | `README.md:72`（自述，未随仓库提供数据） |
| LPRNet 数据划分 | train 80,000 / val 10,000 / test 20,000（由 `preprocess_ccpd.py` 抽样上限） | `README.md:73`；`preprocess_ccpd.py:34-36`；随机抽样（`shuffle` + 截断），未说明 `--seed` |
| 仓库自带样本 | YOLO 3 图（720×1160）+ 3 标签；LPRNet 3 图（94×24）+ 3 标签（`皖AAQ720` / `皖AV518S` / `皖ANB669`，均 7 位） | 实测；**只是示例，不代表训练集构成** |
| YOLO 训练配置（脚本默认） | epochs=30、batch=64、imgsz=640、fraction=0.7、patience=5、AdamW、lr0=0.003、cos_lr、close_mosaic=10 | `yolov11-pose/src/train.py:15-31,101-130` |
| YOLO 训练配置（权重内嵌） | epochs=60、fraction=0.6、patience=30、batch=64、imgsz=640、AdamW；数据路径 `/root/autodl-tmp/...` | `yolov11-pose.pt` 的 `train_args`（静态内省）；与脚本默认不同 |
| YOLO 指标（README） | precision(B)=0.99581、recall(B)=0.99101、mAP50(B)=0.99424、mAP50-95(B)=0.78494；P 类：0.99007 / 0.98753 / 0.99224 / 0.98149 | `README.md:138-147`（**原仓库自述**；与权重内嵌不一致） |
| YOLO 指标（权重内嵌） | precision(B)=0.99426、recall(B)=0.9897、mAP50(B)=0.99408、mAP50-95(B)=0.78325；precision(P)=0.98986、recall(P)=0.98613、mAP50(P)=0.9919、mAP50-95(P)=0.98052 | `yolov11-pose.pt` 的 `train_metrics`（静态内省）；**以实测为准**，不能与 README 混用 |
| LPRNet 训练配置（README） | epochs=150、batch_size=1024、lr=0.009、dropout=0.5、patience=20 | `README.md:156`；`LPRnet/README.md:113` 示例命令 |
| LPRNet 结果（README） | best_val_acc=0.9537、total_epochs=126、total_time_min=39.9 | `README.md:153-155`（**原仓库自述**） |
| LPRNet 权重内嵌 | epoch=105、val_acc=0.9393、无 optimizer | `LPRnet.pt` 顶层（静态内省）；与 README 不一致，见 §3.2 |
| LPRNet 输入/输出 | 输入 94×24（`IMAGE_SHAPE=(3,24,94)`）；输出 `(B,23,66)`；blank=65 | `data_loader.py:20`；`model.py:14,90-94` |
| LPRNet 准确率口径 | 整牌准确率 `p == t`（整串完全一致）；`best_val_acc` 是 **CCPD val（10k）** 上、**beam search 宽度 10** 的整牌准确率；`test.py` 在 CCPD test（20k）上用贪心解码，README 未给其数值 | `train.py:120,242-247`；`test.py:29-36,94,120-122`；`README.md:149-156` |
| 口径陷阱 | ① 95.37% 是 CCPD 验证集、beam search、整牌准确率，**不是**本数据集准确率；② demo/`test.py` 用贪心，与 val 的 beam 结果不可直接比较；③ `test.py` 的 `drop_last=True` 会丢弃最后一个不完整 batch（20k/512 → 实际评估 19,968 张） | `data_loader.py:137`；`test.py:95-102`；静态推断 |
| 颜色/地区/特殊牌覆盖 | README 把 CCPD-Green 列为 CCPD 子集（`:15`），LPRnet README 声称支持 8 位（`:5`）；**代码中无绿牌专用逻辑/开关**，样本为 7 位；无港澳/外国数据 | 静态阅读；**训练集是否实际含 CCPD-Green：未验证** |
| 复现所需但缺失 | 完整 CCPD（含 train/val/test 划分与 8 位样本）、`yolo11s-pose.pt` 预训练、训练日志 `runs/` | 仓库未附带；`runs/` 被 `.gitignore` 忽略 |

**结论**：原仓库的 0.99424 / 0.9537 等数字只能作为“原仓库自述/背景”，且与随仓库权重内嵌值（0.99408 / 0.9393）不一致；本项目的检测/识别指标必须由本项目在 `dataset/` 上重新实测，并同时报告“原仓库自述”与“本项目实测”两组数字，注明口径（CCPD 划分、beam/greedy、整牌/字符）。

---

## 10. 上游出处与许可

| 对象 | 事实 | 依据/备注 |
|---|---|---|
| 上游仓库 | README 自述克隆自 `https://github.com/Auroral0810/yolov11-LPRnet`（并称“本项目采用 MIT 许可证...及仓库”） | `README.md:82,175`；**未联网核验**该仓库存在性、内容、许可证与当前代码差异（未验证） |
| 本仓库 LICENSE | **MIT License**，`Copyright (c) 2025`（无作者姓名），标准 MIT 全文（1,056 B） | `LICENSE`（实测） |
| 仓库内上游归属声明 | 未发现独立的第三方代码来源/版权声明；`LPRnet` 基于公开 LPRNet 论文思路实现（架构为多尺度融合 + CTC），但代码来源未标注 | 静态阅读；**未验证**具体参考实现/是否复用开源代码 |
| YOLO 权重与 Ultralytics | 权重 `data.pkl` 内嵌 `license: "AGPL-3.0 (https://ultralytics.com/license)"`、`ultralytics 8.4.14`；`requirements.txt` 要求 `ultralytics>=8.0.0` | 静态内省；Ultralytics 采用 AGPL-3.0（含商业许可选项）；**与仓库 MIT 声明存在许可张力**，二次分发/商用需以 Ultralytics 官方许可为准（本报告不作法律结论） |
| LPRNet 权重 | 仓库内训练产物（`best/` 前缀、`_orig_mod.` 键、`epoch/val_acc`），未单独声明权重许可；按仓库整体 MIT 声明推断 | 未验证；如上游另有许可，以官方为准 |
| CCPD 数据集 | 来源 `https://github.com/detectRecog/CCPD`（`README.md:17`）；仓库未附 CCPD 许可文本；一般用于学术研究，具体条款以官方仓库为准 | **未验证**；使用/再分发前需核对官方许可与引用要求 |
| CCPD-Green | README 列为 2020 新增子集（`README.md:15`）；仓库无该数据/许可信息 | **未验证**；若用于新能源 8 位训练/评测需单独确认来源与许可 |
| 其他数据集 | 本仓库**不含**香港、澳门、外国车牌数据；项目 `dataset/` 的港澳/外国样本来自其他来源（另见 `docs/dataset_analysis.md`），其许可不在本报告范围 | 本仓库静态核对 |
| 依赖许可 | `torch`（BSD-3-Clause）、`torchvision`（BSD-3-Clause）、`ultralytics`（AGPL-3.0）、`opencv-python`（Apache-2.0 / MIT 视构建）、`numpy`（BSD-3-Clause）、`Pillow`（HPND）、`matplotlib`（PSF-based）、`PyYAML`（MIT）、`tqdm`（MPL-2.0 / MIT） | 常见许可，**需以各官方仓库为准**；本项目新增 `PySide6`（LGPLv3/GPLv3 双许可，需以官方为准）不在原仓库 `requirements.txt` |
| 建议 | 在项目 `THIRD_PARTY_LICENSES.md` 中列明：上游仓库与 LICENSE、Ultralytics/AGPL-3.0（YOLO 权重）、LPRNet 参考、CCPD 及本项目数据来源、PySide6 等；对“权重与三个外部数据集的许可”以官方页面为准，未核实前不写确定条款 | 对应交付要求 |

---

## 附：与任务简报/直觉不一致的核对结果（勘误）

1. **字符集顺序**：`CHARS` 是“数字 → 字母 → 省简称”（不是省简称在前）；`characters_list.txt` 是 `sorted(set(...))` 的结果；三处（demo / `characters_list.txt` / `src/config.py`）逐位一致。
2. **字母表**：无 `I`、`O`，**包含 `Q`**（`A–Z` 去掉 I、O）；任务简报中“可能不含 I/O/Q”应修正为“不含 I/O，含 Q”。
3. **新能源**：字符集/解析/T=23/`max_len` 层面可表示 8 位，但仓库样本全为 7 位、代码无绿牌分支；`README.md:15` 与 `LPRnet/README.md:5` 的表述属“自述/声称”；结论只能是“**未验证/取决于训练数据**”，不能写“支持”。
4. **多车牌**：demo 循环遍历全部检测（并非只处理一块），但无置信度过滤/排序/主牌选择；保存索引存在错位风险。
5. **指标**：README 的 YOLO/LPRNet 指标与权重内嵌值不一致；`LPRnet.pt` 的 `val_acc=0.9393/epoch=105` 对不上 README 的 `0.9537/126 epochs`；0.9537 是 CCPD val + beam search 的整牌准确率。
6. **模型定义**：`LPRnet/src/model.py` 的 `container` 与权重键名不一致（`Conv2d` vs `Sequential`），`test.py`/`train.py` 的过滤逻辑会静默丢层；demo 的 Sequential 版本才匹配——原仓库 README 未提及此问题。
7. **通道顺序**：训练 `data_loader` 转 RGB、demo 喂 BGR；需实测确认对精度的影响。
8. **Python 版本**：`CONTRIBUTING.md:47` 写 Python 3.8+，但 demo `:376` 使用 `str | None`（PEP 604），实际需要 Python ≥3.10；README 的 conda 示例为 3.10。
9. **默认路径**：demo 权重路径错、`IMAGE_PATH`/`OUTPUT_DIR` 为占位符、`test.py`/`generate_labels.py` 默认路径为作者机器路径；仓库根 README 的“直接运行”不成立。
10. **权重位置/来源**：实际在 `inference/weights/`；两者都是 `best/` 前缀的改名副本；YOLO 权重含 `AGPL-3.0` 许可串，与仓库 MIT 声明存在张力。

---

*本报告基于 2026-12-22 仓库快照；凡标注“未实测/未验证”的项，均需由 lead 的 pipeline 实测、`docs/pipeline_test.md` 或后续实验确认。分析脚本位于 `docs/repo_notes/`，未修改 `yolov11-lprnet-ccpd/` 下任何文件。*
