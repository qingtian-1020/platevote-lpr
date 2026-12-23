# v092 倾斜车牌“皖”字缺失诊断

- 样本：`dataset/vehicles/test/v092_c2_tilt.jpg`（split=test，真值 `皖AUS826`）
- 现象：GUI 透视矫正与增强对比图只看到 `AUS826`，首字“皖”被切掉；LPRNet 仍输出 `皖AUJS826`（warning / 8 位非法）。

## 原因

1. 检测框 bbox 覆盖完整车牌：`[129.4, 418.8, 375.5, 614.2]`。
2. YOLOv11-Pose 的四个角点明显退化：排序后
   `TL=(202.3,531.1), TR=(390.4,414.2), BR=(347.0,501.2), BL=(154.8,610.1)`，
   四边形面积仅 14372 px²，是 bbox 面积 48073 px² 的 **22%**（pipeline 已给出“四角点退化 <25%”警告）。
3. 真值角点排序约为 `TL=(155,521), TR=(390,407), BR=(365,512), BL=(130,626)`；
   模型 TL 相对真值向右偏了约 47px，把“皖”所在左端排除在四边形外。
4. 当前倾斜双几何候选 `rectprior_quad` 使用四个关键点的质心 `(273.6,514.2)`（bbox 中心是 `(252.5,516.5)`）重建四边形，
   高度方向按先验比例恢复了，但水平位置仍跟随偏移的质心，最终 quad 为
   `TL=(185.7,530.0), TR=(383.5,412.6), BR=(361.5,498.3), BL=(163.8,615.7)`，
   左边界仍漏掉“皖”。
5. `rectify_plate` 按该 quad 严格裁剪，因此送进 LPRNet 的图像确实没有“皖”；LPRNet 依靠训练先验补出“皖”并多识一个 `J`，形成 `皖AUJS826`。

## 结论

- 不是 GUI 控件裁切问题，也不是 LPRNet “过拟合”把字认错；根因是检测阶段 YOLO-Pose 角点定位退化，加上 `rectprior_quad` 只修正高度/长宽比、未校正水平偏移。
- 该样本属于 `test90/test`，按项目约束不在此样本上调参或改生产规则；建议作为工作包 C 的回归风险案例，在 dev/val 或 R3-Independent 上研究：
  “角点退化（poly_area/bbox_area 过低）时，用 bbox 约束/融合 quad 或 bbox 回退，并重新评估整牌与地区升级风险”。

## 本地复现证据

- `rectified_image.jpg`：当前生产路径输出的 440×140 图（可见 `AUS826`）
- `base_kp.jpg` / `rectprior.jpg` / `bbox.jpg`：原始关键点、rectprior、bbox 三种裁剪对比
- 复现命令结果：`plate_text=皖AUJS826`, `raw_plate_text=皖AUJS826`, `status=warning`, `rectification.method=keypoints_rectprior`, `dual_geometry.chosen=rectprior`