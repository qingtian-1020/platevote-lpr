"""PySide6 桌面界面包（智能车牌识别系统）。

模块划分：
    theme.py    深色科技风配色、QSS 与字体工具
    records.py  历史记录数据模型、CSV 字段与导出、人工修正比较
    worker.py   QThread 后台线程（模型预热 / 单张识别 / 批量识别 / 保存结果）
    widgets.py  可复用控件（画布、检测可视化、矫正图、对比图、评分条、徽章等）
    main.py     主窗口 MainWindow 与 main() 入口

对外只依赖 ``src.pipeline`` 与 ``src.plate_validator``，不直接调用模型权重。
"""

from __future__ import annotations

__all__ = ["main", "widgets", "worker", "theme", "records"]
__version__ = "1.0.0"
