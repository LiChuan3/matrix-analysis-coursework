# -*- coding: utf-8 -*-
"""公共模块：目录约定、绘图风格、结果保存。四道题的脚本都从这里导入。

矩阵分析与应用 (INFO6101P.01) 矩阵应用作业
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
RES = ROOT / "results"
DATA = ROOT / "data"
for _d in (FIG, RES):
    _d.mkdir(exist_ok=True)

SEED = 26006201  # 全部随机实验的主种子

for _s in (sys.stdout, sys.stderr):              # Windows 控制台默认不是 UTF-8，输出中文和 σ 等符号时会报错
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

# ---------- 颜色：固定顺序的分类色（已做色觉障碍可分性检验） ----------
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK2, GRID, MUTED = "#191919", "#666666", "#e4e4e4", "#9a9a9a"


def setup_style() -> None:
    """中文字体优先用 fonts/ 中随附的 Noto Sans SC 子集，没有时用系统字体；坐标轴、网格弱化，线条统一。"""
    for f in sorted((ROOT / "fonts").glob("*.ttf")):
        fm.fontManager.addfont(str(f))
    have = {f.name for f in fm.fontManager.ttflist}
    zh = [n for n in ("Noto Sans SC", "Source Han Sans SC", "Microsoft YaHei", "SimHei",
                      "PingFang SC", "WenQuanYi Micro Hei") if n in have]
    plt.rcParams.update({
        "font.family": zh[:1] + ["DejaVu Sans"], "axes.unicode_minus": False,
        "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9.5,
        "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.edgecolor": "#b5b5b5", "axes.linewidth": 0.7, "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.6, "lines.markersize": 4.5,
        "legend.frameon": False, "figure.dpi": 120, "savefig.dpi": 300,
        "figure.constrained_layout.use": True, "pdf.fonttype": 42,
    })


def save(fig, name: str) -> None:
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=130)
    plt.close(fig)


def dump(name: str, obj) -> None:
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        raise TypeError(type(o))
    (RES / f"{name}.json").write_text(
        json.dumps(obj, ensure_ascii=False, indent=1, default=conv), encoding="utf-8")


def panel(ax, tag: str, title: str) -> None:
    ax.set_title(f"({tag}) {title}", loc="left", color=INK)
