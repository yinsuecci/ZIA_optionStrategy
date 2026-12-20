"""Render a standalone rolling out-of-sample comparison from tick_summary.csv."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, Rectangle

REPORT = Path(__file__).resolve().parents[1] / "validation"
NAMES = {
    "A": "豆一", "AG": "沪银", "AL": "沪铝", "AO": "氧化铝", "AP": "苹果", "AU": "沪金",
    "B": "豆二", "BR": "合成橡胶", "C": "玉米", "CF": "棉花", "CU": "沪铜", "EB": "苯乙烯",
    "EG": "乙二醇", "FG": "玻璃", "I": "铁矿石", "JD": "鸡蛋", "L": "塑料", "LC": "碳酸锂",
    "M": "豆粕", "MA": "甲醇", "NI": "沪镍", "OI": "菜油", "P": "棕榈油", "PB": "沪铅",
    "PF": "短纤", "PG": "液化石油气", "PK": "花生", "PP": "聚丙烯", "PX": "对二甲苯",
    "RB": "螺纹钢", "RM": "菜粕", "RU": "天然橡胶", "SA": "纯碱", "SC": "原油", "SF": "硅铁",
    "SH": "烧碱", "SI": "工业硅", "SM": "锰硅", "SN": "沪锡", "SR": "白糖", "TA": "PTA",
    "UR": "尿素", "V": "聚氯乙烯", "Y": "豆油", "ZC": "动力煤", "ZN": "沪锌",
}
INK, MUTED, GRID = "#102F41", "#496274", "#CAD8DC"
DOWN, UP, AMBER = "#007567", "#B44225", "#9C5900"
PAPER, ALT = "#FFFFFF", "#F2F6F7"
WIDTH, HEIGHT, TOP, STEP = 1800, 1210, 228, 36
Align = Literal["left", "center", "right"]


def text(ax: Axes, x: float, y: float, label: str, size: float = 18,
         color: str = INK, align: Align = "left", bold: bool = False) -> None:
    family = "DejaVu Sans" if label.isascii() else "Microsoft YaHei"
    font = FontProperties(family=family, size=.72 * size, weight="bold" if bold else "normal")
    ax.text(x, y, label, va="center", ha=align, color=color, fontproperties=font)


def signed(value: float, decimals: int) -> str:
    if not value:
        return f"{0:.{decimals}f}"
    return f"{value:+.{decimals}f}" if round(value, decimals) else f"{value:+.1g}"


def change(ax: Axes, center: float, y: float, value: float, limit: float, pct: bool) -> None:
    color = DOWN if value < 0 else UP if value > 0 else MUTED
    dx = 76 * value / limit
    ax.add_patch(Rectangle((min(center, center + dx), y - 4), abs(dx), 8,
                           facecolor=color, edgecolor="none"))
    ax.add_patch(Circle((center + dx, y), 3.8, facecolor=color, edgecolor="none"))
    number = signed(value, 2) + "%" if pct else signed(value, 5)
    text(ax, center + 196, y, number, 18, color, "right", True)


def panel(ax: Axes, data: pd.DataFrame, x: float, limits: tuple[float, float]) -> None:
    width = 840
    ax.add_patch(Rectangle((x, TOP - 58), width, 40, color=INK))
    text(ax, x + 16, TOP - 38, "品种", 18, PAPER, bold=True)
    text(ax, x + 194, TOP - 38, "到期日 / 预测", 16, PAPER, "center")
    text(ax, x + 404, TOP - 38, "CRPS/F 相对变化", 18, PAPER, "center", True)
    text(ax, x + 687, TOP - 38, "Brier 绝对变化", 18, PAPER, "center", True)
    for i, r in enumerate(data.itertuples(index=False)):
        y = TOP + i * STEP
        if i % 2:
            ax.add_patch(Rectangle((x, y - STEP / 2), width, STEP, color=ALT))
        text(ax, x + 13, y, r.symbol, 18, INK, bold=True)
        text(ax, x + 56, y, NAMES[r.symbol], 17)
        if not r.test_n:
            text(ax, x + 194, y, "0 / 0", 17, MUTED, "center")
            for offset in (404, 687):
                text(ax, x + offset, y, "无样本", 17, MUTED, "center")
            continue
        small = r.test_expiries < 10
        if small:
            ax.add_patch(Circle((x + 151, y), 4, color=AMBER))
        text(ax, x + 194, y, f"{r.test_expiries} / {r.test_n}", 17,
             AMBER if small else MUTED, "center", small)
        for offset, val, limit, pct in ((350, r.crps_pct, limits[0], True),
                                        (630, r.brier_delta, limits[1], False)):
            ax.plot([x + offset] * 2, [y - 18, y + 18], lw=.85, color=GRID, zorder=1.1)
            change(ax, x + offset, y, val, limit, pct)


def render(data: pd.DataFrame, dest: Path) -> None:
    if set(data.symbol) != set(NAMES) or data.symbol.duplicated().any():
        raise ValueError("expected one rolling row for each of the 46 commodities")
    sample = data[data.test_n > 0].copy()
    missing = data[data.test_n == 0].sort_values("symbol")
    if sample.empty or not sample.test_expiries.between(1, sample.test_n).all():
        raise ValueError("missing observations or inconsistent expiry counts")
    for name in ("crps_pct", "brier_delta"):
        if not sample[name].map(math.isfinite).all():
            raise ValueError(f"missing {name} for an evaluated symbol")
    ordered = pd.concat([sample.sort_values(["crps_pct", "symbol"]), missing])
    limits = (float(sample.crps_pct.abs().max()) or 1., float(sample.brier_delta.abs().max()) or 1.)
    fig = Figure(figsize=(WIDTH / 100, HEIGHT / 100), dpi=144, facecolor=PAPER)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.set_axis_off()
    text(ax, 42, 47, "商品期权：逐品种训练与共享参数的误差对比", 34, bold=True)
    text(ax, 43, 96, "2025 年起滚动样本外验证   /   每次训练至少覆盖 5 个已有结算数据的到期日", 19, MUTED)
    better = sample.crps_pct.lt(0)
    direction = sample.brier_delta.lt(0)
    stats = [("可评品种", f"{len(sample)} / {len(data)}"), ("CRPS/F 下降", str(better.sum())),
             ("Brier 下降", str(direction.sum())), ("两项均下降", str((better & direction).sum()))]
    for i, (label, count) in enumerate(stats):
        x = 1092 + i * 186
        text(ax, x, 35, label, 18, MUTED, "center")
        text(ax, x, 83, count, 34, INK if i == 0 else DOWN, "center", True)
    ax.plot([42, 1758], [122, 122], lw=1, color=GRID)
    text(ax, 42, 146, "按 CRPS/F 变化从小到大排列，先读左栏，再读右栏。竖线为零，同一指标左右两栏共用刻度。", 17, MUTED)
    for x, label, color in [(1152, "负值：误差下降", DOWN), (1351, "正值：误差上升", UP),
                            (1552, "不足 10 个到期日", AMBER)]:
        ax.add_patch(Circle((x, 146), 5, color=color))
        text(ax, x + 15, 146, label, 17, color, bold=True)
    panel(ax, ordered.iloc[:23], 42, limits)
    panel(ax, ordered.iloc[23:], 918, limits)
    ax.plot([42, 1758], [1066, 1066], color=GRID, lw=1)
    text(ax, 42, 1096, "指标", 18, bold=True)
    text(ax, 106, 1096, "CRPS/F 衡量到期价格分布误差，变化 = 独立训练值 ÷ 共享值 − 1。Brier 衡量上涨概率误差，变化 = 独立训练值 − 共享值。", 18, MUTED)
    text(ax, 42, 1136, "样本", 18, bold=True)
    text(ax, 106, 1136, "表中依次列出测试到期日数和预测条数。同一到期日的多条预测不是独立样本。无样本表示无法比较，不是误差为零。", 18, MUTED)
    text(ax, 42, 1176, "口径", 18, bold=True)
    text(ax, 106, 1176, "共享基准使用原冻结权重和重建因子。大商所、广期所使用供应商的同合约结算价，假设到期后 7 个自然日可得。", 18, MUTED)
    fig.savefig(dest, dpi=144, facecolor=PAPER)


def main() -> None:
    table = pd.read_csv(REPORT / "tick_summary.csv", encoding="utf-8-sig")
    render(table[table["mode"].eq("rolling")], REPORT / "tick_oos.png")


if __name__ == "__main__":
    main()
