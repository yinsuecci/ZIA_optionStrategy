"""Draw paired out-of-sample errors of the commodity hierarchy versus the option book."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import fontManager

WORK = Path(__file__).resolve().parents[1] / ".private/hierarchy"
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
INK, MUTED, AMBER = "#102F41", "#496274", "#9C5900"
BETTER, WORSE = "#007567", "#B44225"


def render(data: pd.DataFrame, destination: Path) -> None:
    if len(data) != len(NAMES) or set(data.symbol) != set(NAMES):
        raise ValueError("expected one row for every commodity")
    data = data.sort_values("crps_vs_q", kind="stable").reset_index(drop=True)
    observed = data.test_n > 0
    if not observed.any() or not data.test_expiries.between(0, data.test_n).all():
        raise ValueError("inconsistent evaluation sample")
    installed = {f.name for f in fontManager.ttflist}
    fonts = ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei")
    family = next((font for font in fonts if font in installed), "DejaVu Sans")
    zh = family != "DejaVu Sans"
    with rc_context({"font.family": family, "axes.unicode_minus": False, "text.color": INK}):
        fig = Figure(figsize=(13, 17), dpi=140)
        FigureCanvasAgg(fig)
        fig.subplots_adjust(left=.035, right=.97, top=.875, bottom=.06, wspace=.065)
        labels, left, right = fig.subplots(1, 3, width_ratios=(.73, 1, 1))
        title = "商品期权  /  分层模型相对盘口 Q 的误差变化" if zh else "Commodity options  /  Hierarchy vs. book Q"
        fig.text(.035, .96, title, fontsize=22, weight="bold")
        n, count = int(data.test_n.sum()), int(observed.sum())
        subtitle = (f"滚动样本外 · {count} 个品种 · {n:,} 条配对预测    |    左侧绿色为误差下降，右侧红色为误差上升"
                    if zh else f"Walk-forward  /  {count} symbols  /  {n:,} forecasts    |    Left: lower error. Right: higher error.")
        fig.text(.035, .934, subtitle, fontsize=13, color=MUTED)
        for ax in (labels, left, right):
            ax.set_ylim(len(data) - .5, -.5)
            ax.set_axis_off()
            for i in range(0, len(data), 2):
                ax.axhspan(i - .5, i + .5, color="#F1F6F7", zorder=0)
        labels.set_title("品种                     到期日 / 预测" if zh else "Symbol           Expiries / Forecasts",
                         loc="left", fontsize=11, pad=18)
        for i, row in enumerate(data.itertuples(index=False)):
            name = f"{row.symbol}   {NAMES[row.symbol]}" if zh else row.symbol
            labels.text(.02, i, name, va="center", fontsize=10)
            color = AMBER if 0 < row.test_expiries < 10 else MUTED
            labels.text(.97, i, f"{row.test_expiries} / {row.test_n}", ha="right", va="center", color=color)
        for ax, key, metric in ((left, "crps", "CRPS/F"), (right, "brier", "Brier")):
            delta = data[key + "_vs_q"]
            if not np.isfinite(delta[observed]).all():
                raise ValueError(f"invalid paired scores for {metric}")
            limit = max(1e-10, delta[observed].abs().max())
            ax.set_xlim(-1.55 * limit, 1.55 * limit)
            ax.axvline(0, lw=.8, color="#AAC2CC")
            wins = int((delta[observed] < 0).sum())
            label = f"{wins}/{count} 改善" if zh else f"{wins}/{count} improved"
            ax.set_title(f"{metric}     {label}", pad=18, fontsize=13, weight="bold")
            for i, val in enumerate(delta):
                if not observed[i]:
                    ax.text(0, i, "无样本" if zh else "N/A", ha="center", va="center", color=MUTED)
                    continue
                color = BETTER if val < 0 else WORSE if val > 0 else MUTED
                ax.barh(i, val, height=.39, color=color)
                label = f"{val:+.6f}" if round(val, 6) else f"{val:+.2g}"
                ax.annotate(label, (val, i), xytext=(-5 if val < 0 else 5, 0), textcoords="offset points",
                            ha="right" if val < 0 else "left", va="center", fontsize=9, color=color)
        note = ("两列均为分层误差减 Q 误差，各自以零为中心。橙色计数表示不足 10 个到期日。同日到期的多条预测并不独立。"
                if zh else "Each axis: hierarchy minus Q. Amber: <10 expiries. Forecasts sharing an expiry are not independent.")
        fig.text(.035, .026, note, fontsize=11, color=MUTED)
        fig.savefig(destination, format="png")


def main() -> None:
    data = pd.read_csv(WORK / "hierarchical_summary.csv", encoding="utf-8-sig")
    render(data, WORK / "hierarchical_oos.png")


if __name__ == "__main__":
    main()
