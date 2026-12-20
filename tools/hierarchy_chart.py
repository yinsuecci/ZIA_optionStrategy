"""Render rolling out-of-sample scores for three option distribution models."""
from __future__ import annotations

from io import BytesIO
import math
from pathlib import Path

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle

if __package__:
    from .tick_chart import ALT, AMBER, GRID, INK, MUTED, NAMES, PAPER, REPORT, text
else:
    from tick_chart import ALT, AMBER, GRID, INK, MUTED, NAMES, PAPER, REPORT, text

MODELS = (
    ("shared", "原共享", "#4E5A71"),
    ("independent", "独立", "#245FA2"),
    ("hierarchical", "分层", "#006F60"),
)
METRICS = (("crps", "分布误差   CRPS/F"), ("brier", "上涨概率误差   Brier"))
PANEL, CELL, ROW, MARGIN, GAP = 924, 110, 36, 36, 30
WIDTH = 2 * (PANEL + MARGIN) + GAP
TOP = 288
Groups = list[tuple[str, pd.DataFrame]]


def scores(metric: str) -> list[str]:
    return [f"{model}_{metric}" for model, _, _ in MODELS]


def sections(data: pd.DataFrame) -> tuple[Groups, Groups]:
    """Keep the report's sector order and split at the nearest half-panel boundary."""
    groups = [(str(name), g) for name, g in data.groupby("sector", sort=False)]
    cut = min(range(1, len(groups)), key=lambda i: abs(sum(len(g) for _, g in groups[:i]) - len(data) / 2))
    return groups[:cut], groups[cut:]


def precision(values: list[float]) -> int:
    """Do not present different scores as a tie at six decimal places."""
    for digits in range(6, 11):
        if len({f"{v:.{digits}f}" for v in values}) == len(set(values)):
            return digits
    return 10


def summary(ax: Axes, observed: pd.DataFrame) -> None:
    text(ax, MARGIN, 47, "商品期权分层多任务学习", 38, bold=True)
    text(ax, MARGIN, 99, "滚动样本外对比：分布误差 CRPS/F 和上涨概率误差 Brier，分数越低越好", 22)
    period = ""
    if {"start", "last"} <= set(observed.columns):
        first = pd.Timestamp(str(int(observed.start.min())))
        last = pd.Timestamp(str(int(observed["last"].max())))
        period = f"预测日 {first:%Y.%m.%d} 至 {last:%Y.%m.%d}   /   "
    subtitle = (f"{period}{len(NAMES)} 个品种中 {len(observed)} 个可评，"
                f"共 {observed.test_n.sum():,} 条预测。")
    text(ax, MARGIN, 149, subtitle, 20, MUTED)

    origin = WIDTH - MARGIN - PANEL
    text(ax, origin + 12, 30, "模型", 17, MUTED, bold=True)
    for j, (metric, label) in enumerate((("crps", "CRPS/F"), ("brier", "Brier"))):
        x = origin + 290 + 390 * j
        values = observed[scores(metric)]
        wins = values.eq(values.min(axis=1), axis=0).sum()
        text(ax, x, 30, label + " 均值", 17, MUTED, "center", True)
        text(ax, x + 160, 30, "最低分品种数", 17, MUTED, "center", True)
        for i, (key, name, color) in enumerate(MODELS):
            y = 68 + i * 39
            col = f"{key}_{metric}"
            if j == 0:
                ax.add_patch(Rectangle((origin + 12, y - 9), 15, 18, color=color))
                text(ax, origin + 39, y, name, 20, color, bold=True)
            text(ax, x, y, f"{values[col].mean():.6f}", 22, INK, "center", True)
            text(ax, x + 160, y, str(wins[col]), 21, color, "center", True)
    ax.plot([origin + 565] * 2, [19, 162], color=GRID, lw=.9)
    ax.plot([MARGIN, WIDTH - MARGIN], [178] * 2, color=GRID, lw=1)
    text(ax, MARGIN, 199, "均值按可评品种等权计算。每行分别标出两个指标的最低分，按未舍入数值比较。", 18, MUTED)
    ax.add_patch(Circle((origin + 21, 199), 5, color=AMBER))
    text(ax, origin + 37, 199, "不足 10 个测试到期日", 18, AMBER, bold=True)
    text(ax, origin + 315, 199, "到期 / 预测：测试到期日数 / 预测条数", 18, MUTED)


def panel(ax: Axes, groups: Groups, x: float, bottom: int) -> None:
    ax.add_patch(Rectangle((x, TOP - 66), PANEL, 66, color=INK))
    text(ax, x + 13, TOP - 33, "品种", 19, PAPER, bold=True)
    text(ax, x + 198, TOP - 33, "到期 / 预测", 17, PAPER, "center")
    for j, (_, name) in enumerate(METRICS):
        left = x + 252 + j * 342
        text(ax, left + CELL * 1.5, TOP - 49, name, 18, PAPER, "center", True)
        for i, (_, model, color) in enumerate(MODELS):
            xx = left + i * CELL
            ax.add_patch(Rectangle((xx, TOP - 32), CELL, 32, color=color))
            text(ax, xx + CELL / 2, TOP - 16, model, 17, PAPER, "center", True)

    step = (bottom - TOP - len(groups) * ROW) / sum(len(g) for _, g in groups)
    y = float(TOP)
    for sector, group in groups:
        ax.add_patch(Rectangle((x, y), PANEL, ROW, color="#DFE9EC"))
        text(ax, x + 13, y + ROW / 2, sector, 18, bold=True)
        text(ax, x + PANEL - 12, y + ROW / 2, f"{len(group)} 个品种", 16, MUTED, "right")
        y += ROW
        for i, row in enumerate(group.itertuples(index=False)):
            y += step / 2
            if i % 2:
                ax.add_patch(Rectangle((x, y - step / 2), PANEL, step, color=ALT))
            text(ax, x + 12, y, row.symbol, 18, bold=True)
            text(ax, x + 54, y, NAMES[row.symbol], 17)
            small = 0 < row.test_expiries < 10
            if small:
                ax.add_patch(Circle((x + 151, y), 4, color=AMBER))
            text(ax, x + 198, y, f"{row.test_expiries} / {row.test_n}",
                 17, AMBER if small else MUTED, "center", small)
            for j, (metric, _) in enumerate(METRICS):
                left = x + 252 + j * 342
                if row.test_n == 0:
                    text(ax, left + CELL * 1.5, y, "无样本", 17, MUTED, "center")
                    continue
                vals = [getattr(row, c) for c in scores(metric)]
                digits = precision(vals)
                for k, (val, (_, _, color)) in enumerate(zip(vals, MODELS, strict=True)):
                    cell = left + k * CELL
                    best = val == min(vals)
                    if best:
                        ax.add_patch(Rectangle((cell + 2, y - 15), CELL - 4, 30,
                                               edgecolor="none", facecolor=color))
                    text(ax, cell + CELL / 2, y, f"{val:.{digits}f}", min(18, 145 / (digits + 2)),
                         PAPER if best else INK, "center", best)
            y += step / 2
    ax.plot([x + 588] * 2, [TOP, bottom], color=GRID, lw=.7)


def render(data: pd.DataFrame, destination: Path | BytesIO) -> None:
    if len(data) != len(NAMES) or set(data.symbol) != set(NAMES) or data.sector.isna().any():
        raise ValueError("expected one sector and one row for every commodity")
    if not data.test_expiries.between(0, data.test_n).all() or not data.test_n.eq(0).equals(data.test_expiries.eq(0)):
        raise ValueError("inconsistent test counts")
    observed = data[data.test_n > 0]
    for metric, _ in METRICS:
        for col in scores(metric):
            if not observed[col].map(math.isfinite).all() or observed[col].lt(0).any():
                raise ValueError(f"invalid score in {col}")
    halves = sections(data)
    rows = max(sum(len(group) + 1 for _, group in groups) for groups in halves)
    bottom = TOP + rows * ROW
    height = bottom + 102
    fig = Figure(figsize=(WIDTH / 100, height / 100), dpi=150, facecolor=PAPER)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(height, 0))
    ax.set_axis_off()
    summary(ax, observed)
    for i, groups in enumerate(halves):
        panel(ax, groups, MARGIN + (PANEL + GAP) * i, bottom)
    ax.plot([MARGIN, WIDTH - MARGIN], [bottom + 7] * 2, color=GRID, lw=1)
    text(ax, MARGIN, bottom + 35, "CRPS/F 衡量到期价格分布误差，Brier 衡量结算价高于远期价的概率误差。"
         "同一到期日可有多条预测，不能视为独立样本。", 18, MUTED)
    text(ax, MARGIN, bottom + 72, "原共享模型使用冻结权重与重建因子。无样本品种不参与均值或最低分统计。"
         "最低分只表示本次样本误差较小，不代表差异具有统计显著性。", 18, MUTED)
    fig.savefig(destination, format="png", dpi=150)


def render_changes(data: pd.DataFrame) -> None:
    """Signed changes on common axes, one pair of metrics for each reference."""
    if __package__:
        from .tick_chart import DOWN, UP, change
    else:
        from tick_chart import DOWN, UP, change
    data = data.sort_values("crps_pct_vs_shared",kind="stable")
    refs = (("shared","原共享"), ("independent","独立"))
    cols = [f"{m}_vs_{r}" for r,_ in refs for m in ("crps_pct","brier")]
    scales = [max(data[cols[j::2]].abs().max().max(),1e-10) for j in range(2)]
    joint = int(data[cols].lt(0).all(axis=1).sum())
    top,step,stride = 249,35,307
    start = MARGIN+257
    right = start+stride*4
    bottom = top+len(data)*step
    w,h = right+MARGIN,bottom+99
    fig = Figure(figsize=(w/100,h/100),dpi=144,facecolor=PAPER)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0,0,1,1),xlim=(0,w),ylim=(h,0))
    ax.set_axis_off()
    text(ax,MARGIN,43,"分层模型在哪些品种上更准？",37,bold=True)
    text(ax,MARGIN,94,f"按相对原共享模型的分布误差变化排序。{joint} 个品种的两项误差都低于另外两个模型。",20,MUTED)
    for j,(name,color) in enumerate((("误差下降",DOWN),("误差上升",UP),("测试到期不足 10 个",AMBER))):
        x = right-503+144*j
        ax.add_patch(Circle((x,49),6,color=color))
        text(ax,x+15,49,name,18,color,bold=True)
    text(ax,right,94,"竖线为零，同一指标共用刻度",18,MUTED,"right")
    ax.add_patch(Rectangle((MARGIN,132),right-MARGIN,top-132,color=INK))
    text(ax,MARGIN+13,190,"品种",19,PAPER,bold=True)
    text(ax,MARGIN+199,190,"到期 / 预测",17,PAPER,"center")
    for j,(_,label) in enumerate(refs):
        x = start+j*2*stride
        ax.add_patch(Rectangle((x,132),2*stride,47,color=MODELS[j][2]))
        text(ax,x+stride,155,"分层 对比 "+label,21,PAPER,"center",True)
    for j,col in enumerate(cols):
        key = "分布误差 CRPS/F" if j%2==0 else "上涨概率误差 Brier"
        x = start+j*stride
        text(ax,x+stride/2,199,key,18,PAPER,"center",True)
        wins = int((data[col]<0).sum())
        text(ax,x+stride/2,230,f"{wins} / {int(data[col].count())} 个品种改善",16,"#CCE0E6","center")
    for i,row in enumerate(data.itertuples(index=False)):
        y = top+(i+.5)*step
        if i%2:
            ax.add_patch(Rectangle((MARGIN,y-step/2),right-MARGIN,step,color=ALT))
        if all(getattr(row,k)<0 for k in cols):
            ax.add_patch(Rectangle((MARGIN,y-step/2+3),4,step-6,color=DOWN))
        text(ax,MARGIN+12,y,row.symbol,18,bold=True)
        text(ax,MARGIN+56,y,NAMES[row.symbol],17)
        small = 0<row.test_expiries<10
        if small:
            ax.add_patch(Circle((MARGIN+153,y),4,color=AMBER))
        text(ax,MARGIN+200,y,f"{row.test_expiries} / {row.test_n}",17,AMBER if small else MUTED,"center",small)
        for j,col in enumerate(cols):
            x = start+j*stride
            if row.test_n:
                change(ax,x+92,y,float(getattr(row,col)),scales[j%2],j%2==0)
            else:
                text(ax,x+stride/2,y,"无可比样本",16,MUTED,"center")
    for j in range(4):
        x = start+j*stride
        ax.plot([x+92]*2,[top,bottom-step],color=GRID,lw=.65)
        ax.plot([x]*2,[top,bottom],color=GRID,lw=1 if j==2 else .45)
    ax.plot([MARGIN,right],[bottom]*2,color=GRID,lw=1)
    text(ax,MARGIN,bottom+31,"CRPS/F 为相对变化（分层 ÷ 对照 − 1）；Brier 为分数差（分层 − 对照）。左侧绿线标出四项变化均为负的品种。",17,MUTED)
    text(ax,MARGIN,bottom+67,"2025 年起逐日滚动验证。同一到期日的多条预测不独立；ZC 无匹配样本。原共享权重保持冻结，原始因子由历史数据重建。",17,MUTED)
    fig.savefig(REPORT/"hierarchy_changes.png",format="png",dpi=144)


def main() -> None:
    data = pd.read_csv(REPORT / "hierarchy_summary.csv", encoding="utf-8-sig")
    render(data, REPORT / "hierarchy_oos.png")
    render_changes(data)


if __name__ == "__main__":
    main()
