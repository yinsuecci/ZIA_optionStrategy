# 期权到期价格分布

## 使用方法

Python 3.11+，在项目根目录运行。默认按品种加载 [46 个商品和 BTC 的参数](model/parameters/)，无需重训。

```bash
python -m pip install -r requirements.txt
python -m model.cli input.json -o output.json --export-grid-csv grid.csv --export-valuation-csv valuation.csv
python -m model.cli input.jsonl --batch -o output.jsonl
```

本地盘口重训与回测需要自备 `statistics/` 行情数据。验证报告在本地生成，不随仓库发布。`fit_ticks.py` 会更新商品参数，分层回测不改参数。

```bash
python -m pip install pandas pyarrow matplotlib
python tools/tick_books.py
python tools/fit_ticks.py
python tools/hierarchy_replay.py
python tools/hierarchy_chart.py
```

## 输入输出

- [输入](schemas/input.schema.json)：单条 JSON，批量 JSONL 每行一条。含合约、带时区的预测和到期时间、远期价、剩余交易日、总隐波 `sd`（非年化）、折现因子、因子及其可用时间。`quotes` 每条含 `side`（C/P）、`strike`、`bid`、`ask`、`known_at`，报价不超过 120 秒。
- 商品因子截止上海前一自然日；BTC 另需 `spot`，按 UTC 08:00 预测 1、7、30 天，仅 30 天启用因子修正。
- [输出](schemas/output.schema.json)：`summary.up_forward_prob` 为到期价高于远期价的概率，`summary.quantiles` 为分位数，`grid` 为价格、累计概率和区间概率，`option_valuation` 为逐行权价估值。

## 计算原理与创新点

- **从盘口到完整分布**：用 Soft-KL 拟合买卖报价区间，按商品期货结算均价规则收缩分布。再用滞后因子校准上涨概率，通过 Esscher 倾斜调整整条分布，使两种预测一致。
- **分层共享因子权重**：默认按品种独立训练。分层实验把权重拆成全市场共性、板块偏差和品种偏差，让小样本品种借用共同信息，同时保留自身差异。

## 参考论文

- [Avellaneda 等（1997）](https://doi.org/10.1080/135048697334827)：用相对熵最小化校准期权定价模型。
- [Høg 与 Tsiaras（2011）](https://doi.org/10.1002/fut.20487)：将原油期权隐含分布校准为实际价格预测分布。
- [Evgeniou 与 Pontil（2004）](https://doi.org/10.1145/1014052.1014067)：用正则化协调任务间的共享权重和个体差异。

## 优化效果

2025-01-02 至 2026-02-04，本地真实期权盘口滚动样本外验证：45 个品种、1,101 次配对预测，按品种等权。动力煤无可比样本。两项误差均越低越好。

| 模型 | 分布 CRPS/F | 涨跌概率 Brier |
|---|---:|---:|
| 原共享 | 0.029965 | 0.249507 |
| 独立（默认） | 0.030013 | 0.253070 |
| 分层（实验） | **0.029820** | **0.249287** |

分层模型在 13 个品种上两项误差均低于另外两个模型。相对原共享模型，平均 CRPS/F 下降 0.49%，Brier 降低 0.00022；两项差值的 95% 区间均含零，尚不能确认优势稳定。
