# 期权到期价格分布

## 使用方法

Python 3.11+，在项目根目录运行。仅提供分层多任务模型 `hierarchical_multitask`，按品种加载 [46 个商品的参数](model/parameters/)，无需重训。

```bash
python -m pip install -r requirements.txt
python -m model.cli input.json -o output.json --export-grid-csv grid.csv --export-valuation-csv valuation.csv
python -m model.cli input.jsonl --batch -o output.jsonl
```

本地训练和回测需要 `statistics/option_ticks/` 下的盘口与合约日线。`fit_ticks.py` 更新参数，回测与图表写入 `.private/hierarchy/`。

```bash
python -m pip install pandas pyarrow matplotlib
python tools/tick_books.py
python tools/fit_ticks.py
python tools/hierarchy_replay.py
python tools/hierarchy_chart.py
```

## 输入输出

- [输入](schemas/input.schema.json)：单条 JSON，批量 JSONL 每行一条。含合约、带时区的预测和到期时间、远期价、剩余交易日、总隐波 `sd`（非年化）、折现因子、因子及其可用时间。`quotes` 每条含 `side`（C/P）、`strike`、`bid`、`ask`、`known_at`，报价不超过 120 秒。
- 因子截止上海前一自然日，缺失因子和 3 个预留的 `cs_*` 字段填 `null`。当前参数训练截止 2026-05-25，预测日须晚于此日。
- [输出](schemas/output.schema.json)：`summary.up_forward_prob` 为到期结算价高于当前远期价的概率，`summary.quantiles` 为分位数，`grid` 为价格、累计概率和区间概率，`option_valuation` 为逐行权价估值。三层修正量见 `audit.factors.layer_logits`。

## 计算原理

- **从盘口到完整分布**：用 Soft-KL 拟合买卖报价区间，按商品期货结算均价规则收缩分布。再用滞后因子校准上涨概率，通过 Esscher 倾斜调整整条分布，使两种预测一致。
- **分层共享因子权重**：46 个品种、10 个板块联合训练。每个品种的系数为市场权重、板块偏差、品种偏差之和。三层共用标准化尺度，叠加后将对数几率修正限制在 ±0.24。

## 参考论文

- [Avellaneda 等（1997）](https://doi.org/10.1080/135048697334827)：用相对熵最小化校准期权定价模型
- [Høg 与 Tsiaras（2011）](https://doi.org/10.1002/fut.20487)：将原油期权隐含分布校准为实际价格预测分布
- [Evgeniou 与 Pontil（2004）](https://doi.org/10.1145/1014052.1014067)：用正则化协调任务间的共享权重和个体差异

## 优化效果

2025-01-02 至 2026-02-04，真实期权盘口滚动样本外验证：45 个品种、78 个到期日、1,101 次配对预测，按品种等权。动力煤无可比样本。两项误差均越低越好。

| 模型 | 分布 CRPS/F | 涨跌概率 Brier |
|---|---:|---:|
| 未加因子的盘口基线 Q | 0.030102 | 0.250811 |
| 分层多任务 | **0.029820** | **0.249287** |

相对 Q，两项误差分别降低 0.94% 和 0.61%。按到期日聚类的差值 95% 区间均含零，尚不能确认优势稳定。这是滚动训练方法的历史回放，不是当前固定参数的前瞻成绩。
