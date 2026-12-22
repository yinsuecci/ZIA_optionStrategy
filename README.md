# 期权到期价格分布

## 使用方法

Python 3.11+，在项目根目录运行。仅提供分层多任务模型 `hierarchical_multitask`，按品种加载 [46 个商品的参数](model/parameters/)，无需重训。

```bash
python -m pip install -r requirements.txt
python -m model.cli examples/input_sample.json -o output.json --export-grid-csv grid.csv --export-valuation-csv valuation.csv
python examples/log_utility_handoff_demo.py output.json
python -m model.cli input.jsonl --batch -o output.jsonl
```

示例为合成盘口。优化器也可不带参数直接运行。以 F 为初始现金，按 grid.bin_mid 和 grid.bin_prob 构造到期情景，按 option_valuation 的卖一价买入期权，期货盈亏为持仓乘以到期价与 metadata.forward 的差，剩余现金按折现因子滚存。最大化期望对数财富，期货限 ±0.1 单位，每个网格情景至少保留初始财富的 5%。允许小数持仓、单位乘数，不含保证金、费用、路径风险或网格外保障。

本地训练和回测需要 `statistics/option_ticks/` 下的盘口与合约日线。`fit_ticks.py` 更新参数，回测与图表写入 `.private/hierarchy/`。

```bash
python -m pip install pandas pyarrow matplotlib
python tools/tick_books.py
python tools/fit_ticks.py
python tools/hierarchy_replay.py
python -B -m tools.round3
python tools/hierarchy_chart.py
```

## 测试方法

使用仓库内置的沪金 `SHFE.au2608` 前瞻样例（[examples/au2608_test.json](examples/au2608_test.json)，预测日 `2026-06-25`、到期日 `2026-07-27`，标的远期价 `872.00` 及全市场 46 品种 28 维因子取自真实合约日线，14 条期权报价基于当日 20 日波动率按 Black-76 构造）验证端到端推理、优化器联调与单元测试：

```bash
# 1. 沪金 AU2608 到期分布预测（输出 JSON + 1200 情景网格 CSV + 逐合约估值 CSV）
python -m model.cli examples/au2608_test.json -o .temp/au2608_output.json --export-grid-csv .temp/au2608_grid.csv --export-valuation-csv .temp/au2608_val.csv

# 2. 对接下游对数效用（Kelly）优化器 Demo
python examples/log_utility_handoff_demo.py .temp/au2608_output.json

# 3. 运行全套单元测试（15 项）
python -B -m unittest discover -s tests -v
```

## 输入输出

- [输入](schemas/input.schema.json)：单条 JSON，批量 JSONL 每行一条。含合约、带时区的预测和到期时间、远期价、剩余交易日、总隐波 `sd`（非年化）、折现因子、因子及其可用时间。`quotes` 每条含 `side`（C/P）、`strike`、`bid`、`ask`、`known_at`，报价不超过 120 秒。
- 因子截止上海前一自然日，缺失值填 `null`。当前参数训练截止 2026-05-25，预测日须晚于此日。
- 用 `futures_features(symbol, contract, history, feature_cut, peers=histories)` 构造完整输入。histories 按品种提供 46 个品种的合约历史，与 history 同结构。各品种在标的最后交易日选择有连续 21 日有效行情、持仓为正的最大成交量合约。对 carry、60 日基差变化、距 252 日高点的相对距离分别跨品种计算 (平均秩−1)/(有效数−1)−0.5，不跨日填补，少于两个有效值时缺失。无 peers 时三个排名为空。
- carry 从期权标的合约起算；carry_roll_yield 取最近两个成交、持仓均为正的有效合约，计算 12 × log(近月收盘/次月收盘)/月份差。旧输入可省略新字段，按缺失处理；缺失值的标准化贡献为零，不等于完整特征回放。
- [输出](schemas/output.schema.json)：`summary.up_forward_prob` 为到期结算价高于当前远期价的概率，`summary.quantiles` 为分位数，`grid` 为价格、累计概率和区间概率，`option_valuation` 为逐行权价估值。三层修正量见 `audit.factors.layer_logits`。

## 计算原理

- **从盘口到完整分布**：用 Soft-KL 拟合买卖报价区间，按商品期货结算均价规则收缩分布。距到期不超过 4 个上海自然日时直接返回盘口 Q，审计状态为 short_gated，原始分层贡献保留但实际 delta_logit 为零。其他期限再用滞后因子校准上涨概率，通过 Esscher 倾斜调整整条分布，使两种预测一致。
- **分层共享因子权重**：46 个品种、10 个板块、全部期限联合训练。每个品种的系数为市场权重、板块偏差、品种偏差之和。三层共用标准化尺度，叠加后将对数几率修正限制在 ±0.24。

## 参考论文

- [Avellaneda 等（1997）](https://doi.org/10.1080/135048697334827)：用相对熵最小化校准期权定价模型
- [Høg 与 Tsiaras（2011）](https://doi.org/10.1002/fut.20487)：将原油期权隐含分布校准为实际价格预测分布
- [Evgeniou 与 Pontil（2004）](https://doi.org/10.1145/1014052.1014067)：用正则化协调任务间的共享权重和个体差异

## 优化效果

2025-01-02 至 2026-02-04，真实期权盘口滚动样本外验证：45 个品种、78 个到期日、1,101 次配对预测，按品种等权。动力煤无可比样本。三项均越低越好。

第三轮生产采用 gated_plus_cs_carry，保留短期 Q 门控。CRPS/F、收益空间 NLL、Brier 分别为 0.029705671、−1.934095737、0.247065705。相对 Q 的三个聚类区间均低于零；相对第二轮只有 CRPS/F 区间低于零。复用同一测试期选模，未做多重比较校正。详见 .private/hierarchy/round3_comparisons.csv。期权微观因子及 vendor 特殊处理未采用。

以下为第二轮历史对照。All 指原全期限方向模型，hierarchical_dir_gated 为第二轮基准。

| 模型 | CRPS/F | 收益空间 NLL | Brier |
|---|---:|---:|---:|
| q | 0.030101645 | -1.924685185 | 0.250811361 |
| hierarchical_dir_all | 0.029819758 | -1.927648837 | 0.249287415 |
| hierarchical_dir_gated | 0.029781177 | -1.932575421 | 0.247470509 |
| vrp_logscale_only | 0.030163716 | -1.917666726 | 0.250869966 |
| gated_dir_plus_vrp | 0.029827825 | -1.925399328 | 0.247504295 |
| gated_train_nonshort | 0.029899338 | -1.929917705 | 0.248363140 |

差值为候选减基准。固定品种权重，按到期日聚类，40,000 次随机符号扰动（种子 4117）的 95% 区间：

| 基准 | 候选 | CRPS/F | NLL | Brier |
|---|---|---:|---:|---:|
| Q | hierarchical_dir_all | [-0.000569778, 0.000004824] | [-0.012509065, 0.006580191] | [-0.005489630, 0.002454678] |
| Q | hierarchical_dir_gated | [-0.000597833, -0.000042291] | [-0.015157173, -0.000565653] | [-0.006377609, -0.000309940] |
| Q | vrp_logscale_only | [-0.000042623, 0.000166246] | [-0.005800607, 0.019782356] | [-0.000117368, 0.000233908] |
| Q | gated_dir_plus_vrp | [-0.000596787, 0.000051160] | [-0.017232574, 0.015907353] | [-0.006298642, -0.000326456] |
| Q | gated_train_nonshort | [-0.000435000, 0.000027776] | [-0.010678967, 0.000177188] | [-0.004660490, -0.000233653] |
| All | hierarchical_dir_gated | [-0.000095533, 0.000018212] | [-0.010762560, 0.000875388] | [-0.004201212, 0.000584711] |
| All | vrp_logscale_only | [0.000054186, 0.000636271] | [-0.003956011, 0.023719271] | [-0.002407048, 0.005568506] |
| All | gated_dir_plus_vrp | [-0.000117367, 0.000133334] | [-0.011566219, 0.016088454] | [-0.004108545, 0.000550977] |
| All | gated_train_nonshort | [-0.000078039, 0.000233950] | [-0.008701457, 0.004068957] | [-0.003646410, 0.001780009] |

412 本短期盘口仅在推断时回退到 Q。门控相对 Q 三项区间均低于零，相对 All 三项均跨零。门控源自同一评估期的分组结果，区间未校正模型选择，不是独立确认或冻结参数的前瞻成绩。

回放仅用 ready 早于预测日的标签，每个训练批次独立标准化并裁剪至 ±3。研究用 VRP 以当日 14:55 的 sd/√sessions 对比同合约此前 20 日收盘对数收益均方根，另用 log_h、is_short、log(RV5/RV20)。以高斯对数收益方差 NLL 加 50 倍系数平方和拟合，缩放指数为 exp(clip(zβ, ±0.15))，幂变换后按分箱中点均值恢复远期价。联合模型在缩放后的上涨几率上叠加门控方向修正。实际评分统一用 log(箱宽/F) − log(箱概率)。VRP 未进入生产。ablation_*.csv 保留所有对照，hierarchical_*.csv 和图表对应生产门控。
