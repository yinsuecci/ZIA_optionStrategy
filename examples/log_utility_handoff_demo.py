"""Fractional, unit-multiplier Kelly example; no margin, fees or interim cash flows."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.optimize import minimize


def optimize(output: dict[str, Any]) -> dict[str, Any]:
    grid, meta = output['grid'], output['metadata']
    s, p = np.asarray(grid['bin_mid']), np.asarray(grid['bin_prob'])
    f, discount = meta['forward'], meta['discount']
    chain = output['option_valuation']
    # Start with F cash. One unit of each option variable spends F at the ask.
    ask = np.array([q['ask'] for q in chain])
    k = np.array([q['strike'] for q in chain])
    sign = np.array([1 if q['side'] == 'C' else -1 for q in chain])
    payoff = np.maximum((s[:, None] - k)*sign, 0.)
    gains = np.column_stack([s/f - 1, payoff/ask - 1/discount])
    budget = np.r_[0., np.ones(len(chain))]

    def objective(x: np.ndarray) -> tuple[float, np.ndarray]:
        wealth = 1/discount + gains @ x
        # Tangent extension keeps trial points finite outside the feasible set.
        safe = np.maximum(wealth, .05)
        return -float(p @ (np.log(safe) + (wealth-safe)/safe)), -(p/safe) @ gains

    def slack(x: np.ndarray) -> np.ndarray:
        return np.r_[1 - budget @ x, 1/discount + gains @ x - .05]

    jac = np.vstack([-budget, gains])
    result = minimize(objective, np.zeros(len(budget)), jac=True, method='SLSQP',
                      bounds=[(-.1, .1)] + [(0., 1.)]*len(chain),
                      constraints={'type': 'ineq', 'fun': slack, 'jac': lambda x: jac},
                      options={'ftol': 1e-12, 'maxiter': 300})
    x = result.x
    if not result.success or not np.isfinite(result.fun) or slack(x).min() < -1e-8:
        raise ArithmeticError(result.message)
    return dict(initial_cash=f, cash=f*(1-budget @ x), futures=x[0],
                options=[dict(side=q['side'], strike=q['strike'], units=units)
                         for q, units in zip(chain, f*x[1:]/ask, strict=True) if units > 1e-9],
                min_terminal_wealth=f*(1/discount + gains @ x).min(), expected_log_growth=-result.fun)


def main() -> None:
    if len(sys.argv) > 1:
        output = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from model import predict_distribution
        sample = Path(__file__).with_name('input_sample.json')
        output = predict_distribution(json.loads(sample.read_text(encoding='utf-8')))
    print(json.dumps(optimize(output), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
