# -*- coding: utf-8 -*-
"""Cross-sectional momentum (the only validated GO) — how did it do RECENTLY?

The engine is not running in production (the AI agent replaced it as the
autostarted strategy). This answers: had it been on, what would the last
12 months — and the November 2026 crash — have looked like, with the exact
production config (LB12/RB12/k3, BTC filter, exposure 0.35, 0.15%/side)?

    python .claude/research/research_xs_recent.py          # refetches daily bars
"""
import io
import os
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd

from backend.data.universe import EXPANDED_UNIVERSE, build_panel
from backend.strategy.cross_sectional import metrics, simulate, walk_forward
from backend.strategy.portfolio_engine import PortfolioConfig

REPORT = os.path.join(os.path.dirname(__file__), "reports", "xs_recent_report.md")


def main():
    cfg = PortfolioConfig(universe=EXPANDED_UNIVERSE)
    close, volume, kept = build_panel(symbols=EXPANDED_UNIVERSE, timeframe="1d", days=2200,
                                      point_in_time=True, use_cache=False, verbose=False)
    full = simulate(close, cfg.lookback, cfg.rebalance_days, cfg.k, cfg.mode, btc_filter=cfg.btc_filter,
                    volume=volume, cost=cfg.cost_per_side, max_universe=cfg.max_universe)
    port = full * cfg.exposure
    idx = pd.to_datetime(port.index, unit="ms")
    s = pd.Series(port.to_numpy(), index=idx)
    btc = pd.Series(close["BTC/USDT"].to_numpy(), index=pd.to_datetime(close.index, unit="ms"))
    L = [f"# Cross-sectional diário — desempenho recente (config de produção, exposure {cfg.exposure})", "",
         f"Painel {idx[0]:%Y-%m-%d} → {idx[-1]:%Y-%m-%d}, {close.shape[1]} símbolos PIT, "
         f"custo {cfg.cost_per_side:.2%}/lado.", ""]
    m = metrics(port, "1d")
    L += [f"Período todo: net {m['net']:+.1%}, CAGR {m['ann_ret']:+.1%}, Sharpe {m['sharpe']:.2f}, "
          f"maxDD {m['maxdd']:+.1%}", ""]
    for label, days in (("últimos 12 meses", 365), ("últimos 6 meses", 182), ("últimos 3 meses", 91),
                        ("últimos 30 dias", 30)):
        sub = port[port.index >= port.index[-1] - days * 86_400_000]
        mm = metrics(sub, "1d")
        L.append(f"- {label}: net {mm['net']:+.1%}, Sharpe {mm['sharpe']:.2f}, maxDD {mm['maxdd']:+.1%}")
    L += ["", "| mês | estratégia (0,35) | BTC | exposto? |", "|---|---|---|---|"]
    monthly = (1 + s).groupby(s.index.to_period("M")).prod() - 1
    bm = btc.groupby(btc.index.to_period("M")).agg(lambda x: x.iloc[-1] / x.iloc[0] - 1)
    active = (s != 0).groupby(s.index.to_period("M")).mean()
    for p in monthly.index[-13:]:
        L.append(f"| {p} | {monthly[p]:+.1%} | {bm.get(p, np.nan):+.1%} | {active[p]:.0%} dos dias |")
    wf = walk_forward(close, "1d", 5, cfg.lookback, cfg.rebalance_days, cfg.k, cfg.mode,
                      btc_filter=cfg.btc_filter, volume=volume)
    if wf:
        L += ["", f"Walk-forward OOS (exposure 1,0): Sharpe {wf['sharpe']:.2f}, CAGR {wf['ann_ret']:+.1%}, "
              f"{wf['pos_folds']}/{wf['n_folds']} folds (Sharpes {', '.join(f'{x:.2f}' for x in wf['fold_sharpes'])})"]
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
