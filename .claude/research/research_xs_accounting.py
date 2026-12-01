# -*- coding: utf-8 -*-
"""Accounting audit of the cross-sectional GO — were we fooled by the ledger?

The validation backtest (`simulate`) and the old paper engine both used a
CONSTANT-WEIGHT ledger: between rebalances the book is treated as if it were
re-weighted to target every bar, for free. A real account holds UNITS that
drift with prices. This replays the exact same decisions three ways:

  A. simulate()            constant weights (what validated the GO)
  B. simulate_holdings()   real-account units ledger (independent code path)
  C. the live engine       CrossSectionalPortfolioEngine fed day by day
                           (compute_weights on a 200-day window, units ledger,
                           completed daily bars only) — what production runs

and reports net / CAGR / Sharpe / maxDD for the whole panel, since the config
was chosen (2026-07-12), the last 12 months, and across the 12 possible
rebalance phases.

    python .claude/research/research_xs_accounting.py
"""
import io
import os
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd

from backend.data.universe import EXPANDED_UNIVERSE, build_panel
from backend.strategy.cross_sectional import metrics, rebalance_schedule, simulate, simulate_holdings
from backend.strategy.portfolio_engine import CrossSectionalPortfolioEngine, PortfolioConfig

DAY = 86_400_000
CHOSEN = int(pd.Timestamp("2026-07-12", tz="UTC").timestamp() * 1000)
REPORT = os.path.join(os.path.dirname(__file__), "reports", "xs_accounting_report.md")


def engine_replay(close: pd.DataFrame, volume: pd.DataFrame, cfg: PortfolioConfig,
                  start: int) -> pd.Series:
    """Feed the live engine one completed daily bar at a time (rebalance on
    the engine's own date schedule, decisions from its 200-day window)."""
    eng = CrossSectionalPortfolioEngine(cfg)
    eq, out = cfg.total_capital, []
    for i in range(start, len(close)):
        ts = int(close.index[i])
        prices = {s: float(p) for s, p in close.iloc[i].items() if pd.notna(p)}
        eng.mark_to_market(prices)
        if eng.rebalance_due(ts + DAY):            # bar i is complete at ts + 1 day
            lo = max(0, i - cfg.history_days + 1)
            c, v = close.iloc[lo:i + 1], volume.iloc[lo:i + 1]
            keep = c.notna().sum() >= max(cfg.lookback * 4, 60)
            eng.apply_rebalance(eng.compute_weights(c.loc[:, keep], v.loc[:, keep]), prices,
                                now_ms=ts + DAY)
        out.append(eng.state.equity / eq - 1.0)
        eq = eng.state.equity
    return pd.Series(out, index=close.index[start:])


def row(name, port):
    m = metrics(port, "1d")
    return f"| {name} | {m['net']:+.1%} | {m['ann_ret']:+.1%} | {m['sharpe']:.2f} | {m['maxdd']:+.1%} |"


def main():
    cfg = PortfolioConfig(universe=EXPANDED_UNIVERSE)
    close, volume, _ = build_panel(symbols=EXPANDED_UNIVERSE, timeframe="1d", days=2200,
                                   point_in_time=True, use_cache=True, verbose=False)
    now = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)
    done = close.index.to_numpy() + DAY <= now                 # drop today's open bar
    close, volume = close[done], volume[done]
    args = (cfg.lookback, cfg.rebalance_days, cfg.k, cfg.mode, cfg.btc_filter, volume, cfg.max_universe)
    L = ["# Auditoria de contabilidade — cross-sectional diário", "",
         f"Painel {pd.to_datetime(close.index[0], unit='ms'):%Y-%m-%d} → "
         f"{pd.to_datetime(close.index[-1], unit='ms'):%Y-%m-%d} (só barras fechadas), "
         f"{close.shape[1]} símbolos PIT, custo {cfg.cost_per_side:.2%}/lado.", ""]

    for expo in (1.0, cfg.exposure):
        sched = rebalance_schedule(close, *args) * expo
        a = simulate(close, cfg.lookback, cfg.rebalance_days, cfg.k, cfg.mode, cfg.btc_filter,
                     cfg.cost_per_side, volume, cfg.max_universe) * expo
        b = simulate_holdings(close, sched, cfg.cost_per_side)
        L += [f"## Exposure {expo:g}", "", "| ledger / janela | net | CAGR | Sharpe | maxDD |", "|---|---|---|---|---|"]
        for label, lo in (("período todo", None), ("desde 12/07/2026 (pós-escolha)", CHOSEN),
                          ("últimos 12 meses", int(close.index[-1]) - 365 * DAY)):
            sel = (lambda s: s) if lo is None else (lambda s, lo=lo: s[s.index >= lo])
            L.append(row(f"A pesos constantes — {label}", sel(a)))
            L.append(row(f"B unidades (conta real) — {label}", sel(b)))
        L.append("")

    # C. the live engine vs B, at the production exposure
    first = int(np.searchsorted(close.index.to_numpy(), int(close.index[0]) + cfg.history_days * DAY))
    c_port = engine_replay(close, volume, cfg, first)
    sched = rebalance_schedule(close.iloc[first:], *args[:5], volume.iloc[first:], cfg.max_universe) * cfg.exposure
    b_port = simulate_holdings(close.iloc[first:], sched, cfg.cost_per_side)
    L += ["## Motor ao vivo (C) vs ledger de unidades (B), exposure 0,35", "",
          "Mesmo início; o motor decide com janela de 200 dias e no seu próprio calendário.", "",
          "| ledger | net | CAGR | Sharpe | maxDD |", "|---|---|---|---|---|",
          row("B unidades", b_port), row("C motor ao vivo", c_port),
          f"\nCorrelação diária B×C: {np.corrcoef(b_port, c_port)[0, 1]:.3f}", ""]

    # phases at the production exposure
    L += ["## Por fase de rebalance (exposure 0,35)", "",
          "| fase | A pós-escolha | B pós-escolha | A total | B total | A maxDD | B maxDD |", "|---|---|---|---|---|---|---|"]
    for p in range(cfg.rebalance_days):
        c2, v2 = close.iloc[p:], volume.iloc[p:]
        a = simulate(c2, cfg.lookback, cfg.rebalance_days, cfg.k, cfg.mode, cfg.btc_filter,
                     cfg.cost_per_side, v2, cfg.max_universe) * cfg.exposure
        b = simulate_holdings(c2, rebalance_schedule(c2, *args[:5], v2, cfg.max_universe) * cfg.exposure,
                              cfg.cost_per_side)
        post = lambda s: float((1 + s[s.index >= CHOSEN]).prod() - 1)
        ma, mb = metrics(a, "1d"), metrics(b, "1d")
        L.append(f"| {p} | {post(a):+.1%} | {post(b):+.1%} | {ma['net']:+.1%} | {mb['net']:+.1%} | "
                 f"{ma['maxdd']:+.1%} | {mb['maxdd']:+.1%} |")
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
