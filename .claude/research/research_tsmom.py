# -*- coding: utf-8 -*-
"""Daily time-series trend (TSMOM) that can be SHORT — the complement to the
cross-sectional GO, which sits in cash whenever the BTC regime is off.

Pre-registered main config (decided before looking at any result):
  - universe: the 10 most liquid symbols point-in-time (30d dollar volume);
  - signal per asset: average of sign(return over 20, 60, 120 days) -> [-1, 1]
    (an ensemble of lookbacks, so no single lookback is picked in hindsight);
  - weight = signal / 10 (gross <= 1), rebalanced every 7 days;
  - cost 0.15%/side, real-account units ledger (simulate_holdings).
Everything else below is sensitivity, reported in full, not a menu to pick
from. GO needs the MAIN config to be positive in >= 5 of 6 chronological
folds with Sharpe > 0.5 — and to help where the cross-sectional cannot
(bear years) without wrecking the combination.

    python .claude/research/research_tsmom.py
"""
import io
import os
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd

from backend.data.universe import EXPANDED_UNIVERSE, build_panel
from backend.strategy.cross_sectional import metrics, rebalance_schedule, simulate_holdings

DAY = 86_400_000
COST = 0.0015
REPORT = os.path.join(os.path.dirname(__file__), "reports", "tsmom_report.md")


def tsmom_schedule(close, volume, lookbacks=(20, 60, 120), rebalance=7, top_n=10,
                   mode="long_short", only=None):
    dv = (close * volume).rolling(30, min_periods=10).mean()
    warm = max(lookbacks) + 1
    rows, idx = [], []
    for t in range(warm, len(close), rebalance):
        if only is not None:
            names = [s for s in only if pd.notna(close[s].iloc[t])]
        else:
            names = dv.iloc[t].dropna().sort_values().index[-top_n:].tolist()
        sig = pd.Series(0.0, index=close.columns)
        for s in names:
            px = close[s]
            votes = [np.sign(px.iloc[t] / px.iloc[t - L] - 1) for L in lookbacks
                     if pd.notna(px.iloc[t - L]) and px.iloc[t - L] > 0]
            if votes:
                sig[s] = float(np.mean(votes))
        if mode == "long_flat":
            sig = sig.clip(lower=0)
        elif mode == "short_flat":
            sig = sig.clip(upper=0)
        w = sig / max(len(names), 1)
        rows.append(w.to_numpy())
        idx.append(close.index[t])
    return pd.DataFrame(rows, index=idx, columns=close.columns)


def folds(port, n=6):
    parts = np.array_split(port.to_numpy(), n)
    sh = [float(p.mean() / p.std() * np.sqrt(365)) if p.std() > 0 else 0.0 for p in parts]
    return sh


def yearly(port):
    s = pd.Series(port.to_numpy(), index=pd.to_datetime(port.index, unit="ms"))
    return ((1 + s).groupby(s.index.year).prod() - 1)


def main():
    close, volume, _ = build_panel(symbols=EXPANDED_UNIVERSE, timeframe="1d", days=2200,
                                   point_in_time=True, use_cache=True, verbose=False)
    now = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)
    done = close.index.to_numpy() + DAY <= now
    close, volume = close[done], volume[done]
    xs = simulate_holdings(close, rebalance_schedule(close, 12, 12, 3, "momentum", True, volume, 15), COST)

    configs = {
        "MAIN top10 L/S ens(20,60,120) rb7": dict(),
        "top10 long/flat": dict(mode="long_flat"),
        "top10 short/flat": dict(mode="short_flat"),
        "BTC+ETH L/S": dict(only=["BTC/USDT", "ETH/USDT"]),
        "top10 L/S rb14": dict(rebalance=14),
        "top10 L/S ens(10,30,90)": dict(lookbacks=(10, 30, 90)),
        "top10 L/S só 60d": dict(lookbacks=(60,)),
    }
    L = ["# Tendência diária com vendido (TSMOM) — complemento do cross-sectional", "",
         f"Painel {pd.to_datetime(close.index[0], unit='ms'):%Y-%m-%d} → "
         f"{pd.to_datetime(close.index[-1], unit='ms'):%Y-%m-%d}, ledger de unidades, custo {COST:.2%}/lado, "
         "exposure 1,0 (Sharpe não depende da escala).", "",
         "| config | net | CAGR | Sharpe | maxDD | folds Sharpe (6) | corr c/ XS |", "|---|---|---|---|---|---|---|"]
    ports = {}
    for name, kw in configs.items():
        p = simulate_holdings(close, tsmom_schedule(close, volume, **kw), COST)
        p = p[p.index >= close.index[130]]
        ports[name] = p
        m, f = metrics(p, "1d"), folds(p)
        corr = np.corrcoef(p, xs.reindex(p.index))[0, 1]
        L.append(f"| {name} | {m['net']:+.0%} | {m['ann_ret']:+.1%} | {m['sharpe']:.2f} | {m['maxdd']:+.0%} | "
                 f"{', '.join(f'{x:.2f}' for x in f)} ({sum(x > 0 for x in f)}/6) | {corr:+.2f} |")
    main_p = ports["MAIN top10 L/S ens(20,60,120) rb7"]
    xs_p = xs.reindex(main_p.index)
    btc = close["BTC/USDT"]
    bs = pd.Series(btc.to_numpy(), index=pd.to_datetime(btc.index, unit="ms"))
    by = (bs.groupby(bs.index.year).last() / bs.groupby(bs.index.year).first() - 1)
    yt, yx = yearly(main_p), yearly(xs_p)
    combo = 0.5 * main_p + 0.5 * xs_p
    yc = yearly(combo)
    L += ["", "## Por ano: TSMOM principal vs cross-sectional vs 50/50", "",
          "| ano | BTC | TSMOM | XS | 50/50 |", "|---|---|---|---|---|"]
    for y in yt.index:
        L.append(f"| {y} | {by.get(y, np.nan):+.0%} | {yt[y]:+.1%} | {yx.get(y, np.nan):+.1%} | {yc[y]:+.1%} |")
    mx, mc, mt = metrics(xs_p, "1d"), metrics(combo, "1d"), metrics(main_p, "1d")
    L += ["", f"- XS sozinho: Sharpe {mx['sharpe']:.2f}, maxDD {mx['maxdd']:+.0%}",
          f"- TSMOM sozinho: Sharpe {mt['sharpe']:.2f}, maxDD {mt['maxdd']:+.0%}",
          f"- 50/50: Sharpe {mc['sharpe']:.2f}, maxDD {mc['maxdd']:+.0%}", ""]
    f = folds(main_p)
    go = sum(x > 0 for x in f) >= 5 and mt["sharpe"] > 0.5
    L.append(f"**Veredito da config principal: {'GO' if go else 'NO-GO'}** "
             f"(folds {sum(x > 0 for x in f)}/6, Sharpe {mt['sharpe']:.2f}).")
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
