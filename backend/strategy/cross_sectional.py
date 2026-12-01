"""
Cross-sectional momentum strategy — pure, testable core.

Validated (docs/STRATEGY_THESIS.md): daily, market-neutral long top-k / short
bottom-k by relative momentum, BTC-EMA regime filter, point-in-time liquidity
universe. GO out-of-sample (Sharpe ~1.87, 4/4 folds, survivorship-aware,
cost-robust to 0.40%/side).

This module holds the pure functions (no I/O) so they can be unit-tested and
reused by the research harness and (Phase 3) the live portfolio engine.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_COST_PER_SIDE = 0.0015   # 0.15% commission+slippage per side
BARS_PER_YEAR = {"15m": 35040, "30m": 17520, "1h": 8760, "2h": 4380,
                 "4h": 2190, "1d": 365}


def target_weights(sig_row: pd.Series, k: int,
                   liquidity_row: pd.Series = None, max_universe: int = 15) -> pd.Series:
    """
    Given a signal row (one value per symbol, NaN = not eligible), return the
    market-neutral target weights: +1/k on the top-k, -1/k on the bottom-k.

    Point-in-time liquidity cap: if liquidity_row given and the eligible set is
    larger than max_universe, keep only the top max_universe by liquidity before
    ranking — mimics trading only what was liquid at that date.
    """
    w = pd.Series(0.0, index=sig_row.index)
    s = sig_row.dropna()
    if liquidity_row is not None and len(s) > max_universe:
        liq = liquidity_row.reindex(s.index).dropna()
        if len(liq) >= 2 * k:
            s = s.reindex(liq.sort_values().index[-max_universe:]).dropna()
    if len(s) < 2 * k:
        return w
    ranked = s.sort_values()
    w[ranked.index[-k:]] = 1.0 / k     # longs = winners (highest signal)
    w[ranked.index[:k]] = -1.0 / k     # shorts = losers (lowest signal)
    return w


def momentum_signal(close: pd.DataFrame, lookback: int, mode: str = "momentum") -> pd.DataFrame:
    """Trailing return over `lookback`. reversal mode negates it."""
    sig = close / close.shift(lookback) - 1.0
    return -sig if mode == "reversal" else sig


def btc_regime(close: pd.DataFrame, lookback: int) -> pd.Series:
    """Trend-on when BTC fast EMA > slow EMA. All-True if BTC absent."""
    if "BTC/USDT" not in close.columns:
        return pd.Series(True, index=close.index)
    btc = close["BTC/USDT"]
    return btc.ewm(span=max(2, lookback)).mean() > btc.ewm(span=max(4, lookback * 5)).mean()


def realized_vol(port: pd.Series, lookback: int = 30, bpy: int = 365) -> pd.Series:
    """Trailing annualized volatility of a per-bar return series."""
    return port.rolling(lookback, min_periods=max(5, lookback // 3)).std() * np.sqrt(bpy)


def vol_target_scale(port: pd.Series, target_vol: float, lookback: int = 30,
                     max_lev: float = 1.5) -> pd.Series:
    """
    Exposure multiplier that scales a strategy toward a target annualized vol:
    scale = clip(target_vol / trailing_realized_vol, 0, max_lev). Principled risk
    overlay — does NOT touch the signal, only de-/re-levers. Returns the raw
    (unlagged) per-bar scale; callers must lag it (use vol known at decision time).
    """
    rv = realized_vol(port, lookback)
    return (target_vol / rv).clip(0.0, max_lev).replace([np.inf, -np.inf], 0.0).fillna(0.0)


def rebalance_schedule(close: pd.DataFrame, lookback: int, rebalance: int, k: int,
                       mode: str = "momentum", btc_filter: bool = True,
                       volume: pd.DataFrame = None, max_universe: int = 15,
                       regime_override: pd.Series | None = None,
                       extra_signal: pd.DataFrame | None = None,
                       extra_weight: float = 0.0) -> pd.DataFrame:
    """Target weights decided at each rebalance bar (rows = those bars' index
    values, from bar `lookback` every `rebalance` bars). The decision at bar t
    uses only data up to and including bar t's close."""
    n = len(close)
    sig = momentum_signal(close, lookback, mode)
    if extra_signal is not None and extra_weight:
        sig = sig + extra_weight * extra_signal.reindex_like(sig).fillna(0.0)
    qvol = (close * volume).rolling(30, min_periods=5).mean() if volume is not None else None
    if regime_override is not None:
        regime_on = regime_override.reindex(close.index).fillna(False).astype(bool)
    else:
        regime_on = btc_regime(close, lookback) if btc_filter else pd.Series(True, index=close.index)
    rows, idx = [], []
    for t in range(lookback, n, rebalance):
        if regime_on.iloc[t]:
            liq = qvol.iloc[t] if qvol is not None else None
            new_w = target_weights(sig.iloc[t], k, liq, max_universe)
        else:
            new_w = pd.Series(0.0, index=close.columns)
        rows.append(new_w.to_numpy(dtype=float))
        idx.append(close.index[t])
    return pd.DataFrame(rows, index=idx, columns=close.columns)


def simulate_holdings(close: pd.DataFrame, schedule: pd.DataFrame,
                      cost: float = DEFAULT_COST_PER_SIDE) -> pd.Series:
    """
    Independent real-account ledger for the same decisions: at each rebalance
    bar the book trades to `w × equity / close` UNITS at that close (cost on the
    traded notional), then holds those units untouched until the next
    rebalance — weights drift with prices, shorts are negative units, and
    equity = cash + Σ units × price. A missing price is carried at the last
    known one (a symbol without any price is never traded).

    Returns per-bar equity returns on the same index as `close`. Compare with
    simulate(), whose constant-weight convention re-weights for free every bar.
    """
    px = close.ffill()
    cols = close.columns
    sched = schedule.reindex(columns=cols).fillna(0.0)
    sched_rows = {ts: sched.loc[ts].to_numpy(dtype=float) for ts in sched.index}
    units = np.zeros(len(cols))
    cash, prev_eq = 1.0, 1.0
    out = np.zeros(len(close))
    P = px.to_numpy(dtype=float)
    for i, ts in enumerate(close.index):
        p = np.nan_to_num(P[i], nan=0.0)
        eq = cash + float(units @ p)
        w = sched_rows.get(ts)
        if w is not None:
            w = np.where(p > 0, w, 0.0)
            held_no_price = (p <= 0) & (units != 0)
            target = np.where(p > 0, w * eq / np.where(p > 0, p, 1.0), 0.0)
            target[held_no_price] = units[held_no_price]
            trade = target - units
            cash -= float(trade @ p) + float(np.abs(trade) @ p) * cost
            units = target
            eq = cash + float(units @ p)
        out[i] = eq / prev_eq - 1.0 if prev_eq != 0 else 0.0
        prev_eq = eq
    return pd.Series(out, index=close.index)


def simulate(close: pd.DataFrame, lookback: int, rebalance: int, k: int,
             mode: str = "momentum", btc_filter: bool = True,
             cost: float = DEFAULT_COST_PER_SIDE, volume: pd.DataFrame = None,
             max_universe: int = 15, target_vol: float | None = None,
             vol_lookback: int = 30, max_lev: float = 1.5,
             regime_override: pd.Series | None = None,
             extra_signal: pd.DataFrame | None = None,
             extra_weight: float = 0.0) -> pd.Series:
    """
    Simulate the market-neutral cross-sectional portfolio. Returns per-bar net
    return series. No look-ahead: weights set at rebalance bar t use signal at t,
    portfolio return at t+1 uses weights from t (shift).

    regime_override (bool series over close.index): if given, use it as the
    trend-on gate instead of the built-in BTC-EMA filter (btc_filter ignored).
    Used by regime research to test alternative filters. None = default behavior.

    extra_signal / extra_weight: optional additional per-symbol signal (e.g.
    funding rate, open interest, cross-asset regime — anything z-scored to a
    comparable scale) blended into the ranking signal as
    `sig = momentum_signal + extra_weight * extra_signal` before ranking. The
    caller is responsible for point-in-time correctness of extra_signal (no
    look-ahead) — this hook only combines, it doesn't shift anything extra.
    extra_weight=0.0 (default) or extra_signal=None leaves behavior unchanged.
    Used by research_intraday_v2_features.py.

    target_vol (annualized, e.g. 0.10): if set, applies a volatility-targeting
    overlay — a DAILY exposure scale clip(target_vol/trailing_vol, 0, max_lev) is
    folded into the weights and P&L + turnover are recomputed honestly (the daily
    re-scaling cost is charged). Reacts next-day (not just at rebalance), which is
    what actually controls drawdown. None = full exposure (unchanged).
    """
    rets = close.pct_change(fill_method=None).fillna(0.0)
    n, m = close.shape
    if m < 2 * k + 1 or n < lookback + rebalance + 5:
        return pd.Series(dtype=float)

    sched = rebalance_schedule(close, lookback, rebalance, k, mode, btc_filter, volume,
                               max_universe, regime_override, extra_signal, extra_weight)
    weights = sched.reindex(close.index).ffill().fillna(0.0)
    turnover = sched.diff().abs().sum(axis=1)
    turnover.iloc[0] = sched.iloc[0].abs().sum()
    turnover = turnover.reindex(close.index).fillna(0.0)

    # Constant-weight convention: between rebalances the book is treated as if
    # it were reset to the target weights every bar (free daily re-weighting).
    # simulate_holdings() below is the real-account check (units drift).
    port = (weights.shift(1).fillna(0.0) * rets).sum(axis=1)
    port = port - turnover * cost
    if not target_vol:
        return port

    # Vol-target overlay: a DAILY exposure scale (from the base strategy's trailing
    # vol, lagged → no look-ahead) is folded into the weights; P&L and turnover are
    # recomputed so the daily re-scaling cost is charged honestly.
    scale = vol_target_scale(port, target_vol, vol_lookback, max_lev).shift(1).fillna(0.0)
    sw = weights.mul(scale, axis=0)
    sw_turnover = sw.diff().abs().sum(axis=1)
    sw_turnover.iloc[0] = sw.iloc[0].abs().sum()
    return (sw.shift(1).fillna(0.0) * rets).sum(axis=1) - sw_turnover * cost


def metrics(port: pd.Series, timeframe: str = "1d") -> dict:
    """Performance metrics from a per-bar return series."""
    if port is None or len(port) == 0 or port.abs().sum() == 0:
        return dict(n=0, ann_ret=0.0, sharpe=0.0, maxdd=0.0, net=0.0)
    bpy = BARS_PER_YEAR.get(timeframe, 8760)
    mean, std = port.mean(), port.std()
    sharpe = float(mean / std * np.sqrt(bpy)) if std > 0 else 0.0
    equity = (1 + port).cumprod()
    net = float(equity.iloc[-1] - 1)
    ann = float((1 + net) ** (bpy / len(port)) - 1)
    roll_max = equity.cummax()
    maxdd = float(((equity - roll_max) / roll_max).min())
    return dict(n=len(port), ann_ret=ann, sharpe=sharpe, maxdd=maxdd, net=net)


def walk_forward(close: pd.DataFrame, timeframe: str, n_folds: int, lookback: int,
                 rebalance: int, k: int, mode: str = "momentum", btc_filter: bool = True,
                 cost: float = DEFAULT_COST_PER_SIDE, volume: pd.DataFrame = None,
                 max_universe: int = 15, target_vol: float | None = None) -> dict | None:
    """Out-of-sample walk-forward over contiguous folds; aggregate + per-fold Sharpe."""
    n = len(close)
    fold = n // (n_folds + 1)
    sharpes, ports = [], []
    for f in range(1, n_folds + 1):
        seg = close.iloc[f * fold:(f + 1) * fold]
        vseg = volume.iloc[f * fold:(f + 1) * fold] if volume is not None else None
        if len(seg) < lookback + rebalance + 5:
            continue
        p = simulate(seg, lookback, rebalance, k, mode, btc_filter, cost, vseg,
                     max_universe, target_vol=target_vol)
        if len(p):
            sharpes.append(metrics(p, timeframe)["sharpe"])
            ports.append(p)
    if not ports:
        return None
    agg = metrics(pd.concat(ports), timeframe)
    agg["fold_sharpes"] = sharpes
    agg["pos_folds"] = sum(1 for s in sharpes if s > 0)
    agg["n_folds"] = len(sharpes)
    return agg
