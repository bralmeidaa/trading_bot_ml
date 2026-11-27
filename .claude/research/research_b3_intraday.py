"""Trilha C — do the intraday setups have an edge on B3 mini futures (WIN, WDO)?

Same hunters/setups as the crypto research, on 5m bars from the XP MT5 demo
(backend/data/b3_mt5.py), with B3 execution economics:
  - entry at the OPEN of the bar after the signal (like backend/replay);
  - cost per side in POINTS (1+ tick slippage + exchange fees), not % — on
    WIN a 5-pt tick on a ~180k index is ~0.003%, vs 0.15% per side in crypto;
  - stop checked before target inside a bar; a bar that opens through a level
    fills at that open;
  - day-trade only: no entries after LAST_ENTRY, everything flat at the last
    bar of the session (no overnight / roll risk).
GO rule = backend/replay/report.py (n >= 30, mean R > 0, all-but-one of 4
chronological folds positive), reported at 1x and 2x cost.

    python .claude/research/research_b3_intraday.py            # cached after 1st run
"""
import _bootstrap  # noqa: F401
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from backend.data import b3_mt5
from backend.hunters import features
from backend.hunters.base import ScanContext
from backend.hunters.strategies import OrbControl, PriorDayFalseBreak, SessionBreakout, VwapReversion
from backend.replay.report import report
from backend.replay.simulator import ReplayConfig, _candidates
from backend.strategy.intraday_setups import SetupConfig, generate_setups

START = datetime(2023, 5, 15, tzinfo=timezone.utc)       # M5 depth on the demo server
END = datetime(2026, 11, 27, tzinfo=timezone.utc)
LAST_ENTRY = "17:30"
# symbol: (points per side at 1x cost, R$ per point per contract)
#   WIN: 1 tick (5 pts) slippage + ~R$0.30 fees (=1.5 pts) + buffer -> 10 pts
#   WDO: 1 tick (0.5) slippage + ~R$1.2 fees (=0.12) + buffer      -> 1.0 pt
MARKETS = {"WIN$N": (10.0, 0.2), "WDO$N": (1.0, 10.0)}
CTX = ScanContext(min_stop_pct=0.001, max_stop_pct=0.03)  # 0.1% ~ 180 pts WIN / 5.6 pts WDO
REPORT = os.path.join(os.path.dirname(__file__), "reports", "b3_intraday_report.md")


def prepare_b3(bars: pd.DataFrame) -> pd.DataFrame:
    """features.prepare with a B3 opening range (09:00 local) and prior-day
    levels from the previous SESSION (the crypto version wants a 24h day)."""
    saved = dict(features.SESSIONS)
    features.SESSIONS.clear()
    features.SESSIONS["b3"] = 9 * 60
    try:
        df = features.prepare(bars)
    finally:
        features.SESSIONS.clear()
        features.SESSIONS.update(saved)
    daily = df.groupby("_date").agg(h=("high", "max"), l=("low", "min"))
    prev = daily.shift(1)
    df["pdh"], df["pdl"] = df["_date"].map(prev["h"]), df["_date"].map(prev["l"])
    df["_hhmm"] = df["_dt"].dt.strftime("%H:%M")
    df["_last_of_day"] = df["_date"].ne(df["_date"].shift(-1))
    return df


def simulate_b3(df: pd.DataFrame, k: int, direction: int, stop_pct: float, target_pct: float,
                cost_pts: float):
    o, h, l, c = (df[x].to_numpy(dtype=float) for x in ("open", "high", "low", "close"))
    last = df["_last_of_day"].to_numpy()
    n = len(df)
    if k + 1 >= n or last[k]:                       # signal on the closing bar: no entry
        return None
    d, entry = direction, o[k + 1]
    risk = entry * stop_pct
    stop, target = entry - d * risk, entry + d * entry * target_pct
    j = k + 1
    while True:
        if d == 1:
            if o[j] <= stop:      px, why = o[j], "stop"
            elif l[j] <= stop:    px, why = stop, "stop"
            elif o[j] >= target:  px, why = o[j], "target"
            elif h[j] >= target:  px, why = target, "target"
            else:                 px = None
        else:
            if o[j] >= stop:      px, why = o[j], "stop"
            elif h[j] >= stop:    px, why = stop, "stop"
            elif o[j] <= target:  px, why = o[j], "target"
            elif l[j] <= target:  px, why = target, "target"
            else:                 px = None
        if px is not None:
            break
        if last[j] or j + 1 >= n:
            px, why = c[j], "close"
            break
        j += 1
    pts = (px - entry) * d - 2 * cost_pts
    return {"exit_reason": why, "exit_bar": j, "pts": pts, "r": pts / risk, "risk_pts": risk}


def orb_variants():
    out = {}
    for stop_mult in (1.0, 2.0):
        for rr in (1.5, 2.0):
            out[f"orb30_s{stop_mult:g}_rr{rr:g}"] = SetupConfig(
                or_minutes=30, rr=rr, stop_atr_mult=stop_mult, allow_sessions=(), block_weekend=True)
    return out


def run_market(symbol, bars, cost_mult):
    cost_pts, _ = MARKETS[symbol]
    cost = cost_pts * cost_mult
    df = prepare_b3(bars)
    hhmm = df["_hhmm"].to_numpy()
    cfg = ReplayConfig(warmup_bars=120, cooldown_bars=12)
    trades = []

    def add(name, k, d, stop_pct, target_pct, extra=None):
        if hhmm[k] > LAST_ENTRY:
            return
        res = simulate_b3(df, k, d, stop_pct, target_pct, cost)
        if res:
            trades.append({"hunter": name, "symbol": symbol, "direction": d,
                           "bar_ts": int(df["timestamp"].iloc[k]), **res, **(extra or {})})

    for hunter in (VwapReversion(), PriorDayFalseBreak(), SessionBreakout("b3")):
        last_k = -10 ** 9
        for k, cand in _candidates(hunter, symbol, df, CTX, cfg, cfg.warmup_bars):
            if k - last_k < cfg.cooldown_bars:
                continue
            last_k = k
            add(cand.hunter, k, cand.direction, cand.stop_pct, cand.target_pct)
    # ORB grid (generate_setups on the raw bars; entry next open, B3 costs)
    raw = bars.reset_index(drop=True)
    for name, scfg in orb_variants().items():
        for st in generate_setups(raw, symbol, scfg):
            if st.bar_index < cfg.warmup_bars:
                continue
            add(name, st.bar_index, st.direction, abs(st.entry - st.stop) / st.entry,
                abs(st.target - st.entry) / st.entry)
    return trades


def main():
    days = (END - START).days * 252 / 365
    lines = [f"# Trilha C — intraday B3 (WIN/WDO) — {datetime.now():%Y-%m-%d}", "",
             f"5m bars {START:%Y-%m-%d} → {END:%Y-%m-%d} (XP MT5 demo, continuous `$N`), "
             f"day-trade only (no entry after {LAST_ENTRY}, flat at the close), entry at next open.",
             f"Cost per side: WIN {MARKETS['WIN$N'][0]:g} pts, WDO {MARKETS['WDO$N'][0]:g} pt (1x); "
             "2x shown for robustness. GO = n≥30, mean R>0, ≥3 of 4 chronological folds positive.", ""]
    summary = {}
    for symbol, (cost_pts, rs_per_pt) in MARKETS.items():
        bars = b3_mt5.load(symbol, "5m", START, END)
        print(f"{symbol}: {len(bars)} bars", file=sys.stderr)
        for mult in (1, 2):
            trades = run_market(symbol, bars, mult)
            rep = report([{**t, "exit_reason": t["exit_reason"]} for t in trades], days)
            lines += [f"## {symbol} — custo {mult}x ({cost_pts * mult:g} pts/lado)", "",
                      "| estratégia | n | /dia | R médio | acerto | folds | P(edge>0) | R$/contrato/op | veredito |",
                      "|---|---|---|---|---|---|---|---|---|"]
            for name, r in rep.items():
                sub = [t for t in trades if t["hunter"] == name]
                brl = np.mean([t["pts"] for t in sub]) * rs_per_pt if sub else float("nan")
                f = r["folds"]
                lines.append(f"| {name} | {r['n']} | {r['trades_per_day']} | {r['mean_r']} | "
                             f"{r['win_rate']} | {f['per_fold']} | {r['p_positive']} | {brl:.1f} | "
                             f"**{r['verdict']}** |")
                summary[f"{symbol}|{mult}x|{name}"] = {**{k: r[k] for k in ("n", "mean_r", "win_rate", "p_positive", "verdict")},
                                                       "folds": f["per_fold"], "brl_per_trade": round(float(brl), 2)}
            lines.append("")
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
