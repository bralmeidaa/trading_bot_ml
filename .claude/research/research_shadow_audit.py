# -*- coding: utf-8 -*-
"""Accounting audit of the live shadow ledger (hunters) against 1m bars.

The shadow ledger is what the tournament, the judge's value-add and the
"no edge" verdict all rest on. Live it is updated from price snapshots of
the WebSocket stream; this recomputes every CLOSED row independently from
Binance 1m klines — same entry (the row's filled entry), same stop/target
levels, same 0.15%/side fill on exit, 24h time stop — and compares the exit
reason and the R multiple.

Expected, not errors: rows where stop and target sit inside the same 1m bar
(order unknown -> counted apart), and small R gaps because live exits fill
at the observed tick, which can be past the level.

    python .claude/research/research_shadow_audit.py
"""
import io
import json
import os
import sys
import urllib.request

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd

from backend.agent.paper_execution import COMMISSION, SLIPPAGE, fill_exit_price
from backend.data import klines

API = "https://trading.bratech.me/api/hunters/shadow?limit=100000"
C = COMMISSION + SLIPPAGE
MIN = 60_000
HOLD_MS = 24 * 3_600_000
REPORT = os.path.join(os.path.dirname(__file__), "reports", "shadow_audit_report.md")


def replay_row(row: dict, bars: pd.DataFrame) -> dict:
    d, e, stop, tgt = row["direction"], row["entry_price"], row["stop_price"], row["target_price"]
    t0 = (row["created_at"] // MIN + 1) * MIN                 # first full minute after entry
    b = bars[(bars["timestamp"] >= t0) & (bars["timestamp"] < row["created_at"] + HOLD_MS)]
    for ts, h, l, c in zip(b["timestamp"], b["high"], b["low"], b["close"]):
        hs = l <= stop if d == 1 else h >= stop
        ht = h >= tgt if d == 1 else l <= tgt
        if hs or ht:
            level, why = (stop, "stop") if hs else (tgt, "target")
            px = fill_exit_price(level, d)
            return {"reason": why, "both": bool(hs and ht), "r": (px - e) / e * d / row["stop_pct"]}
    if len(b):
        px = fill_exit_price(float(b["close"].iloc[-1]), d)
        return {"reason": "time", "both": False, "r": (px - e) / e * d / row["stop_pct"]}
    return {"reason": None, "both": False, "r": np.nan}


def main():
    with urllib.request.urlopen(API, timeout=120) as resp:
        rows = json.loads(resp.read().decode("utf-8"))["data"]["rows"]
    closed = [r for r in rows if r["status"] == "closed" and r.get("r_multiple") is not None]
    import ccxt
    ex = ccxt.binance({"enableRateLimit": True})
    lo = min(r["created_at"] for r in closed) - MIN
    hi = max(r["exit_time"] for r in closed) + 2 * MIN
    out = []
    for sym in sorted({r["symbol"] for r in closed}):
        bars = klines.load(ex, sym, "1m", lo, hi)
        for r in (x for x in closed if x["symbol"] == sym):
            rep = replay_row(r, bars)
            out.append({"hunter": r["hunter"], "decision": r["decision"], "live_reason": r["exit_reason"],
                        "live_r": r["r_multiple"], **{f"bar_{k}": v for k, v in rep.items()}})
        print(f"{sym}: {len(bars)} bars", file=sys.stderr)
    df = pd.DataFrame(out)
    clean = df[~df["bar_both"] & df["bar_reason"].notna()]
    agree = (clean["live_reason"] == clean["bar_reason"]).mean()
    L = ["# Auditoria da sombra ao vivo vs candles de 1 minuto", "",
         f"{len(df)} linhas fechadas; {int(df['bar_both'].sum())} com stop e alvo no mesmo candle "
         f"(ordem desconhecida, separadas); {int(df['bar_reason'].isna().sum())} sem candles.", "",
         f"- Motivo de saída igual (stop/alvo/tempo): **{agree:.1%}** das {len(clean)} linhas sem ambiguidade",
         f"- R médio ao vivo: **{clean['live_r'].mean():+.3f}** · R médio recalculado: **{clean['bar_r'].mean():+.3f}**",
         f"- |R ao vivo − R recalculado| mediano: {(clean['live_r'] - clean['bar_r']).abs().median():.3f}", "",
         "| caçador | n | R ao vivo | R recalculado | motivo igual |", "|---|---|---|---|---|"]
    for h, g in clean.groupby("hunter"):
        L.append(f"| {h} | {len(g)} | {g['live_r'].mean():+.3f} | {g['bar_r'].mean():+.3f} | "
                 f"{(g['live_reason'] == g['bar_reason']).mean():.0%} |")
    mism = pd.crosstab(clean["live_reason"], clean["bar_reason"])
    L += ["", "Matriz (linhas = ao vivo, colunas = candles):", "", "```", mism.to_string(), "```", ""]
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
