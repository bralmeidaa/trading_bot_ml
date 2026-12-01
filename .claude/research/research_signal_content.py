"""Do the live hunters' ENTRIES carry directional information at all?

The live shadow ledger (1.5k candidates, 17/11-01/12) loses -0.40R/trade net,
of which ~0.25-0.33R is cost (0.15%/side on a 1.2% stop) and ~-0.07R is the
gross edge. Before tuning anything, this answers the prior question on a full
year of 5m bars (same `scan` as live, via backend/replay):

  1. forward return in the trade's direction after 15m..24h (no stop/target)
     -> if this is ~0 at every horizon, no exit rule can create an edge;
  2. an exit grid (stop x original stop, target R:R, max hold), gross and at
     0.15% / 0.07% / 0.04% per side;
  3. regime splits: with vs against the BTC 24h trend, and the symbol's own
     7d trend;
  4. the student's filters (PDFB atr15 > 0.76%, NY/London short-only) on the
     whole year, not just the 40-day test window they were picked on.

Everything is reported per chronological fold (6 x ~2 months) and, for the
headline cells, per EVENT (same hunter+direction within 60 min = 1, like the
tournament). Many cells are tested -> a cell counts only if it is positive in
>= 5 of 6 folds AND at event level.

    python .claude/research/research_signal_content.py --days 365   # ~20-30 min first run
    python .claude/research/research_signal_content.py --analyze    # reuse the cache
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import _bootstrap  # noqa: F401
import argparse
import os
import pickle
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from backend.data import klines
from backend.hunters.base import ScanContext
from backend.hunters.engine import HUNTER_UNIVERSE
from backend.hunters.features import prepare
from backend.hunters.strategies import PriorDayFalseBreak, SessionBreakout, VwapReversion
from backend.replay.simulator import ReplayConfig, _candidates

HOLD = 288                                   # 24h of 5m bars
HORIZONS = {"15m": 3, "1h": 12, "4h": 48, "8h": 96, "24h": 288}
STOP_MULTS = (0.5, 1.0, 2.0, 3.0)
RRS = (1.0, 2.0, 3.0, None)                  # None = no target (time exit only)
HOLDS = {"1h": 12, "4h": 48, "24h": 288}
COSTS = {"0.15%": 0.0015, "0.07%": 0.0007, "0.04%": 0.0004}
N_FOLDS = 6
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CACHE = os.path.join(ROOT, "backend", "data", "_cache", "signal_content.pkl")
REPORT = os.path.join(os.path.dirname(__file__), "reports", "signal_content_report.md")


def hunters():
    return [VwapReversion(), SessionBreakout("london"), SessionBreakout("ny"), PriorDayFalseBreak()]


# ── collection ───────────────────────────────────────────────────────────
def collect(days: int) -> pd.DataFrame:
    import ccxt
    ex = ccxt.binance({"enableRateLimit": True})
    end = int(datetime.now(timezone.utc).timestamp() * 1000)
    start = end - days * 86_400_000
    warm = 3 * 86_400_000                      # feature history before the first signal
    cfg = ReplayConfig()
    btc = klines.load(ex, "BTC/USDT", "5m", start - 8 * 86_400_000, end)
    btc_ret = pd.Series(btc["close"].to_numpy(), index=btc["timestamp"].to_numpy())
    rows = []
    for sym in HUNTER_UNIVERSE:
        t0 = time.time()
        bars = klines.load(ex, sym, "5m", start - warm, end)
        df = prepare(bars)
        ts = df["timestamp"].to_numpy()
        o, h, l, c = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
        start_idx = max(cfg.warmup_bars, int(np.searchsorted(ts, start)))
        ctx = ScanContext(min_stop_pct=cfg.min_stop_pct, max_stop_pct=cfg.max_stop_pct)
        for hun in hunters():
            last_k = -10 ** 9
            for k, cand in _candidates(hun, sym, df, ctx, cfg, start_idx):
                if k - last_k < cfg.cooldown_bars or k + 1 + HOLD > len(df):
                    continue
                last_k = k
                e = o[k + 1]
                sl = slice(k + 1, k + 1 + HOLD)
                path = np.stack([o[sl], h[sl], l[sl], c[sl]], axis=1) / e - 1.0
                b_now = btc_ret.asof(ts[k])
                b_24 = btc_ret.asof(ts[k] - 86_400_000)
                rows.append({
                    "hunter": cand.hunter, "symbol": sym, "direction": cand.direction,
                    "bar_ts": int(ts[k]), "stop_pct": cand.stop_pct, "target_pct": cand.target_pct,
                    "btc_ret_24h": b_now / b_24 - 1 if b_24 else np.nan,
                    "sym_ret_7d": c[k] / c[max(0, k - 7 * 288)] - 1,
                    **{f"ctx_{kk}": v for kk, v in (cand.context or {}).items()
                       if isinstance(v, (int, float))},
                    "path": path.astype(np.float32),
                })
        print(f"{sym}: {len(rows)} candidates so far ({time.time() - t0:.0f}s)", file=sys.stderr)
    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    with open(CACHE, "wb") as f:
        pickle.dump(out, f)
    return out


# ── pure analysis helpers ────────────────────────────────────────────────
def signed_paths(P: np.ndarray, D: np.ndarray):
    """(N, bars, 4) raw o/h/l/c relative to entry -> signed open, worst, best,
    close in the trade's direction."""
    d = D[:, None].astype(np.float32)
    o, h, l, c = P[..., 0] * d, P[..., 1], P[..., 2], P[..., 3] * d
    worst = np.where(d > 0, l, -h)
    best = np.where(d > 0, h, -l)
    return o, worst, best, c


def exit_pct(sp, stop: np.ndarray, target, hold: int) -> np.ndarray:
    """Gross % in the trade's direction for every candidate (raw levels from
    the raw entry; stop checked before target inside a bar; a bar opening
    through a level fills at that open; else the close of the last bar)."""
    o, worst, best, c = (a[:, :hold] for a in sp)
    n = o.shape[0]
    s = stop[:, None]
    stop_hit = (o <= -s) | (worst <= -s)
    js = np.where(stop_hit.any(1), stop_hit.argmax(1), hold)
    if target is None:
        jt = np.full(n, hold)
    else:
        t = target[:, None]
        tgt_hit = (o >= t) | (best >= t)
        jt = np.where(tgt_hit.any(1), tgt_hit.argmax(1), hold)
    rows = np.arange(n)
    out = c[:, hold - 1].astype(float).copy()
    is_stop = (js < hold) & (js <= jt)
    is_tgt = (jt < hold) & ~is_stop
    jj = np.minimum(js, hold - 1)
    out[is_stop] = np.minimum(o[rows, jj], -stop)[is_stop]
    if target is not None:
        jj = np.minimum(jt, hold - 1)
        out[is_tgt] = np.maximum(o[rows, jj], target)[is_tgt]
    return out


def fold_means(df: pd.DataFrame, col: str, n_folds: int = N_FOLDS):
    edges = np.linspace(df["bar_ts"].min(), df["bar_ts"].max() + 1, n_folds + 1)
    f = np.clip(np.searchsorted(edges, df["bar_ts"].to_numpy(), side="right") - 1, 0, n_folds - 1)
    return [round(float(df[col][f == i].mean()), 3) if (f == i).any() else None for i in range(n_folds)]


def event_mean(df: pd.DataFrame, col: str, window_ms: int = 3_600_000):
    """Mean of per-event means: same hunter+direction within window_ms = one event."""
    vals = []
    for _, g in df.sort_values("bar_ts").groupby(["hunter", "direction"]):
        start, acc = None, []
        for t, v in zip(g["bar_ts"], g[col]):
            if start is None or t - start > window_ms:
                if acc:
                    vals.append(np.mean(acc))
                start, acc = t, []
            acc.append(v)
        if acc:
            vals.append(np.mean(acc))
    return len(vals), (float(np.mean(vals)) if vals else float("nan"))


def cell(df, col):
    v = df[col]
    folds = fold_means(df, col)
    ne, me = event_mean(df, col)
    pos = sum(1 for x in folds if x is not None and x > 0)
    return {"n": len(v), "mean": round(float(v.mean()), 3),
            "t": round(float(v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))), 2) if len(v) > 2 else None,
            "events": ne, "event_mean": round(me, 3), "folds": folds, "pos_folds": pos}


# ── analysis ─────────────────────────────────────────────────────────────
def analyze(df: pd.DataFrame) -> str:
    lines = [f"# Conteúdo de sinal dos caçadores — {datetime.now():%Y-%m-%d}", "",
             f"{len(df)} candidatos, {pd.to_datetime(df.bar_ts.min(), unit='ms'):%Y-%m-%d} → "
             f"{pd.to_datetime(df.bar_ts.max(), unit='ms'):%Y-%m-%d}, 15 pares, 5m, "
             f"mesmo `scan` do ao vivo; entrada na abertura da barra seguinte.", ""]
    df = df.copy()
    df["group"] = df["hunter"] + np.where(df["direction"] == 1, " long", " short")

    # 1. forward return in the trade direction, in R of the hunter's own stop
    lines += ["## 1. Retorno a favor da direção, sem stop/alvo (em R do stop original, bruto)", "",
              "| grupo | n | " + " | ".join(HORIZONS) + " | folds + (24h) |",
              "|---|---|" + "---|" * len(HORIZONS) + "---|"]
    for k, bars in HORIZONS.items():
        df[f"fwd_{k}"] = [float(p[bars - 1, 3]) * d / s for p, d, s in
                          zip(df["path"], df["direction"], df["stop_pct"])]
    for g, sub in df.groupby("group"):
        cells = [f"{sub[f'fwd_{k}'].mean():+.3f}" for k in HORIZONS]
        lines.append(f"| {g} | {len(sub)} | " + " | ".join(cells) +
                     f" | {cell(sub, 'fwd_24h')['pos_folds']}/{N_FOLDS} |")
    lines += ["", "Custo de ida e volta a 0,15%/lado num stop de 1,2% = 0,25R. "
              "Para pagar isso, o retorno a favor precisa passar de +0,25R.", ""]

    # 2. exit grid
    lines += ["## 2. Grade de saída (R líquido, média por trade)", "",
              "stop = múltiplo do stop original; alvo em R; hold máximo. Só células com n ≥ 200.", ""]
    grid_rows = []
    for g, sub in df.groupby("group"):
        if len(sub) < 200:
            continue
        sp = signed_paths(np.stack(sub["path"].to_list()), sub["direction"].to_numpy())
        S = sub["stop_pct"].to_numpy()
        for sm in STOP_MULTS:
            for rr in RRS:
                for hn, hb in HOLDS.items():
                    gross = exit_pct(sp, S * sm, None if rr is None else rr * S * sm, hb)
                    risk = S * sm
                    rec = {"group": g, "stop_x": sm, "rr": rr or "-", "hold": hn,
                           "gross_r": float(np.mean(gross / risk))}
                    for cn, cv in COSTS.items():
                        rec[cn] = float(np.mean((gross - 2 * cv) / risk))
                    grid_rows.append(rec)
    grid = pd.DataFrame(grid_rows)
    best = grid.sort_values("0.07%", ascending=False).groupby("group").head(3)
    lines += ["Top 3 por grupo (ordenado pelo líquido a 0,07%/lado):", "",
              "| grupo | stop× | R:R | hold | bruto | 0,15% | 0,07% | 0,04% |", "|---|---|---|---|---|---|---|---|"]
    for _, r in best.iterrows():
        lines.append(f"| {r.group} | {r.stop_x:g} | {r.rr} | {r.hold} | {r.gross_r:+.3f} | "
                     f"{r['0.15%']:+.3f} | {r['0.07%']:+.3f} | {r['0.04%']:+.3f} |")
    lines += ["", f"Células testadas: {len(grid)}. O melhor de muitas células é otimista por construção.", ""]

    # 3. regime
    df["with_btc"] = np.sign(df["btc_ret_24h"]) == df["direction"]
    df["with_own7d"] = np.sign(df["sym_ret_7d"]) == df["direction"]
    sp_all = signed_paths(np.stack(df["path"].to_list()), df["direction"].to_numpy())
    S_all = df["stop_pct"].to_numpy()
    df["net_base"] = (exit_pct(sp_all, S_all, df["target_pct"].to_numpy(), HOLD) - 2 * COSTS["0.15%"]) / S_all
    df["net_007"] = df["net_base"] + 2 * (COSTS["0.15%"] - COSTS["0.07%"]) / df["stop_pct"]
    lines += ["## 3. Regime (saída original: stop 1×, alvo do caçador, 24h)", "",
              "| grupo | regime | n | R 0,15% | R 0,07% | t | eventos | R evento 0,07% | folds+ (0,07%) |",
              "|---|---|---|---|---|---|---|---|---|"]
    for g, sub in df.groupby("group"):
        for name, mask in (("todos", np.ones(len(sub), bool)), ("a favor BTC 24h", sub["with_btc"]),
                           ("contra BTC 24h", ~sub["with_btc"]), ("a favor 7d próprio", sub["with_own7d"]),
                           ("contra 7d próprio", ~sub["with_own7d"])):
            s2 = sub[np.asarray(mask)]
            if len(s2) < 30:
                continue
            a, b = cell(s2, "net_base"), cell(s2, "net_007")
            lines.append(f"| {g} | {name} | {a['n']} | {a['mean']:+.3f} | {b['mean']:+.3f} | {b['t']} | "
                         f"{b['events']} | {b['event_mean']:+.3f} | {b['pos_folds']}/{N_FOLDS} |")
    lines.append("")

    # 4. student filters over the whole year
    lines += ["## 4. Filtros do estudante no ano inteiro (saída original)", "",
              "| filtro | n | R 0,15% | R 0,07% | eventos | R evento 0,07% | folds (0,07%) |", "|---|---|---|---|---|---|---|"]
    tests = {
        "PDFB atr15 > 0,76% (PDFB~v1)": (df.hunter == "prior_day_false_break") & (df.get("ctx_atr15_pct", 0) > 0.007601),
        "PDFB todos": df.hunter == "prior_day_false_break",
        "NY só short (NY~v1)": (df.hunter == "session_breakout_ny") & (df.direction == -1),
        "Londres só short": (df.hunter == "session_breakout_london") & (df.direction == -1),
        "NY+Londres short a favor BTC": df.hunter.str.startswith("session_breakout") & (df.direction == -1) & df.with_btc,
    }
    for name, mask in tests.items():
        s2 = df[np.asarray(mask, dtype=bool)]
        if len(s2) < 30:
            continue
        a, b = cell(s2, "net_base"), cell(s2, "net_007")
        lines.append(f"| {name} | {a['n']} | {a['mean']:+.3f} | {b['mean']:+.3f} | {b['events']} | "
                     f"{b['event_mean']:+.3f} | {b['folds']} |")
    lines.append("")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--analyze", action="store_true", help="reuse the cached candidates")
    args = ap.parse_args()
    if args.analyze and os.path.exists(CACHE):
        with open(CACHE, "rb") as f:
            df = pickle.load(f)
    else:
        df = collect(args.days)
    text = analyze(df)
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main()
