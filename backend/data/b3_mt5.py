"""
B3 futures bars (WIN/WDO) from a MetaTrader 5 terminal — research data source
for Trilha C.

Only `fetch_rates` touches the `MetaTrader5` package (Windows + a running
terminal); it is imported lazily so this module, its cache and its tests load
anywhere. Credentials come from the environment (MT5_Server / MT5_User /
MT5_Pass) and are never logged.

Time convention: the XP server stamps bars in Brasília wall-clock time. We
keep that wall clock AS IF it were UTC in `timestamp` (ms), so every
"per UTC day" feature in the codebase (VWAP reset, opening range, prior-day
levels) groups by the B3 trading day without changes. Never mix these
timestamps with real-UTC crypto bars.

Series: use the continuous "por liquidez, sem ajustes" symbols (WIN$N,
WDO$N): real traded prices, tick 5 pts / 0.5 pt. Their only artefact is a
price jump at each roll, overnight — harmless for day-trades that are flat by
the close.
"""
from __future__ import annotations

import logging
import os
import pickle
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional

import pandas as pd

logger = logging.getLogger(__name__)

COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]
TERMINAL = r"C:\Program Files\MetaTrader 5\terminal64.exe"
SESSION = ("09:00", "18:30")          # regular B3 futures session (bar open times)
CHUNK_DAYS = 30                       # a range call may not exceed the terminal's max bars


def cache_dir() -> str:
    return os.getenv("B3_CACHE_DIR") or os.path.join(
        os.path.dirname(__file__), "..", "..", ".claude", "research", "_b3cache")


# ── pure helpers ─────────────────────────────────────────────────────────
def to_bars(rates) -> pd.DataFrame:
    """MT5 `copy_rates_*` output (structured array or records) → COLUMNS.
    `time` is server seconds; volume = contracts traded (real_volume), falling
    back to tick_volume when the feed has no real volume."""
    df = pd.DataFrame(rates)
    if df.empty:
        return pd.DataFrame(columns=COLUMNS)
    vol = df["real_volume"] if "real_volume" in df and df["real_volume"].sum() > 0 else df["tick_volume"]
    out = pd.DataFrame({"timestamp": df["time"].astype("int64") * 1000,
                        "open": df["open"].astype(float), "high": df["high"].astype(float),
                        "low": df["low"].astype(float), "close": df["close"].astype(float),
                        "volume": vol.astype(float)})
    return out.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)


def in_session(df: pd.DataFrame, start: str = SESSION[0], end: str = SESSION[1]) -> pd.DataFrame:
    """Keep bars whose open time is inside the regular session (drops any
    pre-opening/auction prints), weekdays only."""
    if df.empty:
        return df
    t = pd.to_datetime(df["timestamp"], unit="ms")
    hhmm = t.dt.strftime("%H:%M")
    keep = (hhmm >= start) & (hhmm < end) & (t.dt.dayofweek < 5)
    return df[keep.to_numpy()].reset_index(drop=True)


def _month_start(d: datetime) -> datetime:
    return datetime(d.year, d.month, 1, tzinfo=timezone.utc)


def _next_month(d: datetime) -> datetime:
    return datetime(d.year + (d.month == 12), d.month % 12 + 1, 1, tzinfo=timezone.utc)


# ── MT5 access (Windows only) ────────────────────────────────────────────
_TF = {"1m": "TIMEFRAME_M1", "5m": "TIMEFRAME_M5", "15m": "TIMEFRAME_M15", "1h": "TIMEFRAME_H1"}


def connect():
    import MetaTrader5 as mt5                      # lazy: Windows + terminal only
    env = lambda k: os.getenv(k) or os.getenv(k.upper())
    login, password, server = env("MT5_User"), env("MT5_Pass"), env("MT5_Server")
    if not (login and password and server):
        raise RuntimeError("MT5_Server / MT5_User / MT5_Pass not set")
    if not mt5.initialize(path=os.getenv("MT5_TERMINAL", TERMINAL), login=int(login),
                          password=password, server=server, timeout=60_000):
        raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")
    return mt5


def fetch_rates(symbol: str, tf: str, start: datetime, end: datetime, mt5=None) -> pd.DataFrame:
    """Bars with open time in [start, end) (server wall clock), in chunks."""
    mt5 = mt5 or connect()
    mt5.symbol_select(symbol, True)
    frames, t = [], start
    while t < end:
        t2 = min(t + timedelta(days=CHUNK_DAYS), end)
        r = mt5.copy_rates_range(symbol, getattr(mt5, _TF[tf]), t, t2)
        if r is not None and len(r):
            frames.append(to_bars(r))
        t = t2
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.concat(frames).drop_duplicates("timestamp").sort_values("timestamp")
    lo, hi = int(start.timestamp() * 1000), int(end.timestamp() * 1000)
    return df[(df["timestamp"] >= lo) & (df["timestamp"] < hi)].reset_index(drop=True)


# ── month-sharded cache ──────────────────────────────────────────────────
def load(symbol: str, tf: str, start: datetime, end: datetime, root: Optional[str] = None,
         now: Optional[datetime] = None,
         fetch: Optional[Callable[[str, str, datetime, datetime], pd.DataFrame]] = None) -> pd.DataFrame:
    """Session bars in [start, end). A month that has ended is fetched once and
    cached; the current month is always refetched (it is still growing)."""
    root = root or cache_dir()
    now = now or datetime.now(timezone.utc)
    fetch = fetch or fetch_rates
    os.makedirs(root, exist_ok=True)
    safe = symbol.replace("$", "_")
    frames, m = [], _month_start(start)
    while m < end:
        nm = _next_month(m)
        path = os.path.join(root, f"{safe}_{tf}_{m:%Y-%m}.pkl")
        if os.path.exists(path):
            with open(path, "rb") as f:
                part = pickle.load(f)
        else:
            part = fetch(symbol, tf, m, nm)
            if nm <= now and not part.empty:          # finished month → immutable
                with open(path, "wb") as f:
                    pickle.dump(part, f)
        frames.append(part)
        m = nm
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.concat(frames).drop_duplicates("timestamp").sort_values("timestamp")
    lo, hi = int(start.timestamp() * 1000), int(end.timestamp() * 1000)
    df = df[(df["timestamp"] >= lo) & (df["timestamp"] < hi)]
    return in_session(df.reset_index(drop=True))
