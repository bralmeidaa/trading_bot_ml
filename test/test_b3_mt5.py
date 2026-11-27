"""B3 / MT5 data layer — pure parts only (no MetaTrader5 import)."""
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from backend.data import b3_mt5


def _rates(times, real=True):
    n = len(times)
    rec = {"time": np.array([int(t.timestamp()) for t in times]),
           "open": np.arange(n, dtype=float) + 100, "high": np.arange(n, dtype=float) + 101,
           "low": np.arange(n, dtype=float) + 99, "close": np.arange(n, dtype=float) + 100.5,
           "tick_volume": np.full(n, 7), "spread": np.zeros(n),
           "real_volume": np.full(n, 3 if real else 0)}
    return pd.DataFrame(rec).to_records(index=False)


def _dt(*a):
    return datetime(*a, tzinfo=timezone.utc)


def test_to_bars_columns_ms_and_real_volume():
    df = b3_mt5.to_bars(_rates([_dt(2026, 11, 23, 9, 5), _dt(2026, 11, 23, 9, 0)]))
    assert list(df.columns) == b3_mt5.COLUMNS
    assert df["timestamp"].tolist() == [int(_dt(2026, 11, 23, 9, 0).timestamp() * 1000),
                                        int(_dt(2026, 11, 23, 9, 5).timestamp() * 1000)]
    assert (df["volume"] == 3).all()


def test_to_bars_falls_back_to_tick_volume():
    df = b3_mt5.to_bars(_rates([_dt(2026, 11, 23, 9, 0)], real=False))
    assert df["volume"].iloc[0] == 7


def test_in_session_drops_auction_and_weekend():
    times = [_dt(2026, 11, 23, 8, 55), _dt(2026, 11, 23, 9, 0), _dt(2026, 11, 23, 18, 25),
             _dt(2026, 11, 23, 18, 30), _dt(2026, 11, 28, 10, 0)]      # 28/11 = Saturday
    df = b3_mt5.in_session(b3_mt5.to_bars(_rates(times)))
    kept = pd.to_datetime(df["timestamp"], unit="ms").dt.strftime("%d %H:%M").tolist()
    assert kept == ["23 09:00", "23 18:25"]


def test_cache_fetches_finished_months_once(tmp_path):
    calls = []

    def fake_fetch(symbol, tf, start, end):
        calls.append(start.month)
        return b3_mt5.to_bars(_rates([start.replace(day=2, hour=10)]))

    start, end, now = _dt(2026, 9, 1), _dt(2026, 11, 15), _dt(2026, 11, 15)
    df = b3_mt5.load("WIN$N", "5m", start, end, root=str(tmp_path), now=now, fetch=fake_fetch)
    assert len(df) == 3 and calls == [9, 10, 11]
    b3_mt5.load("WIN$N", "5m", start, end, root=str(tmp_path), now=now, fetch=fake_fetch)
    assert calls == [9, 10, 11, 11]                 # only the running month again
    assert sorted(p.name for p in tmp_path.iterdir()) == ["WIN_N_5m_2026-09.pkl", "WIN_N_5m_2026-10.pkl"]
