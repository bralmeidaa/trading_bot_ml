"""
Cross-sectional momentum portfolio engine (Phase 3 — paper trading).

Fully automated daily portfolio: ranks the universe by relative momentum,
holds a market-neutral basket (long top-k / short bottom-k), rebalances every
`rebalance_days`, marks-to-market between rebalances, persists its state and
equity, and trips a kill-switch on drawdown.

Decision logic is the VALIDATED core in backend.strategy.cross_sectional
(docs/STRATEGY_THESIS.md). I/O (price fetch) runs off the event loop via
asyncio.to_thread so it never stalls the API server sharing the loop.

Accounting (2026-12 audit) is a real-account ledger, not a weight ledger:
  - a rebalance trades to `weight × equity / price` UNITS (shorts negative)
    at the current price, paying cost on the traded notional;
  - equity = cash + Σ units × last known price, so weights drift between
    rebalances exactly like a held position, independent of the mark cadence;
  - a symbol whose price fetch fails keeps its last known price — its P&L is
    picked up in full on the next successful mark, never dropped;
  - decisions use COMPLETED daily bars only, and rebalances run on a UTC date
    calendar (`rebalance_days` after the last one), so a restart neither
    shifts the schedule nor re-trades the book;
  - the whole state is saved to `state_path` (JSON, atomic) after every cycle
    and restored on start — a redeploy continues the same paper account.

Pure methods (compute_weights, mark_to_market, apply_rebalance, rebalance_due,
killswitch_tripped, to_dict/from_dict) take data as arguments and are
unit-tested without network.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional

import pandas as pd

from backend.strategy.cross_sectional import (
    momentum_signal, btc_regime, target_weights, DEFAULT_COST_PER_SIDE,
)

logger = logging.getLogger(__name__)

DAY_MS = 86_400_000


@dataclass
class PortfolioConfig:
    universe: List[str]
    timeframe: str = "1d"
    lookback: int = 12            # bars for the momentum signal
    rebalance_days: int = 12      # rebalance cadence (in bars)
    k: int = 3                    # legs per side (long k / short k)
    mode: str = "momentum"
    btc_filter: bool = True
    max_universe: int = 15        # liquidity cap (top-N by trailing volume)
    total_capital: float = 1200.0
    # Static exposure fraction (0..1) scaling all target weights. Validated
    # (research_daily_margin/riskoverlay, 6y): full exposure = ~-69% maxDD; a
    # constant fraction scales DD & return ~linearly while PRESERVING the Sharpe
    # (0.76 full / ~1.0 OOS). Dynamic vol targeting was tested and REJECTED — it
    # destroyed the OOS edge (Sharpe→0.04) via churn + backward-looking de-lever.
    # 0.35 → ~-27% maxDD (full) / ~-21% (OOS), CAGR ~+15.6% (conservative choice).
    exposure: float = 0.35
    cost_per_side: float = DEFAULT_COST_PER_SIDE
    max_drawdown_kill: float = 0.35   # backstop; rarely fires at exposure 0.35
    mark_interval_sec: int = 3600     # mark-to-market cadence (live loop)
    history_days: int = 200           # history window to fetch (> build_panel min_bars)
    paper_trading: bool = True


@dataclass
class PortfolioState:
    units: Dict[str, float] = field(default_factory=dict)        # signed quantities
    cash: float = 0.0
    last_prices: Dict[str, float] = field(default_factory=dict)
    weights: Dict[str, float] = field(default_factory=dict)      # targets of the last rebalance
    equity: float = 0.0
    peak_equity: float = 0.0
    halted: bool = False
    rebalances: int = 0
    last_rebalance_ms: Optional[int] = None


def _utc_day(ms: int) -> int:
    return int(ms // DAY_MS)


class CrossSectionalPortfolioEngine:
    """Paper-trading portfolio engine. API-compatible read attributes exposed."""

    def __init__(self, config: PortfolioConfig, exchange=None,
                 equity_repo=None, daily_repo=None, state_path: Optional[str] = None):
        self.config = config
        self.state = PortfolioState(cash=config.total_capital, equity=config.total_capital,
                                    peak_equity=config.total_capital)
        self.exchange = exchange
        self.equity_repo = equity_repo
        self.daily_repo = daily_repo
        self.state_path = state_path
        self.system_start_time = datetime.now()
        self.equity_curve: List[dict] = []
        self.trade_history: List[dict] = []   # rebalance legs as trade records
        self._last_reset_date = datetime.now(timezone.utc).date()
        self._daily_start_equity = config.total_capital

    # ── API-compatible read properties ──────────────────────────────────
    @property
    def total_pnl(self) -> float:
        return self.state.equity - self.config.total_capital

    @property
    def daily_pnl(self) -> float:
        return self.state.equity - self._daily_start_equity

    def current_weights(self) -> Dict[str, float]:
        """Live weights = units × last price / equity (they drift between rebalances)."""
        st = self.state
        if st.equity <= 0:
            return {}
        return {s: u * st.last_prices.get(s, 0.0) / st.equity for s, u in st.units.items()}

    def positions(self) -> List[dict]:
        st = self.state
        out = []
        for s, w in sorted(self.current_weights().items(), key=lambda x: -x[1]):
            if abs(w) <= 1e-9:
                continue
            out.append({"symbol": s, "weight": round(w, 4),
                        "target_weight": round(st.weights.get(s, 0.0), 4),
                        "side": "long" if w > 0 else "short",
                        "units": st.units[s], "price": st.last_prices.get(s),
                        "notional": round(abs(w) * st.equity, 2)})
        return out

    # ── Pure logic (unit-tested, no I/O) ────────────────────────────────
    def compute_weights(self, close: pd.DataFrame, volume: pd.DataFrame = None) -> pd.Series:
        """Target weights from the latest bar's signal (validated core)."""
        c = self.config
        if len(close) < c.lookback + 2:
            return pd.Series(0.0, index=close.columns)
        sig = momentum_signal(close, c.lookback, c.mode).iloc[-1]
        if c.btc_filter and not bool(btc_regime(close, c.lookback).iloc[-1]):
            return pd.Series(0.0, index=close.columns)   # regime off → flat
        liq = None
        if volume is not None:
            liq = (close * volume).rolling(30, min_periods=5).mean().iloc[-1]
        # Static exposure sizing: scale the market-neutral weights by the (0..1)
        # exposure fraction. Preserves neutrality & ranking; dials DD/return.
        return target_weights(sig, c.k, liq, c.max_universe) * c.exposure

    def _value(self) -> float:
        st = self.state
        return st.cash + sum(u * st.last_prices.get(s, 0.0) for s, u in st.units.items())

    def mark_to_market(self, prices: Dict[str, float]) -> float:
        """Revalue the held units. Symbols missing from `prices` keep their last
        known price. Returns the return since the previous mark."""
        st = self.state
        before = st.equity
        st.last_prices.update({s: float(p) for s, p in prices.items() if p and p > 0})
        st.equity = self._value()
        st.peak_equity = max(st.peak_equity, st.equity)
        return st.equity / before - 1.0 if before > 0 else 0.0

    def apply_rebalance(self, new_weights: pd.Series, prices: Optional[Dict[str, float]] = None,
                        now_ms: Optional[int] = None) -> List[dict]:
        """Trade to the new target weights at `prices` (default: last known),
        charging cost on the traded notional. A symbol without any price is
        not traded (a held one stays as is)."""
        st = self.state
        if prices:
            st.last_prices.update({s: float(p) for s, p in prices.items() if p and p > 0})
        equity = self._value()
        targets: Dict[str, float] = {}
        for sym, w in new_weights.items():
            if abs(w) > 1e-12:
                p = st.last_prices.get(sym)
                if p:
                    targets[sym] = float(w) * equity / p
                else:
                    logger.warning(f"rebalance: no price for {sym}, leg skipped")
        for sym in list(st.units):
            if sym not in targets and not st.last_prices.get(sym):
                targets[sym] = st.units[sym]                  # cannot trade without a price
        legs, traded = [], 0.0
        for sym in set(targets) | set(st.units):
            old_u, new_u = st.units.get(sym, 0.0), targets.get(sym, 0.0)
            du = new_u - old_u
            if abs(du) <= 1e-15:
                continue
            p = st.last_prices[sym]
            st.cash -= du * p
            traded += abs(du) * p
            legs.append({"id": f"{sym}_{int(time.time() * 1000)}", "symbol": sym,
                         "units": du, "price": p, "notional": round(abs(du) * p, 2),
                         "side": "buy" if du > 0 else "sell",
                         "time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
                         "rebalance": st.rebalances + 1})
        st.cash -= traded * self.config.cost_per_side
        st.units = {s: u for s, u in targets.items() if abs(u) > 1e-15}
        st.weights = {s: float(w) for s, w in new_weights.items() if abs(w) > 1e-9}
        st.equity = self._value()
        st.peak_equity = max(st.peak_equity, st.equity)
        st.rebalances += 1
        st.last_rebalance_ms = int(now_ms if now_ms is not None else time.time() * 1000)
        return legs

    def rebalance_due(self, now_ms: int) -> bool:
        """First run, or `rebalance_days` UTC dates after the last rebalance."""
        last = self.state.last_rebalance_ms
        return last is None or _utc_day(now_ms) - _utc_day(last) >= self.config.rebalance_days

    def killswitch_tripped(self) -> bool:
        st = self.state
        if st.peak_equity <= 0:
            return False
        dd = (st.peak_equity - st.equity) / st.peak_equity
        return dd >= self.config.max_drawdown_kill

    # ── persistence ─────────────────────────────────────────────────────
    def to_dict(self) -> dict:
        return {"state": asdict(self.state), "daily_start_equity": self._daily_start_equity,
                "last_reset_date": self._last_reset_date.isoformat(),
                "total_capital": self.config.total_capital}

    def from_dict(self, d: dict) -> None:
        s = d["state"]
        self.state = PortfolioState(**{k: s[k] for k in PortfolioState.__dataclass_fields__ if k in s})
        self._daily_start_equity = d.get("daily_start_equity", self.state.equity)
        try:
            self._last_reset_date = datetime.fromisoformat(d["last_reset_date"]).date()
        except Exception:
            pass

    def save_state(self) -> None:
        if not self.state_path:
            return
        try:
            os.makedirs(os.path.dirname(self.state_path) or ".", exist_ok=True)
            tmp = self.state_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.to_dict(), f)
            os.replace(tmp, self.state_path)
        except Exception as exc:
            logger.warning(f"portfolio: could not save state: {exc}")

    def restore(self) -> bool:
        """Load the saved paper account, if any. True when restored."""
        if not self.state_path or not os.path.exists(self.state_path):
            return False
        try:
            with open(self.state_path, encoding="utf-8") as f:
                self.from_dict(json.load(f))
            logger.info(f"portfolio: restored equity ${self.state.equity:.2f}, "
                        f"{len(self.state.units)} positions, {self.state.rebalances} rebalances")
            return True
        except Exception as exc:
            logger.warning(f"portfolio: state file unreadable, starting fresh: {exc}")
            return False

    # ── Live loop (I/O via to_thread) ───────────────────────────────────
    async def start(self):
        logger.info(f"🚀 Cross-sectional portfolio engine starting "
                    f"({'PAPER' if self.config.paper_trading else 'LIVE'}, "
                    f"{len(self.config.universe)} symbols, rebalance every "
                    f"{self.config.rebalance_days} days)")
        if self.state.halted:
            logger.critical("🛑 Portfolio kill-switch is latched in the saved state — not trading. "
                            f"Reset 'halted' in {self.state_path} to resume.")
        try:
            while not self.state.halted:
                await self._cycle()
                await asyncio.sleep(self.config.mark_interval_sec)
        except asyncio.CancelledError:
            logger.info("Portfolio engine cancelled")
            self.save_state()
        except Exception as exc:
            logger.critical(f"💥 Portfolio engine error: {exc}")

    async def _cycle(self):
        self._check_daily_reset()
        prices = await asyncio.to_thread(self._fetch_spot_prices)
        if prices:
            self.mark_to_market(prices)
            self._record_equity()
        now_ms = int(time.time() * 1000)
        if self.rebalance_due(now_ms):
            await self._do_rebalance(prices, now_ms)
        if self.killswitch_tripped():
            logger.critical(f"🛑 Kill-switch: drawdown ≥ {self.config.max_drawdown_kill:.0%}. Halting.")
            self.state.halted = True
        self.save_state()

    async def _do_rebalance(self, prices: Dict[str, float], now_ms: int):
        close, volume = await asyncio.to_thread(self._fetch_panel)
        if close is None or close.empty:
            logger.warning("Rebalance skipped — no panel data")
            return
        done = close.index.to_numpy() + DAY_MS <= now_ms        # completed daily bars only
        close, volume = close[done], (volume[done] if volume is not None else None)
        weights = self.compute_weights(close, volume)
        legs = self.apply_rebalance(weights, prices, now_ms=now_ms)
        self.trade_history.extend(legs)
        logger.info(f"⚖️ Rebalance #{self.state.rebalances}: {len(legs)} legs, "
                    f"equity ${self.state.equity:.2f}, positions={len(self.state.units)}")
        self._log_snapshot(weights)

    # ── I/O helpers ─────────────────────────────────────────────────────
    def _fetch_spot_prices(self) -> Dict[str, float]:
        if self.exchange is None:
            return {}
        try:
            tickers = self.exchange.fetch_tickers(self.config.universe)
            return {s: float(t["last"]) for s, t in tickers.items() if t and t.get("last")}
        except Exception as exc:
            logger.warning(f"fetch_tickers failed ({exc}); falling back to one by one")
        out = {}
        for sym in self.config.universe:
            try:
                out[sym] = float(self.exchange.fetch_ticker(sym)["last"])
            except Exception:
                pass
        return out

    def _fetch_panel(self):
        try:
            from backend.data.universe import build_panel
            # min_bars must be small enough for the live window (history_days of
            # DAILY bars) — the build_panel default (200) would drop every symbol.
            close, volume, _ = build_panel(
                symbols=self.config.universe, timeframe=self.config.timeframe,
                days=self.config.history_days, point_in_time=True,
                use_cache=False, verbose=False,
                min_bars=max(self.config.lookback * 4, 60))
            return close, volume
        except Exception as exc:
            logger.error(f"Panel fetch failed: {exc}")
            return None, None

    def _record_equity(self):
        self.equity_curve.append({
            "timestamp": int(time.time() * 1000),
            "equity": self.state.equity,
            "total_pnl": self.total_pnl,
            "daily_pnl": self.daily_pnl,
            "positions": len(self.state.units),
        })
        if len(self.equity_curve) > 1000:
            self.equity_curve = self.equity_curve[-1000:]
        if self.equity_repo:
            try:
                self.equity_repo.save(self.state.equity, self.total_pnl,
                                      self.daily_pnl, len(self.state.units))
            except Exception:
                pass

    def _check_daily_reset(self):
        today = datetime.now(timezone.utc).date()
        if today != self._last_reset_date:
            if self.daily_repo:
                try:
                    self.daily_repo.save(self._last_reset_date.isoformat(),
                                         self.daily_pnl, self.state.rebalances, 0, 0)
                except Exception:
                    pass
            self._daily_start_equity = self.state.equity
            self._last_reset_date = today

    def _log_snapshot(self, weights: pd.Series):
        longs = [s for s, w in weights.items() if w > 0]
        shorts = [s for s, w in weights.items() if w < 0]
        logger.info(f"SNAPSHOT [portfolio] equity=${self.state.equity:.2f} "
                    f"dd={(self.state.peak_equity - self.state.equity)/max(self.state.peak_equity,1e-9):.1%} "
                    f"| long={longs} short={shorts}")
