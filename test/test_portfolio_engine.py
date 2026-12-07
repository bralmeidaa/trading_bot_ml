"""
Unit tests for the cross-sectional portfolio engine (paper trading).
Tests the pure logic (no network): weight computation, mark-to-market,
rebalance cost, kill-switch, market-neutrality.
"""
import numpy as np
import pandas as pd
import pytest

from backend.strategy.portfolio_engine import (
    CrossSectionalPortfolioEngine, PortfolioConfig,
)

SYMS = ["BTC/USDT"] + [f"C{i}" for i in range(7)]


def _engine(**kw):
    cfg = PortfolioConfig(universe=SYMS, lookback=10, rebalance_days=12, k=2,
                          btc_filter=False, total_capital=1000.0, **kw)
    return CrossSectionalPortfolioEngine(cfg)


def _panel(n=60, seed=1):
    rng = np.random.default_rng(seed)
    drifts = np.linspace(-0.01, 0.01, len(SYMS))   # C-low worst, last best
    cols = {s: 100 * np.exp(np.cumsum(rng.normal(drifts[j], 0.01, n)))
            for j, s in enumerate(SYMS)}
    idx = np.arange(n) * 86400000
    close = pd.DataFrame(cols, index=idx)
    vol = pd.DataFrame(1e6, index=idx, columns=SYMS)
    return close, vol


class TestComputeWeights:
    def test_market_neutral(self):
        eng = _engine()
        close, vol = _panel()
        w = eng.compute_weights(close, vol)
        assert w.sum() == pytest.approx(0.0, abs=1e-9)
        assert (w > 0).sum() == 2 and (w < 0).sum() == 2   # k=2 each side

    def test_exposure_scales_gross_preserves_neutrality(self):
        """Static exposure fraction scales gross book linearly, keeps net ~0."""
        close, vol = _panel()
        full = _engine(exposure=1.0).compute_weights(close, vol)
        half = _engine(exposure=0.5).compute_weights(close, vol)
        assert half.abs().sum() == pytest.approx(0.5 * full.abs().sum())  # gross halves
        assert half.sum() == pytest.approx(0.0, abs=1e-9)                 # still neutral
        assert (half > 0).sum() == 2 and (half < 0).sum() == 2           # same legs

    def test_default_exposure_is_conservative(self):
        """Guard the validated conservative default (=> ~-27% maxDD full / -21% OOS)."""
        assert PortfolioConfig(universe=SYMS).exposure == 0.35

    def test_regime_off_returns_flat(self):
        # btc_filter on; force BTC downtrend → flat
        cfg = PortfolioConfig(universe=SYMS, lookback=10, k=2, btc_filter=True,
                              total_capital=1000.0)
        eng = CrossSectionalPortfolioEngine(cfg)
        n = 60
        idx = np.arange(n) * 86400000
        cols = {s: np.linspace(100, 110, n) for s in SYMS}
        cols["BTC/USDT"] = np.linspace(110, 70, n)   # strong downtrend
        close = pd.DataFrame(cols, index=idx)
        vol = pd.DataFrame(1e6, index=idx, columns=SYMS)
        w = eng.compute_weights(close, vol)
        assert w.abs().sum() == pytest.approx(0.0, abs=1e-9)


class TestMarkToMarket:
    """Units ledger: a rebalance buys/sells UNITS; marks revalue them."""

    def test_rebalance_then_mark_long_gain_short_flat(self):
        eng = _engine(cost_per_side=0.0)
        eng.apply_rebalance(pd.Series({"C6": 0.5, "C0": -0.5}), {"C6": 100, "C0": 100})
        assert eng.state.units == {"C6": pytest.approx(5.0), "C0": pytest.approx(-5.0)}
        r = eng.mark_to_market({"C6": 110, "C0": 100})   # long +10%, short flat
        assert r == pytest.approx(0.05)
        assert eng.state.equity == pytest.approx(1050.0)

    def test_market_neutral_cancels(self):
        eng = _engine(cost_per_side=0.0)
        eng.apply_rebalance(pd.Series({"C6": 0.5, "C0": -0.5}), {"C6": 100, "C0": 100})
        r = eng.mark_to_market({"C6": 110, "C0": 110})   # both +10% → neutral nets 0
        assert r == pytest.approx(0.0, abs=1e-12)

    def test_positions_drift_like_a_held_book(self):
        """Two +10% marks on the long: a held position makes +105 (5 units ×
        21), not the constant-weight 1000·1.05² − 1000 = +102.5."""
        eng = _engine(cost_per_side=0.0)
        eng.apply_rebalance(pd.Series({"C6": 0.5, "C0": -0.5}), {"C6": 100, "C0": 100})
        eng.mark_to_market({"C6": 110, "C0": 100})
        eng.mark_to_market({"C6": 121, "C0": 100})
        assert eng.state.equity == pytest.approx(1105.0)
        assert eng.current_weights()["C6"] == pytest.approx(605 / 1105)

    def test_short_loses_when_price_rises(self):
        eng = _engine(cost_per_side=0.0)
        eng.apply_rebalance(pd.Series({"C0": -0.5}), {"C0": 100})
        eng.mark_to_market({"C0": 150})
        assert eng.state.equity == pytest.approx(1000 - 5 * 50)

    def test_missing_price_keeps_pnl(self):
        """Regression (2026-12 audit): a failed price fetch used to drop that
        symbol's P&L for the interval. Now it is carried at its last price and
        the whole move is booked on the next good mark."""
        eng = _engine(cost_per_side=0.0)
        eng.apply_rebalance(pd.Series({"C6": 0.5, "C0": -0.5}), {"C6": 100, "C0": 100})
        eng.mark_to_market({"C0": 100})                 # C6 fetch failed
        eng.mark_to_market({"C6": 120, "C0": 100})
        assert eng.state.equity == pytest.approx(1100.0)


class TestRebalanceCost:
    def test_turnover_charges_cost(self):
        eng = _engine(cost_per_side=0.001)
        w = pd.Series({"C6": 0.5, "C5": 0.5, "C0": -0.5, "C1": -0.5})
        eq0 = eng.state.equity
        legs = eng.apply_rebalance(w, {s: 100.0 for s in w.index})
        # traded notional = 2.0 × equity (from flat) → cost = 2.0*0.001
        assert eng.state.equity == pytest.approx(eq0 * (1 - 2.0 * 0.001))
        assert len(legs) == 4
        assert eng.state.rebalances == 1

    def test_no_turnover_no_cost(self):
        eng = _engine(cost_per_side=0.001)
        w = pd.Series({"C6": 0.5, "C5": 0.5, "C0": -0.5, "C1": -0.5})
        px = {s: 100.0 for s in w.index}
        eng.apply_rebalance(w, px)
        eq = eng.state.equity
        legs = eng.apply_rebalance(w, px)
        # same prices: only the tiny re-sizing to the cost-shrunk equity trades
        assert sum(l["notional"] for l in legs) == pytest.approx(2.0 * 1000 * 0.002, rel=1e-6)
        assert eng.state.equity == pytest.approx(eq - 4.0 * 0.001, rel=1e-12)

    def test_flat_weights_close_everything(self):
        eng = _engine(cost_per_side=0.0)
        eng.apply_rebalance(pd.Series({"C6": 0.5, "C0": -0.5}), {"C6": 100, "C0": 100})
        eng.apply_rebalance(pd.Series(0.0, index=["C6", "C0"]), {"C6": 120, "C0": 90})
        assert eng.state.units == {}
        assert eng.state.cash == pytest.approx(1000 + 5 * 20 + 5 * 10)
        assert eng.state.equity == pytest.approx(eng.state.cash)


class TestSchedule:
    def test_first_run_is_due(self):
        assert _engine().rebalance_due(10 * 86_400_000)

    def test_due_after_rebalance_days_utc_dates(self):
        eng = _engine()
        day = 86_400_000
        eng.apply_rebalance(pd.Series({"C6": 0.5}), {"C6": 100}, now_ms=100 * day + 15 * 3_600_000)
        assert not eng.rebalance_due(111 * day + 23 * 3_600_000)   # 11 dates later
        assert eng.rebalance_due(112 * day + 60_000)               # 12th date, just after 00:00


class TestPersistence:
    def test_restart_continues_the_same_account(self, tmp_path):
        path = str(tmp_path / "portfolio_state.json")
        eng = _engine(cost_per_side=0.0)
        eng.state_path = path
        eng.apply_rebalance(pd.Series({"C6": 0.5, "C0": -0.5}), {"C6": 100, "C0": 100}, now_ms=86_400_000)
        eng.mark_to_market({"C6": 110, "C0": 100})
        eng.save_state()
        fresh = _engine(cost_per_side=0.0)
        fresh.state_path = path
        assert fresh.restore()
        assert fresh.state.equity == pytest.approx(1050.0)
        assert fresh.state.units == eng.state.units
        assert fresh.state.last_rebalance_ms == 86_400_000
        assert not fresh.rebalance_due(2 * 86_400_000)            # no re-trade on restart
        fresh.mark_to_market({"C6": 120, "C0": 100})
        assert fresh.state.equity == pytest.approx(1100.0)

    def test_manual_stop_does_not_latch_halt(self, tmp_path, monkeypatch):
        """Regression (2026-12-07): POST /api/portfolio/stop set halted=True and
        the engine's cancel handler saved it, so every later start — including
        a redeploy — restored a dead engine."""
        import asyncio
        import api_server
        eng = _engine(cost_per_side=0.0)
        eng.state_path = str(tmp_path / "portfolio_state.json")
        eng.config.mark_interval_sec = 0.01

        async def no_io_cycle():
            pass
        eng._cycle = no_io_cycle

        async def scenario():
            task = asyncio.create_task(eng.start())
            await asyncio.sleep(0.05)
            monkeypatch.setattr(api_server, "portfolio_engine", eng)
            monkeypatch.setattr(api_server, "portfolio_task", task)
            await api_server.stop_portfolio()
            await task
        asyncio.run(scenario())

        fresh = _engine()
        fresh.state_path = eng.state_path
        assert fresh.restore()
        assert not fresh.state.halted

    def test_kill_switch_latch_survives_restart(self, tmp_path):
        eng = _engine()
        eng.state_path = str(tmp_path / "portfolio_state.json")
        eng.state.halted = True
        eng.save_state()
        fresh = _engine()
        fresh.state_path = eng.state_path
        assert fresh.restore() and fresh.state.halted

    def test_corrupt_state_starts_fresh(self, tmp_path):
        path = tmp_path / "portfolio_state.json"
        path.write_text("{not json")
        eng = _engine()
        eng.state_path = str(path)
        assert not eng.restore()
        assert eng.state.equity == 1000.0


class TestConfigSanity:
    def test_history_days_exceeds_build_panel_min_bars(self):
        """Regression: history_days must be > build_panel's default min_bars (200),
        else every symbol is dropped and the panel comes back empty (0 rebalances)."""
        from backend.data.universe import build_panel
        import inspect
        default_min_bars = inspect.signature(build_panel).parameters["min_bars"].default
        cfg = PortfolioConfig(universe=SYMS)
        assert cfg.history_days >= default_min_bars


class TestKillSwitch:
    def test_trips_on_drawdown(self):
        eng = _engine(max_drawdown_kill=0.20)
        eng.state.peak_equity = 1000.0
        eng.state.equity = 850.0     # -15%
        assert not eng.killswitch_tripped()
        eng.state.equity = 750.0     # -25%
        assert eng.killswitch_tripped()


class TestApiCompat:
    def test_pnl_and_positions(self):
        eng = _engine()
        w = pd.Series({"C6": 0.5, "C5": 0.5, "C0": -0.5, "C1": -0.5})
        eng.apply_rebalance(w, {s: 100.0 for s in w.index})
        eng.state.equity = 1100.0
        assert eng.total_pnl == pytest.approx(100.0)
        pos = eng.positions()
        assert len(pos) == 4
        assert all("side" in p and "notional" in p and "units" in p for p in pos)
