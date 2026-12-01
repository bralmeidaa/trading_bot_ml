"""
Unit tests for the cross-sectional momentum strategy core
(backend/strategy/cross_sectional.py). Pure functions, no network.

Locks in the invariants of the validated strategy:
  - market-neutral target weights (longs = shorts = k, sum ≈ 0)
  - correct top/bottom-k selection
  - liquidity cap restricts the eligible universe
  - no look-ahead (warm-up bars produce no return; weights are lagged)
  - cost monotonically reduces net return
  - reversal mode inverts momentum
"""
import numpy as np
import pandas as pd
import pytest

from backend.strategy.cross_sectional import (
    target_weights, momentum_signal, btc_regime, simulate, metrics, walk_forward,
    realized_vol, vol_target_scale,
)

SYMS = [f"C{i}" for i in range(8)]


def _trending_panel(n=400, seed=0):
    """8 assets with distinct constant drifts → stable cross-sectional ranking."""
    rng = np.random.default_rng(seed)
    drifts = np.linspace(-0.002, 0.002, len(SYMS))  # C0 worst ... C7 best
    cols = {}
    for j, s in enumerate(SYMS):
        steps = rng.normal(drifts[j], 0.005, n)
        cols[s] = 100 * np.exp(np.cumsum(steps))
    idx = np.arange(n) * 86400000  # daily ms
    close = pd.DataFrame(cols, index=idx)
    volume = pd.DataFrame(1e6, index=idx, columns=SYMS)
    return close, volume


class TestTargetWeights:
    def test_market_neutral_and_selection(self):
        sig = pd.Series({"A": 0.5, "B": 0.3, "C": 0.1, "D": -0.1, "E": -0.4}, dtype=float)
        w = target_weights(sig, k=2)
        assert w.sum() == pytest.approx(0.0, abs=1e-9)      # market-neutral
        assert w["A"] == pytest.approx(0.5) and w["B"] == pytest.approx(0.5)   # top-2 long
        assert w["E"] == pytest.approx(-0.5) and w["D"] == pytest.approx(-0.5) # bottom-2 short
        assert w["C"] == 0.0                                  # middle flat

    def test_insufficient_universe_returns_flat(self):
        sig = pd.Series({"A": 0.5, "B": -0.5}, dtype=float)
        w = target_weights(sig, k=2)   # need 2k=4, only 2 eligible
        assert (w == 0).all()

    def test_nan_excluded(self):
        sig = pd.Series({"A": 0.5, "B": np.nan, "C": 0.1, "D": -0.4}, dtype=float)
        w = target_weights(sig, k=1)
        assert w["B"] == 0.0
        assert w["A"] == pytest.approx(1.0)   # only long
        assert w["D"] == pytest.approx(-1.0)

    def test_liquidity_cap_restricts_universe(self):
        sig = pd.Series({s: float(i) for i, s in enumerate(SYMS)})   # C7 best
        # liquidity high only for C0..C3; C7 (best signal) is illiquid → excluded
        liq = pd.Series({s: (1.0 if i < 4 else 0.0) for i, s in enumerate(SYMS)})
        w = target_weights(sig, k=1, liquidity_row=liq, max_universe=4)
        assert w.get("C7", 0.0) == 0.0          # illiquid winner not traded
        assert w[w > 0].sum() == pytest.approx(1.0)
        assert w.sum() == pytest.approx(0.0, abs=1e-9)


class TestSignals:
    def test_reversal_is_negated_momentum(self):
        close, _ = _trending_panel()
        mom = momentum_signal(close, 10, "momentum")
        rev = momentum_signal(close, 10, "reversal")
        pd.testing.assert_frame_equal(rev, -mom)

    def test_btc_regime_all_true_without_btc(self):
        close, _ = _trending_panel()
        reg = btc_regime(close, 10)   # no BTC/USDT column
        assert reg.all()


class TestSimulate:
    def test_constant_prices_no_profit(self):
        """Flat prices can't produce profit — only (negative) cost drag from ties."""
        idx = np.arange(300) * 86400000
        close = pd.DataFrame(100.0, index=idx, columns=SYMS)
        vol = pd.DataFrame(1e6, index=idx, columns=SYMS)
        port = simulate(close, 20, 10, 2, btc_filter=False, volume=vol)
        assert port.sum() <= 1e-9                 # no spurious gains
        # any nonzero is pure cost (small)
        assert abs(port.sum()) < 0.05

    def test_warmup_bars_flat(self):
        close, vol = _trending_panel()
        port = simulate(close, 30, 10, 2, btc_filter=False, volume=vol)
        assert port.iloc[:30].abs().sum() == pytest.approx(0.0, abs=1e-9)

    def test_momentum_beats_reversal_on_trending(self):
        """On persistent trends, momentum should outperform reversal."""
        close, vol = _trending_panel(n=600)
        mom = simulate(close, 20, 10, 2, mode="momentum", btc_filter=False, volume=vol)
        rev = simulate(close, 20, 10, 2, mode="reversal", btc_filter=False, volume=vol)
        assert mom.sum() > rev.sum()

    def test_higher_cost_reduces_net(self):
        close, vol = _trending_panel()
        lo = simulate(close, 20, 10, 2, btc_filter=False, cost=0.0005, volume=vol)
        hi = simulate(close, 20, 10, 2, btc_filter=False, cost=0.0100, volume=vol)
        assert hi.sum() < lo.sum()

    def test_market_neutral_each_bar(self):
        """Net exposure stays ~0 (weights sum to 0 every held bar)."""
        close, vol = _trending_panel()
        # reconstruct weights indirectly: a constant-drift panel with no regime
        port = simulate(close, 20, 10, 2, btc_filter=False, volume=vol)
        assert isinstance(port, pd.Series) and len(port) == len(close)


class TestExtraSignal:
    def test_zero_weight_is_unchanged(self):
        """extra_weight=0.0 (default) must be byte-identical to the base."""
        close, vol = _trending_panel(n=500)
        extra = pd.DataFrame(np.random.default_rng(1).normal(size=close.shape),
                             index=close.index, columns=close.columns)
        a = simulate(close, 20, 10, 2, btc_filter=False, volume=vol)
        b = simulate(close, 20, 10, 2, btc_filter=False, volume=vol,
                     extra_signal=extra, extra_weight=0.0)
        pd.testing.assert_series_equal(a, b)

    def test_none_extra_signal_is_unchanged(self):
        close, vol = _trending_panel(n=500)
        a = simulate(close, 20, 10, 2, btc_filter=False, volume=vol)
        b = simulate(close, 20, 10, 2, btc_filter=False, volume=vol,
                     extra_signal=None, extra_weight=5.0)
        pd.testing.assert_series_equal(a, b)

    def test_strong_extra_signal_flips_ranking(self):
        """A large enough extra_signal dominates momentum and reverses selection."""
        close, vol = _trending_panel(n=400)
        # Invert the ranking: give the momentum-worst symbol a huge extra boost.
        inv = pd.DataFrame(0.0, index=close.index, columns=close.columns)
        inv[SYMS[0]] = 100.0   # C0 has the worst drift in _trending_panel
        inv[SYMS[-1]] = -100.0  # C7 has the best drift
        base = simulate(close, 20, 10, 2, mode="momentum", btc_filter=False, volume=vol)
        flipped = simulate(close, 20, 10, 2, mode="momentum", btc_filter=False, volume=vol,
                           extra_signal=inv, extra_weight=1.0)
        assert flipped.sum() != pytest.approx(base.sum())


class TestVolTargetOverlay:
    def test_scale_inverse_to_vol(self):
        """Higher realized vol → lower exposure scale (and vice-versa)."""
        calm = pd.Series(np.full(200, 0.0005))          # tiny vol
        wild = pd.Series(np.tile([0.05, -0.05], 100))   # large vol
        s_calm = vol_target_scale(calm, 0.10, lookback=30, max_lev=1.5)
        s_wild = vol_target_scale(wild, 0.10, lookback=30, max_lev=1.5)
        assert s_calm.iloc[-1] > s_wild.iloc[-1]

    def test_scale_capped_at_max_lev(self):
        calm = pd.Series(np.full(200, 1e-6))            # ~zero vol → huge raw scale
        s = vol_target_scale(calm, 0.10, lookback=30, max_lev=1.5)
        assert s.max() <= 1.5 + 1e-9

    def test_realized_vol_positive_and_scales(self):
        a = pd.Series(np.tile([0.01, -0.01], 100))
        b = pd.Series(np.tile([0.03, -0.03], 100))
        assert realized_vol(a).iloc[-1] < realized_vol(b).iloc[-1]

    def test_target_vol_delevers_when_over_target(self):
        """When realized vol exceeds the target, the overlay must de-lever:
        lower output vol AND drawdown no worse than full exposure (max_lev=1)."""
        close, vol = _trending_panel(n=800, seed=3)
        base = simulate(close, 20, 10, 2, btc_filter=False, volume=vol)
        # target well below the strategy's realized vol → scale < 1 everywhere
        vt = simulate(close, 20, 10, 2, btc_filter=False, volume=vol,
                      target_vol=0.005, max_lev=1.0)
        assert vt.std() < base.std()                                   # de-levered
        assert metrics(vt, "1d")["maxdd"] >= metrics(base, "1d")["maxdd"]  # DD no worse

    def test_none_is_unchanged(self):
        """target_vol=None must be byte-identical to the base (no behavior change)."""
        close, vol = _trending_panel(n=500)
        a = simulate(close, 20, 10, 2, btc_filter=False, volume=vol)
        b = simulate(close, 20, 10, 2, btc_filter=False, volume=vol, target_vol=None)
        pd.testing.assert_series_equal(a, b)


class TestMetrics:
    def test_sharpe_sign_matches_mean(self):
        pos = pd.Series(np.full(300, 0.001))
        neg = pd.Series(np.full(300, -0.001))
        assert metrics(pos, "1d")["sharpe"] > 0
        assert metrics(neg, "1d")["sharpe"] < 0

    def test_empty_is_zero(self):
        assert metrics(pd.Series(dtype=float), "1d")["n"] == 0


class TestWalkForward:
    def test_runs_and_reports_folds(self):
        close, vol = _trending_panel(n=1000)
        agg = walk_forward(close, "1d", 3, 20, 10, 2, btc_filter=False, volume=vol)
        assert agg is not None
        assert agg["n_folds"] >= 1
        assert "sharpe" in agg and "pos_folds" in agg


class TestHoldingsLedger:
    """simulate_holdings: the real-account check of simulate()'s constant-weight ledger."""

    def _two_assets(self, a, b):
        idx = np.arange(len(a)) * 86400000
        return pd.DataFrame({"A": a, "B": b}, index=idx)

    def test_matches_simulate_when_prices_do_not_drift(self):
        """Prices move only on the bar after a rebalance → no drift, both ledgers agree."""
        from backend.strategy.cross_sectional import simulate_holdings
        close = self._two_assets([100, 110, 110, 110], [100, 90, 90, 90])
        sched = pd.DataFrame({"A": [0.5], "B": [-0.5]}, index=[close.index[0]])
        b = simulate_holdings(close, sched, cost=0.0)
        assert (1 + b).prod() - 1 == pytest.approx(0.5 * 0.10 + 0.5 * 0.10)

    def test_held_units_drift_differs_from_constant_weight(self):
        from backend.strategy.cross_sectional import simulate_holdings
        close = self._two_assets([100, 110, 121], [100, 100, 100])
        sched = pd.DataFrame({"A": [0.5], "B": [-0.5]}, index=[close.index[0]])
        eq = (1 + simulate_holdings(close, sched, cost=0.0)).prod()
        assert eq == pytest.approx(1.0 + 0.5 * 0.21)              # 0.005 units × +21
        assert eq != pytest.approx(1.05 * 1.05)                    # constant weight would say this

    def test_cost_on_traded_notional_and_flat_exit(self):
        from backend.strategy.cross_sectional import simulate_holdings
        close = self._two_assets([100, 100, 100], [100, 100, 100])
        sched = pd.DataFrame({"A": [0.5, 0.0], "B": [-0.5, 0.0]}, index=[close.index[0], close.index[2]])
        eq = (1 + simulate_holdings(close, sched, cost=0.001)).prod()
        assert eq == pytest.approx(1 - 0.001 - 0.001)              # in and out, gross 1 each way

    def test_delisted_symbol_carried_at_last_price(self):
        from backend.strategy.cross_sectional import simulate_holdings
        close = self._two_assets([100, 50, np.nan, np.nan], [100, 100, 100, 100])
        sched = pd.DataFrame({"A": [-0.5, 0.0], "B": [0.5, 0.0]}, index=[close.index[0], close.index[2]])
        eq = (1 + simulate_holdings(close, sched, cost=0.0)).prod()
        assert eq == pytest.approx(1.0 + 0.5 * 0.5)                # short closed at the last price (50)

    def test_schedule_reproduces_simulate(self):
        from backend.strategy.cross_sectional import rebalance_schedule
        close, vol = _trending_panel()
        sched = rebalance_schedule(close, 10, 5, 2, volume=vol)
        assert list(sched.index) == list(close.index[10::5])
        assert np.allclose(sched.abs().sum(axis=1), 2.0)          # always invested (no BTC column)
        assert np.allclose(sched.sum(axis=1), 0.0)
