"""What does the XP MT5 demo account give us? (Trilha C — B3 WIN/WDO)

Credentials come ONLY from the environment (MT5_Server / MT5_User / MT5_Pass)
and are never printed or written. Windows only (MetaTrader5 package + terminal).

    python .claude/research/mt5_probe.py
"""
import os
import sys
from datetime import datetime, timedelta, timezone

import MetaTrader5 as mt5

TERMINAL = r"C:\Program Files\MetaTrader 5\terminal64.exe"


def env(name):
    return os.getenv(name) or os.getenv(name.upper())


def main():
    login, password, server = env("MT5_User"), env("MT5_Pass"), env("MT5_Server")
    if not (login and password and server):
        sys.exit("MT5_Server / MT5_User / MT5_Pass not set")
    if not mt5.initialize(path=TERMINAL, login=int(login), password=password, server=server,
                          timeout=60_000):
        sys.exit(f"initialize failed: {mt5.last_error()}")
    acc = mt5.account_info()
    print(f"connected: server={server} trade_mode={'demo' if acc.trade_mode == 0 else acc.trade_mode} "
          f"currency={acc.currency} balance={acc.balance}")

    syms = [s for s in (mt5.symbols_get() or [])
            if s.name.startswith(("WIN", "WDO", "IND", "DOL"))]
    print(f"\n{len(syms)} WIN/WDO/IND/DOL symbols:", ", ".join(sorted(s.name for s in syms))[:1500])

    now = datetime.now(timezone.utc)
    candidates = [n for n in ("WIN$", "WIN$N", "WDO$", "WDO$N", "IND$", "DOL$") if mt5.symbol_info(n)]
    # plus the current contracts (shortest names, e.g. WINZ26 / WDOF27)
    for prefix in ("WIN", "WDO"):
        cur = sorted((s for s in syms if s.name.startswith(prefix) and len(s.name) == 6),
                     key=lambda s: s.expiration_time or 0)
        cur = [s for s in cur if (s.expiration_time or 0) > now.timestamp()]
        if cur:
            candidates.append(cur[0].name)
    print("\nprobing:", candidates)

    tfs = {"M1": mt5.TIMEFRAME_M1, "M5": mt5.TIMEFRAME_M5, "M15": mt5.TIMEFRAME_M15,
           "D1": mt5.TIMEFRAME_D1}
    for name in candidates:
        mt5.symbol_select(name, True)
        info = mt5.symbol_info(name)
        print(f"\n== {name}: {info.description} | tick_size={info.trade_tick_size} "
              f"tick_value={info.trade_tick_value} vol_min={info.volume_min} digits={info.digits} "
              f"expiry={datetime.fromtimestamp(info.expiration_time, timezone.utc).date() if info.expiration_time else None}")
        for label, tf in tfs.items():
            rates = mt5.copy_rates_range(name, tf, now - timedelta(days=365 * 8), now)
            if rates is None or len(rates) == 0:
                print(f"   {label}: none ({mt5.last_error()})")
                continue
            first = datetime.fromtimestamp(int(rates[0]["time"]), timezone.utc)
            last = datetime.fromtimestamp(int(rates[-1]["time"]), timezone.utc)
            print(f"   {label}: {len(rates):>8} bars  {first:%Y-%m-%d} -> {last:%Y-%m-%d %H:%M}  "
                  f"({(last - first).days} days)")
        ticks = mt5.copy_ticks_range(name, now - timedelta(days=3), now, mt5.COPY_TICKS_TRADE)
        print(f"   ticks (3d, trades): {0 if ticks is None else len(ticks)}")
    mt5.shutdown()


if __name__ == "__main__":
    main()
