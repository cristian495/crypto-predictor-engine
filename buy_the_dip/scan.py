"""
scan.py
Escaneo multi-cripto de Buy-the-Dip: ¿hay señal de compra AHORA en cada símbolo?

Descarga velas, genera señales, aplica el filtro de régimen e imprime la señal
actual de cada símbolo (entrada/TP/SL y por qué pasa o se bloquea).

No hace backtest (el rendimiento histórico está en export_frontend_data.py, que
alimenta la UI, y la validación en research/walk_forward.py).

Todos los parámetros se leen desde config.py (fuente única de verdad).
No recibe argumentos. Se ejecuta como módulo desde el engine root:

    python -m buy_the_dip.scan
"""

import pandas as pd

from buy_the_dip.config import (
    TIMEFRAME,
    DAYS,
    DEFAULT_SYMBOLS,
    TAKE_PROFIT_PCT,
    STOP_LOSS_PCT,
    HOLD_TIMEOUT_HOURS,
    get_symbol_signal_params,
)
from shared.data_loader import fetch_ohlcv
from buy_the_dip.strategy import (
    add_dip_features, generate_signals, compute_exit_levels,
    load_regime_if_enabled, apply_regime_filter, evaluate_buy_filters,
)


def print_current_signal(df: pd.DataFrame, symbol: str, threshold: float, signal_params: dict):
    """Print current signal status for a symbol."""
    last = df.iloc[-1]
    past_ret = last.get("past_return", 0) * 100
    signal = last.get("signal", "NO TRADE")
    checks, blocking = evaluate_buy_filters(last, signal_params)

    if signal == "LONG":
        take_profit_pct = float(signal_params["take_profit_pct"])
        stop_loss_pct = float(signal_params["stop_loss_pct"])
        levels = compute_exit_levels(last["close"], take_profit_pct, stop_loss_pct)
        print(f"  {symbol:<12} BUY SIGNAL!")
        print(f"               24h Drop: {past_ret:.2f}%")
        print(f"               Entry:    ${last['close']:,.4f}")
        print(f"               TP:       ${levels['take_profit']:,.4f} (+{take_profit_pct*100:.1f}%)")
        print(f"               SL:       ${levels['stop_loss']:,.4f} (-{stop_loss_pct*100:.1f}%)")
        print(f"               Timeout:  {signal_params['hold_timeout_hours']}h")
    else:
        print(f"  {symbol:<12} NO SIGNAL  (24h: {past_ret:+.2f}%, need <{threshold*100:.0f}%)")

    print("               Conditions:")
    for name, ok, detail in checks:
        state = "PASS" if ok else "FAIL"
        print(f"                 - {name:<14} {state:<4} | {detail}")
    if signal != "LONG":
        print(f"               Blocked by: {blocking}")


# ── Multi-crypto scan mode ────────────────────────────────────


def main_scan():
    """Multi-crypto pipeline: scan, signal, backtest. Todo se lee desde config."""
    symbols = DEFAULT_SYMBOLS
    timeframe = TIMEFRAME
    days = DAYS

    print("=" * 70)
    print("  BUY-THE-DIP — MULTI-CRYPTO SCANNER")
    print("=" * 70)
    print(f"  Symbols:       {len(symbols)}")
    print(f"  Timeframe:     {timeframe}")
    print(f"  History:       {days} days")
    print("  Dip threshold: per-symbol override")
    print(f"  Take Profit:   per-symbol override (default {TAKE_PROFIT_PCT*100:.1f}%)")
    print(f"  Stop Loss:     per-symbol override (default {STOP_LOSS_PCT*100:.1f}%)")
    print(f"  Hold timeout:  per-symbol (default {HOLD_TIMEOUT_HOURS}h)")
    print("=" * 70)

    # 1. Procesar cada símbolo: descargar velas, generar señales, aplicar régimen.
    print(f"\n[1/2] Procesando símbolos...")
    results = {}

    # Regimen de mercado (BTC vs SMA). Se calcula una vez; vacio si el filtro esta off.
    regime = load_regime_if_enabled(fetch_ohlcv, days)

    for i, symbol in enumerate(symbols, 1):
        print(f"\n{'─' * 60}")
        print(f"[{i}/{len(symbols)}] {symbol}")
        print('─' * 60)

        try:
            signal_params = get_symbol_signal_params(symbol)
            df = fetch_ohlcv(symbol, timeframe, days)
            df = add_dip_features(df)
            df = generate_signals(
                df,
                dip_threshold=signal_params["dip_threshold"],
                use_volume_filter=signal_params["use_volume_filter"],
                use_rsi_filter=signal_params["use_rsi_filter"],
                min_volume_mult=signal_params["min_volume_mult"],
                rsi_min=signal_params["rsi_min"],
                rsi_max=signal_params["rsi_max"],
                one_entry_per_dip_event=signal_params["one_entry_per_dip_event"],
                dip_event_reset_pct=signal_params["dip_event_reset_pct"],
            )
            df = apply_regime_filter(df, regime)

            results[symbol] = {"df": df, "signal_params": signal_params}

        except Exception as e:
            print(f"  ERROR: {e}")

    if not results:
        print("No se procesó ningún símbolo correctamente.")
        return None

    # 2. Señal actual de cada símbolo (¿compro ahora o no?).
    print(f"\n[2/2] Señales actuales...")
    print(f"\n{'=' * 70}")
    print(f"  SEÑALES ACTUALES — Buy-the-Dip")
    print(f"{'=' * 70}")

    for symbol, data in results.items():
        threshold = data["signal_params"]["dip_threshold"]
        print_current_signal(data["df"], symbol, threshold, data["signal_params"])

    print(f"{'=' * 70}")

    return results


if __name__ == "__main__":
    main_scan()
