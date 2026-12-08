# buy_the_dip

Estrategia LONG de compra en caídas (mean-reversion sobre dips) para **futuros**,
con filtro de régimen de mercado (solo opera si BTC > SMA110). Timeframe 1H,
basada en reglas (sin ML), validada con walk-forward.

## Cómo funciona

1. **Entrada**: comprar tras una caída fuerte en las últimas N horas (umbral por símbolo).
2. **Salida**: take-profit, timeout por tiempo, o stop-loss catastrófico.
3. **Filtro de régimen**: las señales LONG se anulan si BTC está por debajo de su SMA110
   (no operar en mercado bajista). Para esos periodos existe la estrategia
   complementaria `downtrend_breakout` (SHORT).
4. **Costes reales de futuros**: fees taker, slippage, funding, apalancamiento y
   liquidación entran en el backtest → los retornos son NETOS.

## Estructura

`buy_the_dip` es un **paquete de Python** (tiene `__init__.py`). Sus módulos se
importan entre sí con rutas absolutas (`from buy_the_dip.config import ...`) y se
ejecutan como módulo desde el **engine root** (`python -m buy_the_dip.<script>`).
No hay `sys.path.insert`: el intérprete resuelve todo por el nombre del paquete.

Esta estrategia es la **plantilla de referencia** para migrar las demás.

### Núcleo (producción)
Lo que corre el worker en el VPS (`python -m buy_the_dip.<script>` desde el engine root).

| Archivo | Rol |
|---|---|
| `config.py` | Todos los parámetros: dips, TP/SL, costes de futuros, régimen, overrides por símbolo. |
| `strategy.py` | Features del dip, generación de señales, filtro de régimen. |
| `backtest.py` | Backtest por símbolo con costes reales (fees, slippage, funding, apalancamiento, liquidación). |
| `portfolio_backtest.py` | Backtest de cartera: capital compartido, las señales compiten por slots. |
| `scan.py` | Escaneo manual: señales actuales + backtest por símbolo. Sin argumentos, todo desde `config.py`. |
| `export_frontend_data.py` | Genera `backtest.latest.json` + `portfolio.latest.json` para la UI. |
| `live_signals.py` | Escaneo en vivo (paper trading) + alerta Discord. |
| `resolve_signals.py` | Resuelve señales en vivo (TP/SL/timeout) → resumen vivo-vs-backtest. |

### `research/` — herramientas de análisis (el worker NO las corre)
Sub-paquete (`buy_the_dip.research`). Se ejecutan a mano para investigar y validar,
como módulo desde el engine root: `python -m buy_the_dip.research.<script>`.

| Archivo | Rol |
|---|---|
| `walk_forward.py` | Validación walk-forward (IS/OOS). El juez de robustez. Standalone. |
| `screen_symbols.py` | Screening de candidatos (2 mitades temporales rentables + walk-forward). |
| `matrix_test.py` | Matriz de parámetros sobre un símbolo. |
| `optimize_symbol.py` | Búsqueda de parámetros por símbolo (IS/OOS, caché en `opt_cache/`). |
| `refine_symbol.py` | Refinamiento fino alrededor del óptimo. |
| `matrix_runs/`, `opt_cache/` | Artefactos de las búsquedas (gitignored). |

## Ejecutar

Todo se ejecuta desde el **engine root** (`predictor-engine/`), no desde dentro de la carpeta:

```bash
# Núcleo
venv/bin/python -m buy_the_dip.scan                 # escaneo manual + backtest por símbolo
venv/bin/python -m buy_the_dip.live_signals         # escaneo en vivo (paper trading)
venv/bin/python -m buy_the_dip.export_frontend_data # regenerar JSON de la UI

# Research
venv/bin/python -m buy_the_dip.research.walk_forward --days 1825
venv/bin/python -m buy_the_dip.research.screen_symbols
```

El `data_loader` (fetch de OHLCV/funding, compartido entre estrategias) vive en
`shared/data_loader.py`, no dentro de ninguna estrategia.

El export genera artefactos de nombre fijo en `exports/buy_the_dip/`:
- `backtest.latest.json`
- `portfolio.latest.json`

## Parámetros clave (ver `config.py`)

- Umbral de dip, TP/SL, timeout y `max_positions` — globales y con override por símbolo
  en `SYMBOL_SIGNAL_OVERRIDES`.
- Costes de futuros: `FEE_PCT`, `SLIPPAGE_PCT`, `USE_FUNDING`, `LEVERAGE`.
- Régimen: `USE_REGIME_FILTER`, `REGIME_SYMBOL`, `REGIME_SMA`, `REGIME_TIMEFRAME`.

## Notas

- **No re-tunear a ciegas**: el walk-forward es el juez, no la rentabilidad in-sample
  (que sobreajusta). La matriz reporta estabilidad optimista; validar siempre con
  `python -m buy_the_dip.research.walk_forward`.
- Salida por tiempo > stop-loss ajustado: en cripto el drawdown intra-operación es alto.
- Sin ML, sin overfitting: edge estadístico puro.
