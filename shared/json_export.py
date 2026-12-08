"""
json_export.py
Helpers de serialización compartidos por los export_frontend_data.py de cada
estrategia. Son genéricos (no saben de ninguna estrategia): convierten tipos de
pandas/numpy a JSON y escriben el archivo.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def to_iso(value: Any) -> str:
    """Convierte timestamps/fechas de cualquier tipo (pandas/numpy/str/epoch) a ISO-8601 UTC."""
    if value is None:
        return ""

    if isinstance(value, pd.Timestamp):
        return value.tz_convert("UTC").isoformat() if value.tzinfo else value.tz_localize("UTC").isoformat()

    if isinstance(value, np.datetime64):
        ts = pd.to_datetime(value, utc=True)
        return ts.isoformat()

    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()

    if isinstance(value, str):
        parsed = pd.to_datetime(value, utc=True, errors="coerce")
        if pd.notna(parsed):
            return parsed.isoformat()
        return value

    if isinstance(value, (int, float)):
        try:
            # Heuristic: milliseconds if too large for seconds.
            if abs(value) > 9_999_999_999:
                return datetime.fromtimestamp(value / 1000, tz=timezone.utc).isoformat()
            return datetime.fromtimestamp(value, tz=timezone.utc).isoformat()
        except Exception:
            return ""

    return str(value)


def safe_float(value: Any, default: float = 0.0) -> float:
    """float() tolerante: None/NaN/errores → default."""
    try:
        if value is None:
            return default
        if isinstance(value, float) and np.isnan(value):
            return default
        return float(value)
    except Exception:
        return default


def safe_optional_float(value: Any) -> float | None:
    """Como safe_float pero None/NaN → None (para campos opcionales en el JSON)."""
    try:
        if value is None:
            return None
        if isinstance(value, float) and np.isnan(value):
            return None
        return float(value)
    except Exception:
        return None


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Escribe el payload como JSON (crea el directorio si falta)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=True, indent=2)
