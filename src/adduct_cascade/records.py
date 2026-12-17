"""Read optional acquisition metadata and clean centroid peak arrays."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

_MISSING_STRINGS = {"", "nan", "none", "null", "unknown", "n/a", "na"}


def is_missing(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, (float, np.floating)):
        return math.isnan(float(val)) or math.isinf(float(val))
    if isinstance(val, str):
        return val.strip().lower() in _MISSING_STRINGS
    return False


def record_get(record: Any, *keys: str) -> Any:
    """Retrieve the first non-missing metadata attribute from a dict or matchms.Spectrum."""
    is_dict = isinstance(record, dict)
    for k in keys:
        val = (
            record.get(k)
            if is_dict
            else (record.get(k) if hasattr(record, "get") else getattr(record, k, None))
        )
        if not is_missing(val):
            return val
    return None


def clean_peaks(mzs, ints):
    try:
        mz_arr = np.asarray(mzs, dtype=np.float64)
        int_arr = np.asarray(ints, dtype=np.float64)
    except (TypeError, ValueError):
        return np.empty(0), np.empty(0)
    if mz_arr.ndim != 1 or int_arr.ndim != 1 or len(mz_arr) != len(int_arr):
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    valid = np.isfinite(mz_arr) & np.isfinite(int_arr) & (mz_arr > 0) & (int_arr > 0)
    return mz_arr[valid], int_arr[valid]
