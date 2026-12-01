"""ATR dan deteksi swing (ZigZag) yang causal: pivot baru diakui setelah harga
berbalik >= k x ATR dari titik ekstrem. Waktu konfirmasi dicatat (confirm_i)
supaya bisa dibedakan 'kapan pivot terjadi' vs 'kapan pivot bisa diketahui'."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """Average True Range sederhana (rolling mean), hanya memakai data masa lalu."""
    if n < 1:
        raise ValueError("n harus >= 1")
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


@dataclass(frozen=True)
class Pivot:
    i: int            # posisi bar tempat ekstrem terjadi
    price: float      # harga ekstrem (high untuk 'H', low untuk 'L')
    kind: str         # 'H' (swing high) atau 'L' (swing low)
    confirm_i: int    # bar saat pivot terkonfirmasi (baru diketahui)
    threshold: float  # k x ATR yang dipakai saat konfirmasi


def zigzag(df: pd.DataFrame, k: float = 3.0, atr_n: int = 14) -> list[Pivot]:
    """ZigZag berbasis ATR. Pivot H dan L selalu bergantian."""
    if k <= 0:
        raise ValueError("k harus > 0")
    a = atr(df, atr_n).to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()

    pivots: list[Pivot] = []
    direction: str | None = None  # 'up' = sedang mencari swing high
    hi_i = lo_i = -1

    for i in range(len(df)):
        if np.isnan(a[i]):
            continue
        thr = k * a[i]
        if direction is None:
            # Inisialisasi: tunggu gerakan pertama sebesar thr dari titik awal
            if hi_i < 0:
                hi_i = lo_i = i
                continue
            if high[i] > high[hi_i]:
                hi_i = i
            if low[i] < low[lo_i]:
                lo_i = i
            if high[hi_i] - low[i] >= thr and hi_i < i:
                pivots.append(Pivot(hi_i, high[hi_i], "H", i, thr))
                direction, lo_i = "down", i
            elif high[i] - low[lo_i] >= thr and lo_i < i:
                pivots.append(Pivot(lo_i, low[lo_i], "L", i, thr))
                direction, hi_i = "up", i
            continue

        if direction == "up":
            if high[i] >= high[hi_i]:
                hi_i = i
            elif high[hi_i] - low[i] >= thr:
                pivots.append(Pivot(hi_i, high[hi_i], "H", i, thr))
                direction, lo_i = "down", i
        else:
            if low[i] <= low[lo_i]:
                lo_i = i
            elif high[i] - low[lo_i] >= thr:
                pivots.append(Pivot(lo_i, low[lo_i], "L", i, thr))
                direction, hi_i = "up", i

    return pivots
