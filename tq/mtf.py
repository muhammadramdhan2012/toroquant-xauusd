"""Multi-timeframe: 4H arah -> 1H zona -> 15m pemicu entry.

Semua ditulis untuk arah SELL; BUY memakai data cermin di SEMUA timeframe.
Status TF besar yang dipakai pada candle 15m ke-i hanya dari candle TF besar yang
SUDAH close saat candle 15m ke-i close (searchsorted pada close_time).
"""

from __future__ import annotations

import numpy as np

from .engine import Bars, is_rejection, leg_context


def h1_zones(b1: Bars, setup: str, zone=(0.45, 0.80), min_leg_atr=4.0, brk_atr=0.1, zone_atr=0.3, window=10,
             proj=0.618, tp_buf=0.1) -> dict[str, np.ndarray]:
    """Zona aktif per candle 1H (sesudah close): lo, hi, batas_patah, tp_struktur, id zona."""
    n = len(b1.c)
    lo = np.full(n, np.nan); hi = np.full(n, np.nan); cap = np.full(n, np.nan); tp = np.full(n, np.nan)
    zid = np.full(n, -1)
    ctx = leg_context(b1)
    if setup == "P":
        for t in range(n):
            A, pA, B, at, brk = ctx["A"][t], ctx["prevA"][t], ctx["B"][t], b1.atr[t], ctx["broken"][t]
            if np.isnan(A) or np.isnan(pA) or np.isnan(B) or np.isnan(at) or brk or not A < pA:
                continue
            L = A - B
            if L < min_leg_atr * at:
                continue
            lo[t], hi[t], cap[t], tp[t] = B + zone[0] * L, B + zone[1] * L, A, B + tp_buf * at
            zid[t] = int(ctx["Bi"][t]) * 1_000_003 + int(round(A * 100)) % 1_000_003  # leg unik (A, B)
    elif setup == "R":
        active = False
        level = legv = 0.0
        bo_t = expire = -1
        for t in range(1, n):
            at = b1.atr[t]
            if np.isnan(at):
                continue
            A0, pA0, B0, brk0 = ctx["A"][t - 1], ctx["prevA"][t - 1], ctx["B"][t - 1], ctx["broken"][t - 1]
            valid = (not np.isnan(A0) and not np.isnan(pA0) and not np.isnan(B0) and A0 < pA0 and not brk0
                     and (A0 - B0) >= min_leg_atr * at)
            if valid and b1.c[t] < B0 - brk_atr * at:
                active, level, legv, bo_t, expire = True, B0, A0 - B0, t, t + window
            elif active and (b1.h[t] > level + zone_atr * at or t > expire):
                active = False
            if active:
                lo[t], hi[t], cap[t], tp[t], zid[t] = level - zone_atr * at, level + zone_atr * at, level + zone_atr * at, level - proj * legv, bo_t
    else:
        raise ValueError(setup)
    return {"lo": lo, "hi": hi, "cap": cap, "tp": tp, "id": zid}


def gen_mtf(b15: Bars, b1: Bars, zones: dict, allowed15: np.ndarray, trigger: str, risk_rng=(5.0, 75.0),
            sl_look: int = 8, sl_buf: float = 0.3, bos_look: int = 3, touch_window: int = 8) -> list[dict]:
    j_of = np.searchsorted(b1.t_close, b15.t_close, side="right") - 1   # candle 1H terakhir yang sudah close
    n = len(b15.c)
    used: set[int] = set()
    touched_at: dict[int, int] = {}
    out = []
    for i in range(sl_look, n - 1):
        j = j_of[i]
        if j < 0 or zones["id"][j] < 0 or not allowed15[i] or np.isnan(b15.atr[i]):
            continue
        z, lo, hi, cap = zones["id"][j], zones["lo"][j], zones["hi"][j], zones["cap"][j]
        if z in used:
            continue
        if b15.h[i] >= cap and trigger != "BOS":   # zona tembus (untuk P: lewat A, untuk R: lewat atas zona)
            used.add(z)
            continue
        in_zone = b15.h[i] >= lo and b15.h[i] <= hi
        if in_zone:
            touched_at[z] = i
        sig = False
        if trigger == "REJ":
            sig = in_zone and b15.c[i] < hi and is_rejection(b15, i)
        elif trigger == "BOS":
            if b15.h[i] >= cap:
                used.add(z)
                continue
            ti = touched_at.get(z, -10**9)
            sig = (i - ti) <= touch_window and b15.c[i] < b15.l[i - bos_look:i].min() and b15.c[i] < lo
        if not sig:
            continue
        sl = b15.h[i - sl_look + 1:i + 1].max() + sl_buf * b15.atr[i]
        entry = b15.o[i + 1]
        risk = sl - entry
        used.add(z)
        if not (risk_rng[0] <= risk <= risk_rng[1]):
            continue
        out.append({"setup": f"MTF", "signal_i": i, "entry_i": i + 1, "entry": entry, "sl": sl, "risk": risk,
                    "tp_struct": zones["tp"][j]})
    return out
