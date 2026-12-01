"""Mesin backtest Rencana v2 (Style 1a, 1b, 2), BUY dan SELL.

Prinsip:
- Semua logika ditulis untuk arah SELL. Arah BUY dijalankan pada data yang
  dicerminkan (high' = -low, low' = -high), sehingga aturannya identik.
- Sinyal hanya dari candle yang sudah close; entry di OPEN candle berikutnya.
- Swing (ZigZag) hanya dipakai setelah terkonfirmasi.
- Kalau satu candle menyentuh SL dan TP sekaligus, dianggap SL dulu.
- Semua kandidat trade disimulasikan dulu, lalu digabung dengan aturan
  "satu posisi per style" (dan aturan eksekusi untuk versi EKSEKUSI).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .swings import atr as compute_atr
from .swings import zigzag

SPREAD = 0.30
SL_SLIP = 0.50


# ----------------------------------------------------------------- data
@dataclass
class Bars:
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    atr: np.ndarray
    t_open: np.ndarray
    t_close: np.ndarray
    wib: np.ndarray
    sign: int            # +1 = asli (SELL), -1 = dicerminkan (BUY)
    df: pd.DataFrame     # versi (mungkin dicerminkan) untuk zigzag


def make_bars(df: pd.DataFrame, mirror: bool, atr_n: int = 14) -> Bars:
    if mirror:
        d = pd.DataFrame({"open": -df["open"], "high": -df["low"], "low": -df["high"], "close": -df["close"]}, index=df.index)
    else:
        d = df[["open", "high", "low", "close"]].copy()
    return Bars(
        o=d["open"].to_numpy(), h=d["high"].to_numpy(), l=d["low"].to_numpy(), c=d["close"].to_numpy(),
        atr=compute_atr(d, atr_n).to_numpy(),
        t_open=df.index.to_numpy(), t_close=df["close_time"].to_numpy(),
        wib=df["wib_open"].to_numpy(), sign=-1 if mirror else 1, df=d,
    )


# -------------------------------------------------------------- konteks leg
def leg_context(b: Bars, k: float = 3.0, atr_n: int = 14) -> dict[str, np.ndarray]:
    """Status leg turun per candle (arah SELL): A, prevA, B, B_i, puncak pantulan, patah."""
    n = len(b.c)
    highs = sorted((p for p in zigzag(b.df, k, atr_n) if p.kind == "H"), key=lambda p: p.confirm_i)
    A = np.full(n, np.nan); prevA = np.full(n, np.nan); B = np.full(n, np.nan)
    Bi = np.full(n, -1); bounce = np.full(n, np.nan); broken = np.zeros(n, bool)
    hp = -1
    a = pa = bv = bh = np.nan
    a_i = bi = -1
    brk = False
    for t in range(n):
        while hp + 1 < len(highs) and highs[hp + 1].confirm_i <= t:
            hp += 1
            a, a_i = highs[hp].price, highs[hp].i
            pa = highs[hp - 1].price if hp >= 1 else np.nan
            seg = b.l[a_i + 1 : t + 1]
            if len(seg):
                bi = a_i + 1 + int(np.argmin(seg)); bv = b.l[bi]
                hs = b.h[bi + 1 : t + 1]
                bh = hs.max() if len(hs) else np.nan
                brk = bool(len(hs) and hs.max() > a)
            else:
                bi, bv, bh, brk = -1, np.nan, np.nan, False
        if not np.isnan(bv) and t > bi:
            if b.l[t] < bv:
                bv, bi, bh, brk = b.l[t], t, np.nan, False
            else:
                bh = b.h[t] if np.isnan(bh) else max(bh, b.h[t])
                if b.h[t] > a:
                    brk = True
        A[t], prevA[t], B[t], Bi[t], bounce[t], broken[t] = a, pa, bv, bi, bh, brk
    return {"A": A, "prevA": prevA, "B": B, "Bi": Bi, "bounce": bounce, "broken": broken}


def structure_trend(df: pd.DataFrame, k: float = 3.0, atr_n: int = 14) -> np.ndarray:
    """Trend struktur per candle (sesudah close): -1 turun, +1 naik, 0 tidak jelas."""
    piv = sorted(zigzag(df[["open", "high", "low", "close"]], k, atr_n), key=lambda p: p.confirm_i)
    n = len(df)
    out = np.zeros(n, int)
    Hs: list[float] = []
    Ls: list[float] = []
    j = 0
    for t in range(n):
        while j < len(piv) and piv[j].confirm_i <= t:
            (Hs if piv[j].kind == "H" else Ls).append(piv[j].price)
            j += 1
        if len(Hs) >= 2 and len(Ls) >= 2:
            if Hs[-1] < Hs[-2] and Ls[-1] < Ls[-2]:
                out[t] = -1
            elif Hs[-1] > Hs[-2] and Ls[-1] > Ls[-2]:
                out[t] = 1
    return out


def map_state(src_close: np.ndarray, src_state: np.ndarray, dst_close: np.ndarray, fill=0) -> np.ndarray:
    """Status TF lain yang SUDAH diketahui saat candle tujuan close."""
    idx = np.searchsorted(src_close, dst_close, side="right") - 1
    out = np.where(idx >= 0, src_state[np.clip(idx, 0, None)], fill)
    return out


def is_rejection(b: Bars, t: int) -> bool:
    o, h, l, c = b.o[t], b.h[t], b.l[t], b.c[t]
    rng = h - l
    if rng <= 0 or t < 1:
        return False
    wick = (h - max(o, c)) >= abs(c - o) and (c - l) <= 0.5 * rng
    po, pc = b.o[t - 1], b.c[t - 1]
    engulf = pc > po and c < o and o >= pc and c <= po
    return bool(wick or engulf)


# --------------------------------------------------------------- sinyal
def gen_pullback(b: Bars, ctx: dict, zone: tuple[float, float], risk_rng: tuple[float, float],
                 allowed: np.ndarray | None = None, min_leg_atr: float = 4.0, sl_buf: float = 0.3,
                 tp_buf: float = 0.1) -> list[dict]:
    out = []
    n = len(b.c)
    for t in range(1, n - 1):
        A, pA, B, Bi = ctx["A"][t], ctx["prevA"][t], ctx["B"][t], ctx["Bi"][t]
        at = b.atr[t]
        if np.isnan(A) or np.isnan(pA) or np.isnan(B) or np.isnan(at) or not A < pA or Bi >= t:
            continue
        if ctx["broken"][t] or b.h[t] >= A:
            continue
        if allowed is not None and not allowed[t]:
            continue
        leg = A - B
        if leg < min_leg_atr * at:
            continue
        r = (b.h[t] - B) / leg
        if not (zone[0] <= r <= zone[1]) or not is_rejection(b, t):
            continue
        peak = b.h[t] if np.isnan(ctx["bounce"][t]) else max(ctx["bounce"][t], b.h[t])
        sl = peak + sl_buf * at
        entry = b.o[t + 1]
        risk = sl - entry
        if not (risk_rng[0] <= risk <= risk_rng[1]):
            continue
        out.append({"setup": "A", "signal_i": t, "entry_i": t + 1, "entry": entry, "sl": sl, "risk": risk,
                    "tp_struct": B + tp_buf * at})
    return out


def gen_breakout(b: Bars, ctx: dict, risk_rng: tuple[float, float], min_leg_atr: float = 4.0,
                 brk_atr: float = 0.1, zone_atr: float = 0.3, window: int = 10, proj: float = 0.618,
                 sl_buf: float = 0.3) -> list[dict]:
    out = []
    n = len(b.c)
    active = False
    level = legv = bo_hi = 0.0
    bo_t = expire = 0
    for t in range(1, n - 1):
        at = b.atr[t]
        if np.isnan(at):
            continue
        A0, pA0, B0, Bi0, brk0 = ctx["A"][t - 1], ctx["prevA"][t - 1], ctx["B"][t - 1], ctx["Bi"][t - 1], ctx["broken"][t - 1]
        valid_prev = (not np.isnan(A0) and not np.isnan(pA0) and not np.isnan(B0) and A0 < pA0
                      and not brk0 and (A0 - B0) >= min_leg_atr * at)
        if valid_prev and b.c[t] < B0 - brk_atr * at:
            active, level, legv, bo_t, bo_hi, expire = True, B0, A0 - B0, t, b.h[t], t + window
            continue
        if not active or t <= bo_t:
            continue
        bo_hi = max(bo_hi, b.h[t])
        if b.h[t] > level + zone_atr * at or t > expire:
            active = False
            continue
        if b.h[t] >= level - zone_atr * at and b.c[t] < level and is_rejection(b, t):
            sl = bo_hi + sl_buf * at
            entry = b.o[t + 1]
            risk = sl - entry
            active = False
            if risk_rng[0] <= risk <= risk_rng[1]:
                out.append({"setup": "B", "signal_i": t, "entry_i": t + 1, "entry": entry, "sl": sl, "risk": risk,
                            "tp_struct": level - proj * legv, "level": level, "bo_i": bo_t})
    return out


# ------------------------------------------------------------- simulasi
def sim_fixed(b: Bars, i0: int, entry: float, sl: float, tp: float, max_bars: int) -> tuple[int, float, str]:
    n = len(b.c)
    last = min(n - 1, i0 + max_bars - 1)
    for i in range(i0, last + 1):
        if b.o[i] >= sl and i > i0:
            return i, b.o[i] + SL_SLIP, "SL"
        if b.h[i] >= sl:
            return i, sl + SL_SLIP, "SL"
        if b.l[i] <= tp:
            return i, (min(b.o[i], tp) if i > i0 else tp), "TP"
    return last, b.c[last], ("TIME" if last == i0 + max_bars - 1 else "OPEN")


@dataclass
class TrailTF:
    close_time: np.ndarray
    c: np.ndarray
    atr: np.ndarray
    lastL: np.ndarray      # swing low terkonfirmasi terakhir sampai candle j
    lastL_id: np.ndarray
    lastH: np.ndarray


def make_trail(b_tf: Bars, k: float = 3.0, atr_n: int = 14) -> TrailTF:
    piv = sorted(zigzag(b_tf.df, k, atr_n), key=lambda p: p.confirm_i)
    n = len(b_tf.c)
    lastL = np.full(n, np.nan); lastH = np.full(n, np.nan); lid = np.full(n, -1)
    j = 0
    cl = ch = np.nan
    cid = -1
    for t in range(n):
        while j < len(piv) and piv[j].confirm_i <= t:
            if piv[j].kind == "L":
                cl, cid = piv[j].price, piv[j].i
            else:
                ch = piv[j].price
            j += 1
        lastL[t], lid[t], lastH[t] = cl, cid, ch
    return TrailTF(b_tf.t_close, b_tf.c, b_tf.atr, lastL, lid, lastH)


def sim_trailing(b: Bars, tr: TrailTF, i0: int, entry: float, sl: float, buf: float = 0.3) -> tuple[int, float, str, int]:
    """Tanpa TP. SL hanya digeser searah profit saat candle TF trailing close menembus swing low terakhir."""
    n = len(b.c)
    j = int(np.searchsorted(tr.close_time, b.t_close[i0 - 1], side="right"))  # candle trailing yang sudah close sebelum entry
    used = -1
    moves = 0
    for i in range(i0, n):
        if b.o[i] >= sl and i > i0:
            return i, b.o[i] + SL_SLIP, "SL", moves
        if b.h[i] >= sl:
            return i, sl + SL_SLIP, "SL", moves
        while j < len(tr.c) and tr.close_time[j] <= b.t_close[i]:
            if j >= 1:
                L_prev, Lid_prev, H_now = tr.lastL[j - 1], tr.lastL_id[j - 1], tr.lastH[j]
                if not np.isnan(L_prev) and tr.c[j] < L_prev and Lid_prev != used and not np.isnan(H_now):
                    new = H_now + buf * tr.atr[j]
                    if new < sl and new > tr.c[j]:
                        sl = new
                        moves += 1
                    used = Lid_prev
            j += 1
    return n - 1, b.c[n - 1], "OPEN", moves


# ------------------------------------------------------------ penggabungan
def to_trade(b: Bars, cand: dict, exit_i: int, exit_px: float, reason: str, style: str, variant: str, extra=None) -> dict:
    pnl = cand["entry"] - exit_px - SPREAD
    s = b.sign
    rec = {
        "style": style, "variant": variant, "dir": "SELL" if s == 1 else "BUY", "setup": cand["setup"],
        "entry_time": b.t_open[cand["entry_i"]], "entry_wib": b.wib[cand["entry_i"]],
        "exit_close_time": b.t_close[exit_i],
        "entry": s * cand["entry"], "sl": s * cand["sl"], "exit": s * exit_px,
        "risk": cand["risk"], "pnl": pnl, "R": pnl / cand["risk"], "reason": reason,
    }
    if extra:
        rec.update(extra)
    return rec


def merge_positions(trades: pd.DataFrame, exec_rules: dict | None = None) -> pd.DataFrame:
    """Satu posisi per style. exec_rules (opsional): jam WIB, jeda/batas SL."""
    if trades.empty:
        return trades
    T = trades.sort_values(["entry_time", "dir"]).reset_index(drop=True)
    keep = []
    busy_until = np.datetime64("1900-01-01")
    cool_until = np.datetime64("1900-01-01")
    day_sl: dict = {}
    for _, r in T.iterrows():
        et = np.datetime64(r["entry_time"])
        if et < busy_until:
            continue
        if exec_rules:
            hr = pd.Timestamp(r["entry_wib"]).hour
            h0, h1 = exec_rules["hours"]
            if not (h0 <= hr <= h1):
                continue
            if exec_rules.get("daily_sl_stop"):
                day = pd.Timestamp(r["entry_wib"]).date()
                if day_sl.get(day, 0) >= exec_rules["daily_sl_stop"]:
                    continue
            elif et < cool_until:
                continue
        keep.append(r)
        busy_until = np.datetime64(r["exit_close_time"])
        if exec_rules and r["reason"] == "SL" and r["pnl"] < 0:
            if exec_rules.get("daily_sl_stop"):
                day = pd.Timestamp(r["entry_wib"]).date()
                day_sl[day] = day_sl.get(day, 0) + 1
            else:
                cool_until = busy_until + np.timedelta64(int(exec_rules.get("cooldown_h", 24) * 3600), "s")
    return pd.DataFrame(keep).reset_index(drop=True)
