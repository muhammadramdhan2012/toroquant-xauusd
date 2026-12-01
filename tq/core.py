"""Inti sistem ToroQuant A+B untuk bot sinyal.

Logika sama dengan backtest (sim_pine.py), indikator Pine, dan EA MT5:
- Metode A: trend Daily -> zona retest breakout H1 -> candle penolakan 15m, TP 2R.
- Metode B: breakout-jeda H1/H4, TP struktur (RR >= 2), hanya jam 07:00-23:59 WIB.
- Satu posisi, risk 5-75 poin, jeda 24 jam setelah rugi, tutup paksa 120 jam.

Semua waktu di DataFrame memakai JAM SERVER MIFX (GMT+2, GMT+3 saat DST AS),
supaya candle H4 dan Daily sama dengan MT5.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .engine import gen_breakout, is_rejection, leg_context, make_bars, structure_trend
from .mtf import h1_zones

RMIN, RMAX = 5.0, 75.0
SPREAD = 0.30
HOLD = np.timedelta64(120, "h")
COOL = np.timedelta64(24, "h")


# ------------------------------------------------------------------ waktu
def us_dst(t_utc: pd.DatetimeIndex) -> np.ndarray:
    """True jika tanggal berada dalam DST AS (Minggu ke-2 Maret s/d Minggu ke-1 November)."""
    out = np.zeros(len(t_utc), bool)
    years = np.unique(t_utc.year)
    for y in years:
        mar = pd.date_range(f"{y}-03-01", f"{y}-03-31", freq="D")
        nov = pd.date_range(f"{y}-11-01", f"{y}-11-30", freq="D")
        s, e = mar[mar.dayofweek == 6][1], nov[nov.dayofweek == 6][0]
        m = t_utc.year == y
        out[m] = (t_utc[m] >= s) & (t_utc[m] < e)
    return out


def to_server(df_utc: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """Ubah index UTC ke jam server MIFX + tambah kolom close_time & wib_open."""
    t = pd.DatetimeIndex(df_utc.index)
    off = np.where(us_dst(t), 3, 2)
    srv = t + pd.to_timedelta(off, unit="h")
    out = df_utc[["open", "high", "low", "close"]].astype(float).copy()
    out.index = pd.DatetimeIndex(srv, name="time")
    out["close_time"] = out.index + pd.Timedelta(minutes=minutes)
    out["wib_open"] = t + pd.Timedelta(hours=7)
    return out[~out.index.duplicated()].sort_index()


def resample_server(h1: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Bentuk H4 / D1 dari H1 jam server (batas candle sama dengan MT5)."""
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "wib_open": "first"}
    d = h1.resample(rule).agg(agg).dropna(subset=["open"])
    d["close_time"] = d.index + pd.Timedelta(rule)   # candle terakhir yang belum selesai punya close_time di masa depan -> tidak dipakai
    return d


# ------------------------------------------------------------------ simulasi
@dataclass
class Result:
    trades: list = field(default_factory=list)       # posisi virtual yang sudah selesai
    signals: list = field(default_factory=list)      # sinyal yang akan dieksekusi di candle berikutnya
    exits: list = field(default_factory=list)        # posisi virtual yang selesai
    position: dict | None = None                     # posisi virtual yang masih terbuka
    cooldown_until: np.datetime64 | None = None
    status: dict = field(default_factory=dict)


def run_system(M: pd.DataFrame, H1: pd.DataFrame, H4: pd.DataFrame, D1: pd.DataFrame,
               use_a: bool = True, use_b: bool = True) -> Result:
    ct = M["close_time"].to_numpy()
    n = len(M)
    o, h, l, c = (M[k].to_numpy() for k in ("open", "high", "low", "close"))
    wib = pd.DatetimeIndex(M["wib_open"])
    t_open = M.index.to_numpy()

    def vis(src_close):
        return np.searchsorted(src_close, ct, side="right") - 1

    # sinyal B: muncul di candle 15m pertama yang close >= close candle sinyal TF besar
    pendB_at: dict[int, tuple] = {}
    for tf, D in (("H1", H1), ("H4", H4)):
        for m in (False, True):
            b = make_bars(D, m)
            s = b.sign
            for cnd in gen_breakout(b, leg_context(b), (0.0, 1e9)):
                k = int(np.searchsorted(ct, b.t_close[cnd["signal_i"]], side="left"))
                if k < n and k not in pendB_at:
                    pendB_at[k] = (s, s * cnd["sl"], s * cnd["tp_struct"], f"B-{tf}")
    # zona A (dari H1) per candle 15m
    zone = {}
    for m in (False, True):
        b1 = make_bars(H1, m)
        z = h1_zones(b1, "R")
        j = vis(b1.t_close)
        zone[-1 if m else 1] = (np.where(j >= 0, z["lo"][j], np.nan), np.where(j >= 0, z["hi"][j], np.nan),
                                np.where(j >= 0, z["id"][j], -1))
    jd, j4, j1 = vis(D1["close_time"].to_numpy()), vis(H4["close_time"].to_numpy()), vis(H1["close_time"].to_numpy())
    trD = np.where(jd >= 0, structure_trend(D1)[np.clip(jd, 0, None)], 0)
    tr4 = np.where(j4 >= 0, structure_trend(H4)[np.clip(j4, 0, None)], 0)
    tr1 = np.where(j1 >= 0, structure_trend(H1)[np.clip(j1, 0, None)], 0)
    b15 = {1: make_bars(M, False), -1: make_bars(M, True)}
    atr15 = b15[1].atr
    hi8 = {1: pd.Series(b15[1].h).rolling(8).max().to_numpy(), -1: pd.Series(b15[-1].h).rolling(8).max().to_numpy()}

    R = Result()
    pos = None
    cd = np.datetime64("1900-01-01")
    used = {1: -2, -1: -2}
    pA = pB = None
    for i in range(n):
        # 1. entry di open candle ini (sinyal dari candle sebelumnya)
        if pos is None and t_open[i] >= cd and (pA or pB):
            cand = None
            if pA:
                d, sl = pA
                rk = d * (sl - o[i])
                if RMIN <= rk <= RMAX:
                    cand = (d, sl, o[i] - d * 2 * rk, "A")
            if cand is None and pB:
                d, sl, tp, src = pB
                rk, rw = d * (sl - o[i]), d * (o[i] - tp)
                if RMIN <= rk <= RMAX and rw >= 2 * rk and wib[i].hour >= 7:
                    cand = (d, sl, tp, src)
            if cand:
                pos = dict(d=cand[0], e=o[i], sl=cand[1], tp=cand[2], src=cand[3], i=i)
        pA = pB = None
        # 2. exit
        if pos:
            d = pos["d"]
            ex = why = None
            hs, ls = (h[i], l[i]) if d == 1 else (l[i], h[i])
            if i > pos["i"] and d * (o[i] - pos["sl"]) >= 0:
                ex, why = o[i], "SL"
            elif d * (hs - pos["sl"]) >= 0:
                ex, why = pos["sl"], "SL"
            elif d * (pos["tp"] - ls) >= 0:
                ex, why = ((min if d == 1 else max)(o[i], pos["tp"]) if i > pos["i"] else pos["tp"]), "TP"
            elif ct[i] - t_open[pos["i"]] >= HOLD:
                ex, why = c[i], "WAKTU"
            if ex is not None:
                pnl = d * (pos["e"] - ex) - SPREAD
                tr = dict(pos, exit=ex, reason=why, pnl=pnl, exit_i=i)
                R.trades.append(tr)
                R.exits.append(tr)
                if pnl < 0:
                    cd = ct[i] + COOL
                pos = None
        # 3. sinyal B baru
        if use_b and i in pendB_at:
            pB = pendB_at[i]
        # 4. sinyal A di candle 15m ini
        if use_a:
            for d in (1, -1):
                if pA:
                    break
                lo_, hi_, zid = zone[d][0][i], zone[d][1][i], zone[d][2][i]
                if zid < 0 or trD[i] != -d or np.isnan(atr15[i]) or zid == used[d]:
                    continue
                bb = b15[d]
                if bb.h[i] >= hi_:
                    used[d] = zid
                    continue
                if lo_ <= bb.h[i] <= hi_ and bb.c[i] < hi_ and is_rejection(bb, i):
                    used[d] = zid
                    pA = (d, d * (hi8[d][i] + 0.3 * atr15[i]))
        # 5. catat sinyal yang akan dieksekusi di candle berikutnya (harga acuan = close candle ini)
        if (pA or pB) and pos is None and ct[i] >= cd:
            ref = c[i]
            sig = None
            if pA:
                d, sl = pA
                rk = d * (sl - ref)
                if RMIN <= rk <= RMAX:
                    sig = dict(d=d, ref=ref, sl=sl, tp=ref - d * 2 * rk, src="A")
            if sig is None and pB:
                d, sl, tp, src = pB
                rk, rw = d * (sl - ref), d * (ref - tp)
                if RMIN <= rk <= RMAX and rw >= 2 * rk and (wib[i] + pd.Timedelta(minutes=15)).hour >= 7:
                    sig = dict(d=d, ref=ref, sl=sl, tp=tp, src=src)
            if sig:
                sig.update(i=i, bar_close=ct[i], wib_close=wib[i] + pd.Timedelta(minutes=15))
                R.signals.append(sig)
    R.position = pos
    R.cooldown_until = cd
    last = n - 1
    R.status = dict(trD=int(trD[last]), tr4=int(tr4[last]), tr1=int(tr1[last]),
                    zona_sell=(zone[1][0][last], zone[1][1][last]) if zone[1][2][last] >= 0 else None,
                    zona_buy=(-zone[-1][1][last], -zone[-1][0][last]) if zone[-1][2][last] >= 0 else None)
    return R
