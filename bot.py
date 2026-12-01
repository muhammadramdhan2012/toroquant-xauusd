"""ToroQuant A+B — bot sinyal XAUUSD ke Telegram.

Dijalankan oleh GitHub Actions setiap 15 menit (dipicu cron-job.org).
1. Ambil candle XAU/USD 15m dan 1h dari Twelve Data (gratis).
2. Ubah ke jam server MIFX, bentuk H4 & Daily.
3. Jalankan sistem A+B (sama dengan backtest/EA).
4. Kirim pesan Telegram bila candle 15m terakhir menghasilkan sinyal atau posisi virtual selesai.

Variabel rahasia (GitHub Secrets): TWELVEDATA_API_KEY, TELEGRAM_TOKEN, TELEGRAM_CHAT_ID.
Opsional: LOT (default 0.01), KURS (default 14000), RUN_MODE ("normal" / "test").
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

from tq.core import resample_server, run_system, to_server

LOT = float(os.environ.get("LOT", "0.01"))
KURS = float(os.environ.get("KURS", "14000"))
API = "https://api.twelvedata.com/time_series"


def fetch(interval: str, minutes: int, key: str) -> pd.DataFrame:
    """Ambil candle XAU/USD (UTC), buang candle yang belum close."""
    r = requests.get(API, params=dict(symbol="XAU/USD", interval=interval, outputsize=5000, timezone="UTC",
                                      order="ASC", apikey=key), timeout=30)
    r.raise_for_status()
    js = r.json()
    if js.get("status") != "ok":
        raise RuntimeError(f"Twelve Data error ({interval}): {js.get('message', js)}")
    df = pd.DataFrame(js["values"])
    df.index = pd.to_datetime(df.pop("datetime"))
    df = df[["open", "high", "low", "close"]].astype(float)
    now = pd.Timestamp(datetime.now(timezone.utc)).tz_localize(None)
    return df[df.index + pd.Timedelta(minutes=minutes) <= now]


def usd(pts: float) -> float:
    return pts * LOT * 100.0


def rp(pts: float) -> str:
    v = usd(pts) * KURS
    if abs(v) >= 1_000_000:
        return f"Rp{v / 1e6:.2f} jt".replace(".", ",")
    return f"Rp{v / 1000:.0f} rb"


def fmt_signal(s: dict) -> str:
    d = s["d"]
    arah = "SELL 🔴" if d == 1 else "BUY 🟢"
    risk = d * (s["sl"] - s["ref"])
    target = d * (s["ref"] - s["tp"])
    berlaku = (s["wib_close"] + pd.Timedelta(hours=2)).strftime("%H:%M")
    jenis = "SELL LIMIT" if d == 1 else "BUY LIMIT"
    lebih_baik = "di atas" if d == 1 else "di bawah"
    return (
        f"<b>{arah} XAUUSD — Metode {s['src']}</b>\n"
        f"Candle 15m close: {s['wib_close']:%d %b %H:%M} WIB\n\n"
        f"Harga sinyal: <b>{s['ref']:.2f}</b>\n"
        f"SL: <b>{s['sl']:.2f}</b>\n"
        f"TP: <b>{s['tp']:.2f}</b>\n\n"
        f"Risk ≈ ${usd(risk):.2f} ({rp(risk)})\n"
        f"Target ≈ ${usd(target):.2f} ({rp(target)})\n"
        f"RR 1:{target / risk:.1f}  |  Lot {LOT:.2f}\n\n"
        f"<b>Cara entry:</b>\n"
        f"• Harga MIFX {lebih_baik} {s['ref']:.2f} → {('SELL' if d == 1 else 'BUY')} market sekarang\n"
        f"• Selain itu → pasang <b>{jenis} {s['ref']:.2f}</b>, berlaku sampai {berlaku} WIB\n"
        f"• Batalkan kalau harga sudah menyentuh TP sebelum order terisi\n"
        f"• SL & TP pakai angka di atas, jangan diubah\n\n"
        f"<i>Data Twelve Data, bisa beda ±$0,2–1 dari MIFX. Cek news merah (NFP/CPI/FOMC).</i>"
    )


def fmt_exit(t: dict, wib_close: pd.Timestamp) -> str:
    arah = "SELL" if t["d"] == 1 else "BUY"
    ikon = {"TP": "✅", "SL": "❌", "WAKTU": "⏱"}.get(t["reason"], "")
    jeda = "\n⛔ Jeda 24 jam: jangan ambil sinyal baru dulu." if t["pnl"] < 0 else ""
    return (f"{ikon} <b>Posisi virtual selesai: {t['reason']}</b>\n"
            f"{arah} Metode {t['src']} @ {t['e']:.2f} → keluar {t['exit']:.2f}\n"
            f"Hasil ≈ ${usd(t['pnl']):.2f} ({rp(t['pnl'])})\n"
            f"{wib_close:%d %b %H:%M} WIB{jeda}")


def trend_txt(t: int) -> str:
    return {-1: "▼ TURUN", 1: "▲ NAIK"}.get(t, "◆ TIDAK JELAS")


def fmt_status(R, wib_close: pd.Timestamp, last_price: float) -> str:
    st = R.status
    zs = f"{st['zona_sell'][0]:.2f}–{st['zona_sell'][1]:.2f}" if st["zona_sell"] else "-"
    zb = f"{st['zona_buy'][0]:.2f}–{st['zona_buy'][1]:.2f}" if st["zona_buy"] else "-"
    p = R.position
    pos = "tidak ada" if p is None else f"{'SELL' if p['d'] == 1 else 'BUY'} {p['src']} @ {p['e']:.2f} (SL {p['sl']:.2f} / TP {p['tp']:.2f})"
    cd = pd.Timestamp(R.cooldown_until)
    return (f"📊 <b>Status ToroQuant A+B</b> — {wib_close:%d %b %H:%M} WIB\n"
            f"Harga: {last_price:.2f}\n"
            f"Trend Daily: {trend_txt(st['trD'])} | 4H: {trend_txt(st['tr4'])} | 1H: {trend_txt(st['tr1'])}\n"
            f"Zona A SELL: {zs}\nZona A BUY: {zb}\n"
            f"Posisi virtual: {pos}\n"
            f"Bot berjalan normal ✅")


def send(token: str, chat_id: str, text: str) -> None:
    r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      data=dict(chat_id=chat_id, text=text, parse_mode="HTML", disable_web_page_preview="true"), timeout=30)
    if not r.ok:
        raise RuntimeError(f"Telegram error: {r.status_code} {r.text}")


STATE = "state.json"
LOOKBACK = pd.Timedelta(hours=3)   # sinyal yang lebih lama dari ini tidak dikirim lagi


def load_state() -> dict:
    try:
        with open(STATE) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def main() -> int:
    key, token, chat = (os.environ.get(k, "").strip() for k in ("TWELVEDATA_API_KEY", "TELEGRAM_TOKEN", "TELEGRAM_CHAT_ID"))
    if not (key and token and chat):
        print("Secrets belum lengkap: TWELVEDATA_API_KEY, TELEGRAM_TOKEN, TELEGRAM_CHAT_ID")
        return 1
    mode = os.environ.get("RUN_MODE", "normal").strip().lower()
    state = load_state()
    last_sent = pd.Timestamp(state.get("last_event_wib", "2000-01-01"))

    m15 = fetch("15min", 15, key)
    h1 = fetch("1h", 60, key)
    M, H1 = to_server(m15, 15), to_server(h1, 60)
    H4, D1 = resample_server(H1, "4h"), resample_server(H1, "1D")
    R = run_system(M, H1, H4, D1)

    wib_close = M["wib_open"] + pd.Timedelta(minutes=15)
    now_wib = pd.Timestamp(datetime.now(timezone.utc)).tz_localize(None) + pd.Timedelta(hours=7)
    print(f"Candle 15m terakhir close {wib_close.iloc[-1]} WIB | harga {M['close'].iloc[-1]:.2f} | status {R.status}")

    # kejadian baru: belum pernah dikirim dan tidak lebih tua dari LOOKBACK
    events = [(s["wib_close"], fmt_signal(s)) for s in R.signals]
    events += [(wib_close.iloc[t["exit_i"]], fmt_exit(t, wib_close.iloc[t["exit_i"]])) for t in R.exits]
    events = sorted((e for e in events if e[0] > last_sent and e[0] >= now_wib - LOOKBACK), key=lambda e: e[0])

    msgs = [m for _, m in events]
    today = now_wib.strftime("%Y-%m-%d")
    if mode == "test" or (now_wib.hour >= 7 and state.get("last_status_date") != today):
        msgs.append(fmt_status(R, wib_close.iloc[-1], M["close"].iloc[-1]))
        if mode != "test":
            state["last_status_date"] = today
    for m in msgs:
        send(token, chat, m)
    if events:
        state["last_event_wib"] = str(events[-1][0])
    with open(STATE, "w") as f:
        json.dump(state, f, indent=1, sort_keys=True)
    print(f"Terkirim {len(msgs)} pesan")
    return 0


if __name__ == "__main__":
    sys.exit(main())
