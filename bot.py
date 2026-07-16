"""
GoldBot - XAUUSD signal bot.

Polls Yahoo Finance (COMEX gold futures, GC=F) for the current gold price
every 5 minutes, runs a 10-indicator technical confluence score (RSI,
StochRSI, MACD, EMA, Bollinger Bands, ATR, Williams %R, CCI, ADX,
Supertrend), cross-checks the 1H trend, tags the current trading session
and volatility regime, computes classic pivot points / support-resistance
/ Fibonacci levels, asks Gemini for a short chart read, renders a chart,
and pushes ONE Telegram message + chart image with direction (always
BUY or SELL), confidence, a confluence score bar, entry, a single
stop-loss, and a 6-level take-profit ladder (TP1-TP6), plus a
suggested position size, DXY correlation note, and daily range. Open
trades are tracked in SQLite with near-miss alerts, one-time TP-rung
progress alerts (with a breakeven suggestion after TP1), automatic
close-out on TP6/SL, win/loss streaks, and daily/weekly performance
reports. On-demand Telegram commands (/stats, /positions, /tp,
/history, /streak, /price, /session, /risk, /mute, /resume, /export,
/help) answer independent of the loop.
"""

import csv
import html
import io
import os
import sqlite3
import threading
import time
from datetime import date, datetime, timedelta, timezone

import matplotlib

matplotlib.use("Agg")  # headless: never try to open a GUI window
import matplotlib.pyplot as plt
import requests
from dotenv import load_dotenv
from matplotlib.patches import Rectangle

load_dotenv()


def _clean_env(name):
    val = os.getenv(name)
    return val.strip() if val else val


TELEGRAM_TOKEN = _clean_env("TELEGRAM_TOKEN")
TELEGRAM_CHAT_ID = _clean_env("TELEGRAM_CHAT_ID")
GEMINI_KEY = _clean_env("GEMINI_KEY")
GOLD_API_KEY = _clean_env("GOLD_API_KEY")

GEMINI_MODEL_NAME = "gemini-flash-latest"
_gemini_model = None
if GEMINI_KEY:
    import google.generativeai as genai

    genai.configure(api_key=GEMINI_KEY)
    _gemini_model = genai.GenerativeModel(GEMINI_MODEL_NAME)

# ── SETTINGS ──
RISK_RR = 2.0
SL_ATR_MULTIPLIER = 1.5
COOLDOWN_MINUTES = 5  # send an update every loop (loop itself runs every 5 min)
CHART_CANDLES = 150
LOOP_SECONDS = 300  # 5 minutes
FALLBACK_ATR = 2.0  # used only if we don't have enough candles yet
NEAR_MISS_THRESHOLD = 0.15  # alert when within 15% of SL/TP1 distance
TP_RR_LEVELS = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0]  # TP1..TP6, as multiples of SL distance
TP_COLORS = ["#7CFC00", "#32CD32", "lime", "#00FA9A", "#00FFAA", "#00FFFF"]
DXY_SYMBOL = "DX-Y.NYB"

# ── RUNTIME STATE ──
last_signal = None
price_history = []
last_alert_time = datetime.min
last_stats_date = date.today()
last_weekly_date = date.today()
_update_offset = None
muted = False
risk_balance = None
risk_percent = 1.0
pending_risk_step = None  # None | "equity" | "percent" — /risk conversational setup
warned_trades = set()
last_full_state = {}  # cached snapshot of the last computed loop iteration, for /chart

DB_PATH = os.path.join(os.path.dirname(__file__), "goldbot.db")
conn = sqlite3.connect(DB_PATH, check_same_thread=False)
c = conn.cursor()
c.execute(
    """CREATE TABLE IF NOT EXISTS signals
       (id INTEGER PRIMARY KEY, time TEXT, signal TEXT, entry REAL, sl REAL, tp REAL,
        result TEXT, pnl REAL, reason TEXT)"""
)
conn.commit()
# Migrate older DBs created before the `sl` / `tp1..tp6` columns existed.
c.execute("PRAGMA table_info(signals)")
_existing_cols = {row[1] for row in c.fetchall()}
if "sl" not in _existing_cols:
    c.execute("ALTER TABLE signals ADD COLUMN sl REAL")
    conn.commit()
for _i in range(1, 7):
    _col = f"tp{_i}"
    if _col not in _existing_cols:
        c.execute(f"ALTER TABLE signals ADD COLUMN {_col} REAL")
        conn.commit()
if "size_oz" not in _existing_cols:
    c.execute("ALTER TABLE signals ADD COLUMN size_oz REAL")
    conn.commit()


# ── INDICATORS ──
def rsi_series(prices, period=14):
    """Rolling RSI over the whole series (needed for Stochastic RSI)."""
    if len(prices) < period + 1:
        return [50.0] * len(prices)
    out = [50.0] * period
    for i in range(period, len(prices)):
        window = prices[i - period : i + 1]
        deltas = [window[j] - window[j - 1] for j in range(1, len(window))]
        gains = [d for d in deltas if d > 0]
        losses = [-d for d in deltas if d < 0]
        avg_gain = sum(gains) / period if gains else 0
        avg_loss = sum(losses) / period if losses else 1e-10
        rs = avg_gain / avg_loss
        out.append(100 - (100 / (1 + rs)))
    return out


def rsi(prices, period=14):
    return rsi_series(prices, period)[-1]


def stoch_rsi(prices, period=14):
    rsis = rsi_series(prices, period)
    if len(rsis) < period:
        return 50.0
    window = rsis[-period:]
    lo, hi = min(window), max(window)
    if hi - lo < 1e-9:
        return 50.0
    return (rsis[-1] - lo) / (hi - lo) * 100


def ema(prices, period):
    if len(prices) < period:
        return prices[-1]
    k = 2.0 / (period + 1.0)
    ema_val = sum(prices[:period]) / period
    for p in prices[period:]:
        ema_val = p * k + ema_val * (1 - k)
    return ema_val


def macd(prices):
    if len(prices) < 26:
        return 0.0, 0.0
    macd_line = ema(prices, 12) - ema(prices, 26)
    signal_line = ema([macd_line], 9)
    return macd_line, signal_line


def bollinger(prices, period=20, dev=2):
    if len(prices) < period:
        return prices[-1], prices[-1], prices[-1]
    window = prices[-period:]
    mid = sum(window) / period
    std = (sum((p - mid) ** 2 for p in window) / period) ** 0.5
    return mid, mid + dev * std, mid - dev * std


def atr(highs, lows, closes, period=14):
    if len(closes) < period + 1:
        return FALLBACK_ATR
    tr = [
        max(h - l, abs(h - closes[i - 1]), abs(l - closes[i - 1]))
        for i, (h, l) in enumerate(zip(highs[1:], lows[1:]), 1)
    ]
    return sum(tr[-period:]) / period


def williams_r(highs, lows, closes, period=14):
    if len(closes) < period:
        return -50.0
    hh, ll = max(highs[-period:]), min(lows[-period:])
    if hh - ll < 1e-9:
        return -50.0
    return (hh - closes[-1]) / (hh - ll) * -100


def cci(highs, lows, closes, period=20):
    if len(closes) < period:
        return 0.0
    tp = [(h + l + cl) / 3 for h, l, cl in zip(highs[-period:], lows[-period:], closes[-period:])]
    sma = sum(tp) / period
    mad = sum(abs(x - sma) for x in tp) / period
    if mad < 1e-9:
        return 0.0
    return (tp[-1] - sma) / (0.015 * mad)


def adx(highs, lows, closes, period=14):
    """Simplified trend-strength proxy (0-100, higher = stronger trend)."""
    if len(closes) < period * 2:
        return 20.0
    plus_dm, minus_dm, trs = [], [], []
    for i in range(1, len(closes)):
        up = highs[i] - highs[i - 1]
        down = lows[i - 1] - lows[i]
        plus_dm.append(up if (up > down and up > 0) else 0)
        minus_dm.append(down if (down > up and down > 0) else 0)
        trs.append(max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1])))
    period_tr = sum(trs[-period:])
    if period_tr < 1e-9:
        return 20.0
    plus_di = 100 * sum(plus_dm[-period:]) / period_tr
    minus_di = 100 * sum(minus_dm[-period:]) / period_tr
    if plus_di + minus_di < 1e-9:
        return 20.0
    return 100 * abs(plus_di - minus_di) / (plus_di + minus_di)


def supertrend_signal(highs, lows, closes, period=10, mult=3.0):
    """Simplified Supertrend-style directional proxy using ATR bands."""
    atr_val = atr(highs, lows, closes, period)
    hl2 = (highs[-1] + lows[-1]) / 2
    lower = hl2 - mult * atr_val
    sma_p = sum(closes[-period:]) / period
    return "BUY" if closes[-1] > lower and closes[-1] > sma_p else "SELL"


def fib_levels(closes, lookback=100):
    window = closes[-lookback:]
    hi, lo = max(window), min(window)
    diff = hi - lo
    return {
        "0.236": hi - 0.236 * diff,
        "0.382": hi - 0.382 * diff,
        "0.5": hi - 0.5 * diff,
        "0.618": hi - 0.618 * diff,
        "0.786": hi - 0.786 * diff,
    }


def recent_support_resistance(closes, lookback=50):
    window = closes[-lookback:]
    return max(window), min(window)


# ── GOLD PRICE FEED ──
# Uses Yahoo Finance's public chart endpoint for COMEX gold futures (GC=F),
# which tracks spot XAUUSD closely and needs no account/API key. This also
# gives real 5-minute OHLC history (rather than a synthesized series), so
# the indicators below are computed on genuine candles.
GOLD_SYMBOL = "GC=F"


def get_gold_data(interval="5m", range_="1d", min_candles=30, quiet=False):
    try:
        r = requests.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{GOLD_SYMBOL}",
            params={"interval": interval, "range": range_},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=10,
        )
        r.raise_for_status()
        data = r.json()
        result = data.get("chart", {}).get("result")
        if not result:
            if not quiet:
                print(f"[PRICE ERROR] {data.get('chart', {}).get('error')}")
            return None, None, None

        quote = result[0]["indicators"]["quote"][0]
        closes, highs, lows = [], [], []
        for cl, hi, lo in zip(
            quote.get("close", []), quote.get("high", []), quote.get("low", [])
        ):
            if cl is None or hi is None or lo is None:
                continue
            closes.append(cl)
            highs.append(hi)
            lows.append(lo)

        if len(closes) < min_candles:
            # Thin candle count usually means we're right after the daily
            # COMEX halt/reopen and "1d" range hasn't filled back up yet.
            # Retry once with a wider range before giving up for real.
            if range_ == "1d":
                return get_gold_data(interval=interval, range_="5d", min_candles=min_candles, quiet=quiet)
            if not quiet:
                print(f"[PRICE ERROR] Not enough candles yet ({len(closes)})")
            return None, None, None

        if not quiet:
            print(f"[PRICE] Gold (COMEX GC=F): ${closes[-1]:.2f}")
        return closes, highs, lows
    except Exception as e:
        if not quiet:
            print(f"[PRICE ERROR] {e}")
        return None, None, None


def get_goldapi_price():
    """Live XAUUSD spot price from goldapi.io, used as the real reference
    price shown to the user (Yahoo's GC=F futures price can drift from spot
    by a few dollars). Falls back silently to None if unavailable so the
    bot always keeps running off the Yahoo candle history either way."""
    if not GOLD_API_KEY:
        return None
    try:
        r = requests.get(
            "https://www.goldapi.io/api/XAU/USD",
            headers={"x-access-token": GOLD_API_KEY, "Content-Type": "application/json"},
            timeout=8,
        )
        r.raise_for_status()
        data = r.json()
        price = data.get("price")
        if price is None:
            print(f"[GOLDAPI ERROR] Unexpected response: {data}")
            return None
        return float(price)
    except Exception as e:
        print(f"[GOLDAPI ERROR] {e}")
        return None


def get_htf_trend():
    """1-hour trend confirmation: EMA20 vs EMA50 on hourly candles."""
    closes, _, _ = get_gold_data(interval="60m", range_="10d", min_candles=55, quiet=True)
    if not closes:
        return None
    return "BUY" if ema(closes, 20) > ema(closes, 50) else "SELL"


def get_daily_trend():
    """Bigger-picture daily bias: EMA5 vs EMA20 on daily candles, separate
    from the 1H HTF check above so the two can be shown side by side."""
    closes, _, _ = get_gold_data(interval="1d", range_="60d", min_candles=20, quiet=True)
    if not closes:
        return None
    return "BUY" if ema(closes, 5) > ema(closes, 20) else "SELL"


def build_indicator_breakdown(checks, signal):
    """Turn the shared checklist into a short 'confirmed by' list for the
    winning direction, e.g. ['RSI extreme', 'MACD cross', 'Supertrend']."""
    hits = []
    for label, buy_cond, sell_cond in checks:
        cond = buy_cond if signal == "BUY" else sell_cond
        if cond:
            hits.append(label)
    return hits


def get_pivot_levels():
    """Classic daily floor-trader pivots from the prior completed day."""
    closes, highs, lows = get_gold_data(interval="1d", range_="10d", min_candles=2, quiet=True)
    if not closes:
        return None
    idx = -2 if len(closes) >= 2 else -1
    h, l, cl = highs[idx], lows[idx], closes[idx]
    pivot = (h + l + cl) / 3
    return {
        "pivot": pivot,
        "r1": 2 * pivot - l,
        "s1": 2 * pivot - h,
        "r2": pivot + (h - l),
        "s2": pivot - (h - l),
    }


def get_dollar_index_trend():
    """Real DXY fetch, separate symbol from gold. Wrapped defensively so a
    feed hiccup never breaks the gold signal loop."""
    try:
        r = requests.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{DXY_SYMBOL}",
            params={"interval": "60m", "range": "10d"},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=8,
        )
        r.raise_for_status()
        data = r.json()
        result = data.get("chart", {}).get("result")
        if not result:
            return None
        quote = result[0]["indicators"]["quote"][0]
        closes = [x for x in quote.get("close", []) if x is not None]
        if len(closes) < 55:
            return None
        return "UP" if ema(closes, 20) > ema(closes, 50) else "DOWN"
    except Exception:
        return None


def get_day_range():
    """Today's daily-candle high/low, for a quick range reference."""
    try:
        closes, highs, lows = get_gold_data(
            interval="1d", range_="5d", min_candles=1, quiet=True
        )
        if not closes:
            return None
        return highs[-1], lows[-1]
    except Exception:
        return None


def score_bar(score, max_score=10):
    """Small visual confluence meter, e.g. '▓▓▓▓▓▓░░░░ 6/10'."""
    score = max(0, min(score, max_score))
    filled = "▓" * score
    empty = "░" * (max_score - score)
    return f"{filled}{empty} {score}/{max_score}"


def get_session():
    hour = datetime.now(timezone.utc).hour
    tags = []
    if 0 <= hour < 8:
        tags.append("🌏 Asian")
    if 7 <= hour < 16:
        tags.append("🇬🇧 London")
    if 12 <= hour < 21:
        tags.append("🗽 New York")
    if not tags:
        tags.append("🌙 Off-hours")
    return " + ".join(tags)


def volatility_state(atr_val, highs, lows, closes):
    long_atr = atr(highs, lows, closes, period=50) if len(closes) >= 51 else atr_val
    if long_atr <= 0:
        return "⚖️ Normal", 1.0
    ratio = atr_val / long_atr
    if ratio > 1.3:
        return "🔥 High", 1.3
    if ratio < 0.7:
        return "💤 Low", 0.85
    return "⚖️ Normal", 1.0


def confidence_label(score, signal, htf_trend):
    """Turn the raw confluence score (0-10) plus higher-timeframe agreement
    into a Strong/Moderate/Weak call, and always resolve to a direction —
    never sits on the fence."""
    if score >= 7:
        level = 2
    elif score >= 4:
        level = 1
    else:
        level = 0

    aligned = None
    if htf_trend:
        aligned = htf_trend == signal
        level = min(level + 1, 2) if aligned else max(level - 1, 0)

    label = ["🌤 WEAK", "⚡ MODERATE", "🔥 STRONG"][level]
    return label, aligned


def get_streak():
    c.execute("SELECT result FROM signals WHERE result IN ('WIN','LOSS') ORDER BY id DESC")
    rows = [r[0] for r in c.fetchall()]
    if not rows:
        return 0, None
    streak_type = rows[0]
    count = 0
    for r in rows:
        if r == streak_type:
            count += 1
        else:
            break
    return count, streak_type


def suggest_position_size(sl_dist):
    if not risk_balance or sl_dist <= 0:
        return None
    risk_amount = risk_balance * (risk_percent / 100.0)
    size_oz = risk_amount / sl_dist
    lots = size_oz / 100.0  # 1 standard XAU lot ≈ 100 oz
    return (
        f"💼 Suggested size: <code>{size_oz:.2f} oz</code> (~{lots:.2f} standard lots) "
        f"risking ${risk_amount:.2f} ({risk_percent:.1f}% of ${risk_balance:.0f})"
    )


# ── CHART ──
def create_chart(price, closes, tps, sl, signal):
    """tps is a list of 6 take-profit levels (TP1..TP6, nearest to farthest)."""
    plt.style.use("dark_background")
    fig, (ax, ax_rsi) = plt.subplots(
        2, 1, figsize=(9, 6), dpi=120, gridspec_kw={"height_ratios": [3, 1]}, sharex=False
    )
    window_closes = closes[-CHART_CANDLES:]
    ax.plot(window_closes, color="#FFD700", linewidth=1.5)

    for i, tp_val in enumerate(tps):
        ax.axhline(
            y=tp_val,
            color=TP_COLORS[i % len(TP_COLORS)],
            linestyle="--",
            linewidth=1.3 if i == 1 else 1,
            alpha=1.0 if i == 1 else 0.55,
            label=f"TP{i + 1} ${tp_val:.2f}",
        )
    ax.axhline(y=sl, color="red", linestyle="--", linewidth=1.3, label=f"SL ${sl:.2f}")
    ax.axhline(y=price, color="white", linestyle="-", linewidth=1, alpha=0.7)

    # Fibonacci retracement overlay
    try:
        fibs = fib_levels(closes, lookback=min(100, len(closes)))
        for lvl_name, lvl_price in fibs.items():
            ax.axhline(y=lvl_price, color="#888888", linestyle=":", linewidth=0.7, alpha=0.4)
    except Exception:
        pass

    window = closes[-20:]
    ax.add_patch(
        Rectangle(
            (0, min(window)),
            CHART_CANDLES,
            max(window) - min(window),
            alpha=0.1,
            color="blue",
        )
    )

    ax.set_title(f"XAUUSD: ${price:.2f} | Signal: {signal}", color="white", fontsize=12)
    ax.set_ylabel("Price USD", color="white")
    ax.legend(loc="upper left", fontsize=7)
    ax.grid(True, alpha=0.2)

    rsi_vals = rsi_series(closes)[-CHART_CANDLES:]
    ax_rsi.plot(rsi_vals, color="#00BFFF", linewidth=1.2)
    ax_rsi.axhline(y=70, color="red", linestyle="--", linewidth=0.8, alpha=0.6)
    ax_rsi.axhline(y=30, color="lime", linestyle="--", linewidth=0.8, alpha=0.6)
    ax_rsi.set_ylim(0, 100)
    ax_rsi.set_ylabel("RSI", color="white")
    ax_rsi.grid(True, alpha=0.2)

    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    plt.close(fig)
    return buf


# ── MARKET ANALYSIS (Gemini) ──
def market_analysis(image_buf, price, rsi_val, macd_val):
    if not _gemini_model:
        return "Analysis unavailable (no Gemini key configured)."
    try:
        img_bytes = image_buf.getvalue()
        prompt = f"""
        You are a senior XAUUSD gold analyst. Look at this chart.
        Current price: ${price:.2f}, RSI: {rsi_val:.1f}, MACD: {macd_val:.2f}
        Give a one-sentence read on the technical evidence supporting the
        current direction. Be concrete (mention the level, indicator, or
        pattern you're reacting to). Do not restate the raw numbers back
        verbatim, interpret them.
        """
        response = _gemini_model.generate_content(
            [prompt, {"mime_type": "image/png", "data": img_bytes}],
            request_options={"timeout": 30},
        )
        # Escape so any stray "<", ">" or "&" in the LLM's free-form text
        # can't be mistaken for HTML tags/entities by Telegram's parser
        # (which previously caused "can't parse entities" send failures).
        return html.escape(response.text.strip())
    except Exception as e:
        print(f"[ANALYSIS ERROR] {e}")
        return "Analysis unavailable."


def answer_user_question(user_text):
    """Free-form conversational fallback for anything sent that isn't a
    recognized command — grounded with the latest computed signal/price so
    answers stay relevant to what's actually happening right now."""
    if not _gemini_model:
        return "I can only run commands right now (no AI key configured) — send /help to see them."
    try:
        context = "No signal computed yet."
        if last_full_state:
            s = last_full_state
            context = (
                f"Current XAUUSD signal: {s['signal']} at ${s['price']:.2f}, "
                f"stop-loss ${s['sl']:.2f}, first take-profit ${s['tps'][0]:.2f}."
            )
        prompt = (
            "You are GoldBot, a friendly XAUUSD gold-trading Telegram bot. Reply to the "
            "user's message in 2-4 short sentences, plain text, no markdown. If they ask "
            "about the market, use the context below; otherwise just answer naturally. "
            "You are not a licensed financial advisor — for real trade advice remind them "
            "briefly to manage their own risk.\n\n"
            f"Context: {context}\n\nUser message: {user_text}"
        )
        response = _gemini_model.generate_content(prompt, request_options={"timeout": 20})
        return html.escape(response.text.strip())
    except Exception as e:
        print(f"[CHAT ERROR] {e}")
        return "I couldn't process that right now (AI quota may be exhausted). Send /help for commands."


# ── TELEGRAM ──
def send_telegram_text(msg):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("[TG] Missing TELEGRAM_TOKEN / TELEGRAM_CHAT_ID, skipping send")
        return
    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            json={
                "chat_id": TELEGRAM_CHAT_ID,
                "text": msg,
                "parse_mode": "HTML",
            },
            timeout=10,
        )
        if resp.status_code != 200:
            print(f"[TG ERROR] sendMessage {resp.status_code}: {resp.text}")
    except Exception as e:
        print(f"[TG ERROR] {e}")


def send_telegram_photo(photo_buf, caption):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return
    try:
        files = {"photo": ("chart.png", photo_buf)}
        data = {
            "chat_id": TELEGRAM_CHAT_ID,
            "caption": caption[:1024],
            "parse_mode": "HTML",
        }
        resp = requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto",
            files=files,
            data=data,
            timeout=15,
        )
        if resp.status_code != 200:
            print(f"[TG ERROR] sendPhoto {resp.status_code}: {resp.text}")
    except Exception as e:
        print(f"[TG PHOTO ERROR] {e}")


def send_telegram_document(file_bytes, filename, caption=""):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return
    try:
        files = {"document": (filename, file_bytes)}
        data = {"chat_id": TELEGRAM_CHAT_ID, "caption": caption[:1024], "parse_mode": "HTML"}
        resp = requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendDocument",
            files=files,
            data=data,
            timeout=20,
        )
        if resp.status_code != 200:
            print(f"[TG ERROR] sendDocument {resp.status_code}: {resp.text}")
    except Exception as e:
        print(f"[TG DOC ERROR] {e}")


# ── PERSISTENCE ──
def save_signal(signal, entry, sl, tps, reason, size_oz=None):
    """tps is a list of 6 take-profit levels (TP1..TP6). The final level
    (TP6) is stored as `tp` and is what fully closes the trade — earlier
    levels only trigger one-time progress alerts (see check_tp_progress).
    size_oz (if /risk was configured) lets open-position views show an
    estimated $ P&L alongside the raw price move."""
    c.execute(
        "INSERT INTO signals (time, signal, entry, sl, tp, tp1, tp2, tp3, tp4, tp5, tp6, "
        "result, pnl, reason, size_oz) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            datetime.now().strftime("%Y-%m-%d %H:%M"),
            signal,
            entry,
            sl,
            tps[-1],
            tps[0], tps[1], tps[2], tps[3], tps[4], tps[5],
            "OPEN",
            0,
            reason[:200],
            size_oz,
        ),
    )
    conn.commit()


def check_open_trades(current_price):
    """Look at OPEN trades and close any that have hit the final TP (TP6)
    or SL. Returns a list of close-event dicts for any trades that just
    closed."""
    c.execute(
        "SELECT id, signal, entry, sl, tp, time FROM signals WHERE result='OPEN'"
    )
    open_trades = c.fetchall()
    closed = []
    for trade_id, sig, entry, sl, tp, opened_at in open_trades:
        result, exit_price = None, None
        if sig == "BUY":
            if current_price >= tp:
                result, exit_price = "WIN", tp
            elif current_price <= sl:
                result, exit_price = "LOSS", sl
        elif sig == "SELL":
            if current_price <= tp:
                result, exit_price = "WIN", tp
            elif current_price >= sl:
                result, exit_price = "LOSS", sl

        if result:
            pnl = (exit_price - entry) if sig == "BUY" else (entry - exit_price)
            c.execute(
                "UPDATE signals SET result=?, pnl=? WHERE id=?",
                (result, pnl, trade_id),
            )
            conn.commit()
            for suffix in ("sl", "tp1", "tp2", "tp3", "tp4", "tp5", "tp6"):
                warned_trades.discard(f"{trade_id}_{suffix}")
            duration = ""
            try:
                opened_dt = datetime.strptime(opened_at, "%Y-%m-%d %H:%M")
                delta = datetime.now() - opened_dt
                hours, rem = divmod(int(delta.total_seconds()), 3600)
                minutes = rem // 60
                duration = f"{hours}h {minutes}m" if hours else f"{minutes}m"
            except Exception:
                duration = ""
            closed.append(
                {
                    "signal": sig,
                    "entry": entry,
                    "sl": sl,
                    "tp": tp,
                    "exit": exit_price,
                    "result": result,
                    "pnl": pnl,
                    "duration": duration,
                }
            )
    return closed


def check_near_misses(current_price):
    """Send a one-time heads-up when price is close to hitting SL, so the
    user isn't blindsided between 5-min updates."""
    alerts = []
    for t in get_open_trades():
        entry, sl = t["entry"], t["sl"]
        sl_dist_total = abs(entry - sl) or 0.01
        dist_to_sl = abs(current_price - sl)
        if dist_to_sl / sl_dist_total < NEAR_MISS_THRESHOLD:
            key = f"{t['id']}_sl"
            if key not in warned_trades:
                warned_trades.add(key)
                alerts.append(
                    f"⚠️ <b>{t['signal']} trade nearing Stop Loss</b>\n"
                    f"Entry <code>${entry:.2f}</code> → now <code>${current_price:.2f}</code> "
                    f"(SL <code>${sl:.2f}</code>)"
                )
    return alerts


def check_tp_progress(current_price):
    """One-time alert whenever price reaches a new TP rung (TP1..TP5) on an
    open trade without closing it — TP6 hitting is a full close, handled in
    check_open_trades. After TP1 hits, suggests moving SL to breakeven."""
    alerts = []
    for t in get_open_trades():
        sig = t["signal"]
        for i in range(1, 6):  # TP1..TP5 (TP6 is the full close level)
            level = t.get(f"tp{i}")
            if level is None:
                continue
            reached = (sig == "BUY" and current_price >= level) or (
                sig == "SELL" and current_price <= level
            )
            if not reached:
                continue
            key = f"{t['id']}_tp{i}"
            if key in warned_trades:
                continue
            warned_trades.add(key)
            breakeven_note = (
                f"\n💡 Consider moving Stop Loss to breakeven (<code>${t['entry']:.2f}</code>)."
                if i == 1
                else ""
            )
            alerts.append(
                f"🎯 <b>{sig} trade hit TP{i}</b> (<code>${level:.2f}</code>) — running to TP6."
                f"{breakeven_note}"
            )
    return alerts


def get_open_trades():
    c.execute(
        "SELECT id, signal, entry, sl, tp, tp1, tp2, tp3, tp4, tp5, tp6, size_oz "
        "FROM signals WHERE result='OPEN'"
    )
    rows = c.fetchall()
    return [
        {
            "id": r[0],
            "signal": r[1],
            "entry": r[2],
            "sl": r[3],
            "tp": r[4],
            "tp1": r[5],
            "tp2": r[6],
            "tp3": r[7],
            "tp4": r[8],
            "tp5": r[9],
            "tp6": r[10],
            "size_oz": r[11],
        }
        for r in rows
    ]


def build_open_positions_block(open_trades, price):
    if not open_trades:
        return "📌 No open positions right now."
    lines = ["📌 <b>Open Position(s)</b>"]
    for t in open_trades:
        pnl = (price - t["entry"]) if t["signal"] == "BUY" else (t["entry"] - price)
        total_dist = abs(t["tp"] - t["entry"]) or 0.01
        progress_pct = max(min((pnl / total_dist) * 100, 999), -999)
        arrow = "🟢" if pnl >= 0 else "🔴"
        dollar_note = f", ${pnl * t['size_oz']:+.2f}" if t.get("size_oz") else ""
        lines.append(
            f"{arrow} {t['signal']} @ <code>${t['entry']:.2f}</code> → now "
            f"<code>${price:.2f}</code> ({pnl:+.2f}{dollar_note}, {progress_pct:.0f}% to TP6)"
        )
    return "\n".join(lines)


def build_tp_ladder_text(t, price):
    """Full TP1..TP6 ladder with hit/pending status, for the /tp command."""
    lines = [f"🎯 <b>{t['signal']} TP ladder</b> (entry <code>${t['entry']:.2f}</code>)"]
    for i in range(1, 7):
        level = t.get(f"tp{i}")
        if level is None:
            continue
        hit = (t["signal"] == "BUY" and price >= level) or (
            t["signal"] == "SELL" and price <= level
        )
        mark = "✅" if hit else "⏳"
        lines.append(f"{mark} TP{i}: <code>${level:.2f}</code>")
    lines.append(f"🛑 SL: <code>${t['sl']:.2f}</code>")
    return "\n".join(lines)


def get_stats(since=None):
    if since:
        c.execute(
            "SELECT COUNT(*), SUM(CASE WHEN result='WIN' THEN 1 ELSE 0 END), SUM(pnl) "
            "FROM signals WHERE time>=?",
            (since,),
        )
    else:
        c.execute(
            "SELECT COUNT(*), SUM(CASE WHEN result='WIN' THEN 1 ELSE 0 END), SUM(pnl) FROM signals"
        )
    total, wins, pnl = c.fetchone()
    winrate = (wins / total * 100) if total and total > 0 else 0
    streak_count, streak_type = get_streak()
    streak_txt = f"{streak_count} {streak_type}" if streak_type else "—"
    label = "Weekly" if since else "All-time"

    # Extra performance metrics: profit factor, avg win/loss, max drawdown.
    if since:
        c.execute(
            "SELECT pnl FROM signals WHERE result IN ('WIN','LOSS') AND time>=? ORDER BY id",
            (since,),
        )
    else:
        c.execute("SELECT pnl FROM signals WHERE result IN ('WIN','LOSS') ORDER BY id")
    pnls = [row[0] for row in c.fetchall()]
    wins_list = [p for p in pnls if p > 0]
    losses_list = [p for p in pnls if p <= 0]
    avg_win = sum(wins_list) / len(wins_list) if wins_list else 0
    avg_loss = sum(losses_list) / len(losses_list) if losses_list else 0
    gross_win = sum(wins_list)
    gross_loss = abs(sum(losses_list))
    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else (float("inf") if gross_win > 0 else 0)
    pf_txt = f"{profit_factor:.2f}" if profit_factor != float("inf") else "∞"

    max_drawdown, peak, cum = 0.0, 0.0, 0.0
    for p in pnls:
        cum += p
        peak = max(peak, cum)
        max_drawdown = min(max_drawdown, cum - peak)

    return f"""<b>{label} Performance Report</b>
------------------------------
Total signals: {total or 0}
Winrate: {winrate:.1f}%
Net P&amp;L: ${pnl or 0:.2f}
Avg win: ${avg_win:+.2f}  |  Avg loss: ${avg_loss:+.2f}
Profit factor: {pf_txt}
Max drawdown: ${max_drawdown:.2f}
Current streak: {streak_txt}
------------------------------
Updated: {datetime.now().strftime('%d/%m %H:%M')}"""


def get_history_text(limit=5):
    c.execute(
        "SELECT time, signal, entry, sl, tp, result, pnl FROM signals "
        "WHERE result != 'OPEN' ORDER BY id DESC LIMIT ?",
        (limit,),
    )
    rows = c.fetchall()
    if not rows:
        return "No closed trades yet."
    lines = ["<b>Last closed trades</b>", "------------------------------"]
    for t, sig, entry, sl, tp, result, pnl in rows:
        mark = "✅" if result == "WIN" else "❌"
        lines.append(f"{mark} {t} {sig} @ ${entry:.2f} → {result} ({pnl:+.2f})")
    return "\n".join(lines)


def export_csv_bytes():
    c.execute("SELECT time, signal, entry, sl, tp, result, pnl, reason FROM signals ORDER BY id")
    rows = c.fetchall()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["time", "signal", "entry", "sl", "tp", "result", "pnl", "reason"])
    writer.writerows(rows)
    return io.BytesIO(buf.getvalue().encode("utf-8"))


# ── MESSAGE BUILDERS ──
def _tp_ladder_lines(tps, rr_dist_sl):
    """Render TP1..TP6 lines with their R-multiple, e.g. 'TP4 $4090.00 (1:2.5)'."""
    lines = []
    for i, tp_val in enumerate(tps):
        star = " ⭐" if i == 1 else ""  # TP2 remains the headline target
        lines.append(f"   • TP{i + 1} <code>${tp_val:.2f}</code>  (1:{TP_RR_LEVELS[i]:.1f}){star}")
    return "\n".join(lines)


def _mtf_line(htf_aligned, daily_trend, signal):
    htf_note = (
        "✅ 1H agrees" if htf_aligned is True
        else "⚠️ 1H conflicts" if htf_aligned is False
        else ""
    )
    daily_note = ""
    if daily_trend:
        daily_note = "✅ 1D agrees" if daily_trend == signal else "⚠️ 1D conflicts"
    parts = [p for p in (htf_note, daily_note) if p]
    return " · ".join(parts)


def _sr_line(sr):
    if not sr:
        return ""
    res, sup = sr
    return f"📐 Nearby S/R: R <code>${res:.2f}</code> · S <code>${sup:.2f}</code>\n"


def build_update_msg(
    price, rsi_val, macd_val, signal, entry, sl, tps, score, max_score,
    analysis, conf_label, htf_aligned, open_trades, session_tag, vol_label, pivots,
    dxy_trend, day_range, daily_trend, breakdown, sr,
):
    dot = "🟢" if signal == "BUY" else "🔴"
    mtf_note = _mtf_line(htf_aligned, daily_trend, signal)
    header = f"📊 <b>XAUUSD MARKET UPDATE</b>  {dot} {signal} · {conf_label}"
    positions_block = build_open_positions_block(open_trades, price)
    pivot_line = ""
    if pivots:
        pivot_line = f"P {pivots['pivot']:.2f} · R1 {pivots['r1']:.2f} · S1 {pivots['s1']:.2f}\n"
    range_line = ""
    if day_range:
        range_line = f"📏 Day range: <code>${day_range[1]:.2f} – ${day_range[0]:.2f}</code>\n"
    dxy_line = ""
    if dxy_trend:
        dxy_note = "bearish for gold" if dxy_trend == "UP" else "bullish for gold"
        dxy_line = f"💵 DXY: {dxy_trend} ({dxy_note})\n"
    breakdown_line = f"🔍 Confirmed by: {', '.join(breakdown)}\n" if breakdown else ""
    return f"""{header}
🕒 {datetime.now().strftime('%H:%M')}  |  💰 <code>${price:.2f}</code>  |  {session_tag}
RSI {rsi_val:.1f} · MACD {macd_val:+.2f} · Vol: {vol_label} {('· ' + mtf_note) if mtf_note else ''}
Confluence: {score_bar(score, max_score)}
{breakdown_line}{pivot_line}{_sr_line(sr)}{range_line}{dxy_line}━━━━━━━━━━━━━━━
🎯 Entry: <code>${entry:.2f}</code>
🛑 Stop Loss: <code>${sl:.2f}</code>
🎯 Take Profit:
{_tp_ladder_lines(tps, sl)}
━━━━━━━━━━━━━━━
{positions_block}
━━━━━━━━━━━━━━━
🧠 {analysis[:180]}

<i>GoldBot</i>"""


def build_signal_msg(
    signal, price, entry, sl, tps, score, max_score, reason, conf_label, htf_aligned,
    session_tag, vol_label, size_line, dxy_trend, daily_trend, breakdown, sr,
):
    dot = "🟢" if signal == "BUY" else "🔴"
    verb = "BUY NOW" if signal == "BUY" else "SELL NOW"
    mtf_note = _mtf_line(htf_aligned, daily_trend, signal)
    size_block = f"\n{size_line}" if size_line else ""
    dxy_block = ""
    if dxy_trend:
        dxy_note = "bearish for gold" if dxy_trend == "UP" else "bullish for gold"
        dxy_block = f"\n💵 DXY: {dxy_trend} ({dxy_note})"
    breakdown_block = f"\n🔍 Confirmed by: {', '.join(breakdown)}" if breakdown else ""
    return f"""{dot} <b>XAUUSD {verb}</b> {dot}  {conf_label}
{session_tag} · Vol: {vol_label}
Confluence: {score_bar(score, max_score)}
{_sr_line(sr)}━━━━━━━━━━━━━━━
🎯 Entry: <code>${entry:.2f}</code>
🛑 Stop Loss: <code>${sl:.2f}</code>
🎯 Take Profit:
{_tp_ladder_lines(tps, sl)}
{mtf_note}{breakdown_block}{size_block}{dxy_block}
━━━━━━━━━━━━━━━
🧠 {reason[:150]}

⚠️ <i>Risk 1-2% per trade. Not financial advice.</i>"""


def build_close_msg(event):
    if event["result"] == "WIN":
        header = "✅ <b>XAUUSD TRADE CLOSED — WIN</b> ✅"
    else:
        header = "❌ <b>XAUUSD TRADE CLOSED — LOSS</b> ❌"
    streak_count, streak_type = get_streak()
    streak_txt = f"\n🔥 Streak: {streak_count} {streak_type} in a row" if streak_type else ""
    duration_txt = f"\n⏱ Duration: {event['duration']}" if event.get("duration") else ""
    return f"""{header}
━━━━━━━━━━━━━━━
Direction: {event['signal']}
🎯 Entry: <code>${event['entry']:.2f}</code>
🏁 Exit: <code>${event['exit']:.2f}</code> ({'TP6 hit' if event['result'] == 'WIN' else 'SL hit'})
💵 P&amp;L: <code>${event['pnl']:+.2f}</code>{streak_txt}{duration_txt}
━━━━━━━━━━━━━━━
<i>GoldBot</i>"""


# ── TELEGRAM COMMANDS (on-demand) ──
def handle_commands():
    """Long-polls Telegram getUpdates in the background so commands answer
    immediately, independent of the 5-minute loop."""
    global _update_offset, muted, risk_balance, risk_percent
    if not TELEGRAM_TOKEN:
        return
    while True:
        try:
            params = {"timeout": 25}
            if _update_offset is not None:
                params["offset"] = _update_offset
            resp = requests.get(
                f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/getUpdates",
                params=params,
                timeout=30,
            )
            for upd in resp.json().get("result", []):
                _update_offset = upd["update_id"] + 1
                msg = upd.get("message") or {}
                chat_id = str(msg.get("chat", {}).get("id", ""))
                text = (msg.get("text") or "").strip()
                low = text.lower()
                if TELEGRAM_CHAT_ID and chat_id != str(TELEGRAM_CHAT_ID):
                    continue  # ignore anyone but the configured chat

                if low in ("/stats", "/report"):
                    send_telegram_text(get_stats())
                elif low in ("/weekly",):
                    week_ago = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d %H:%M")
                    send_telegram_text(get_stats(since=week_ago))
                elif low in ("/positions", "/open"):
                    closes, _, _ = get_gold_data(quiet=True)
                    open_trades = get_open_trades()
                    live_price = get_goldapi_price()
                    if live_price is None and closes:
                        live_price = closes[-1]
                    if live_price is not None:
                        send_telegram_text(build_open_positions_block(open_trades, live_price))
                    else:
                        send_telegram_text("Price feed unavailable right now, try again shortly.")
                elif low in ("/history",):
                    send_telegram_text(get_history_text())
                elif low in ("/streak",):
                    count, kind = get_streak()
                    send_telegram_text(
                        f"🔥 Current streak: {count} {kind} in a row" if kind else "No closed trades yet."
                    )
                elif low in ("/chart",):
                    if not last_full_state:
                        send_telegram_text("Chart not ready yet — the first loop iteration hasn't finished.")
                    else:
                        s = last_full_state
                        fresh_buf = create_chart(s["price"], s["closes"], s["tps"], s["sl"], s["signal"])
                        caption = (
                            f"📈 <b>XAUUSD on-demand chart</b>  {s['signal']}\n"
                            f"🕒 {datetime.now().strftime('%H:%M')}  |  💰 <code>${s['price']:.2f}</code>\n"
                            f"🛑 SL <code>${s['sl']:.2f}</code>\n"
                            f"{_tp_ladder_lines(s['tps'], s['sl'])}"
                        )
                        send_telegram_photo(fresh_buf, caption)
                elif low in ("/tp",):
                    closes, _, _ = get_gold_data(quiet=True)
                    open_trades = get_open_trades()
                    live_price = get_goldapi_price()
                    if live_price is None and closes:
                        live_price = closes[-1]
                    if not open_trades:
                        send_telegram_text("📌 No open positions right now.")
                    elif live_price is not None:
                        send_telegram_text(
                            "\n\n".join(build_tp_ladder_text(t, live_price) for t in open_trades)
                        )
                    else:
                        send_telegram_text("Price feed unavailable right now, try again shortly.")
                elif low in ("/price",):
                    live_price = get_goldapi_price()
                    source = "spot"
                    if live_price is None:
                        closes, _, _ = get_gold_data(quiet=True)
                        live_price = closes[-1] if closes else None
                        source = "COMEX GC=F"
                    if live_price is not None:
                        send_telegram_text(f"💰 XAUUSD ({source}): <code>${live_price:.2f}</code>")
                    else:
                        send_telegram_text("Price feed unavailable right now, try again shortly.")
                elif low in ("/session",):
                    send_telegram_text(f"🕒 Current session: {get_session()}")
                elif low in ("/mute",):
                    muted = True
                    send_telegram_text("🔇 Muted — periodic updates and new signals paused. Send /resume to continue.")
                elif low in ("/resume",):
                    muted = False
                    send_telegram_text("🔔 Resumed — sending updates and signals again.")
                elif low.startswith("/risk"):
                    parts = text.split()
                    if len(parts) == 3:
                        try:
                            risk_balance = float(parts[1])
                            risk_percent = float(parts[2])
                            send_telegram_text(
                                f"💼 Position sizing set: ${risk_balance:.0f} balance, "
                                f"{risk_percent:.1f}% risk per trade. Signals will now include a suggested size."
                            )
                        except ValueError:
                            send_telegram_text("Usage: /risk &lt;balance&gt; &lt;percent&gt; e.g. /risk 1000 1")
                    else:
                        send_telegram_text("Usage: /risk &lt;balance&gt; &lt;percent&gt; e.g. /risk 1000 1")
                elif low in ("/export",):
                    send_telegram_document(export_csv_bytes(), "goldbot_history.csv", "📄 Full trade history")
                elif low in ("/start", "/help"):
                    send_telegram_text(
                        "🤖 <b>GoldBot commands</b>\n"
                        "/stats — all-time win rate, P&amp;L, profit factor, drawdown\n"
                        "/weekly — last 7 days report\n"
                        "/positions — live status of open trade(s)\n"
                        "/tp — full TP1-TP6 ladder for open trade(s)\n"
                        "/chart — fresh chart snapshot on demand\n"
                        "/history — last 5 closed trades\n"
                        "/streak — current win/loss streak\n"
                        "/price — current XAUUSD price\n"
                        "/session — current trading session\n"
                        "/risk &lt;balance&gt; &lt;percent&gt; — position size suggestions\n"
                        "/mute /resume — pause or resume alerts\n"
                        "/export — download full trade history as CSV"
                    )
        except Exception as e:
            print(f"[CMD POLL ERROR] {e}")
            time.sleep(5)


# ── MAIN LOOP ──
def main():
    global last_signal, last_alert_time, last_stats_date, last_weekly_date, last_full_state

    print("=" * 60)
    print(" GoldBot | XAUUSD signals -> Telegram every 5 minutes")
    print("=" * 60)
    threading.Thread(target=handle_commands, daemon=True).start()
    send_telegram_text(
        "🤖 <b>GoldBot is online.</b>\n"
        "Every 5 min you'll get one clean message: direction (always BUY or SELL), "
        "confidence, a confluence score bar, session/volatility/DXY tags, entry, one "
        "stop-loss, and a 6-level take-profit ladder (TP1-TP6) with the chart attached. "
        "Plus TP-rung progress alerts, trade-closed alerts, near-miss warnings, daily "
        "&amp; weekly reports, and commands like /stats, /positions, /tp, /history, "
        "/streak, /price, /session, /risk, /mute, /resume, /export — send /help anytime."
    )

    while True:
        try:
            closes, highs, lows = get_gold_data()
            if not closes:
                time.sleep(60)
                continue

            # Yahoo's GC=F is a futures price and can drift a few dollars from
            # real XAUUSD spot. If goldapi.io is configured, use its live spot
            # price as the reference price shown/traded on; indicators still
            # run off the Yahoo candle history since goldapi.io doesn't offer
            # free OHLC history.
            goldapi_price = get_goldapi_price()
            price = goldapi_price if goldapi_price is not None else closes[-1]
            price_history.append(price)
            if len(price_history) > 300:
                price_history.pop(0)

            rsi_val = rsi(closes)
            stochrsi_val = stoch_rsi(closes)
            macd_val, macd_signal = macd(closes)
            ema20 = ema(closes, 20)
            ema50 = ema(closes, 50)
            bb_mid, bb_up, bb_low = bollinger(closes)
            atr_val = atr(highs, lows, closes)
            williams_val = williams_r(highs, lows, closes)
            cci_val = cci(highs, lows, closes)
            adx_val = adx(highs, lows, closes)
            supertrend = supertrend_signal(highs, lows, closes)

            # Shared checklist: one row per indicator, (label, buy_condition,
            # sell_condition). Both the score and the human-readable "why"
            # breakdown are derived from this single list so they can never
            # drift out of sync with each other.
            checks = [
                ("RSI extreme", rsi_val < 40, rsi_val > 60),
                ("MACD cross", macd_val > macd_signal, macd_val < macd_signal),
                ("EMA stack", price > ema20 > ema50, price < ema20 < ema50),
                ("Bollinger band", price < bb_low, price > bb_up),
                ("Momentum", closes[-1] > closes[-2], closes[-1] < closes[-2]),
                ("StochRSI", stochrsi_val < 20, stochrsi_val > 80),
                ("Williams %R", williams_val < -80, williams_val > -20),
                ("CCI", cci_val < -100, cci_val > 100),
                ("ADX+EMA", adx_val > 20 and price > ema20, adx_val > 20 and price < ema20),
                ("Supertrend", supertrend == "BUY", supertrend == "SELL"),
            ]
            buy_score = sum(1 for _, b, _s in checks if b)
            sell_score = sum(1 for _, _b, s in checks if s)

            # Always resolve to a direction — no NEUTRAL fence-sitting. Ties
            # break on whether price sits above/below the 20-EMA.
            if buy_score > sell_score:
                signal = "BUY"
            elif sell_score > buy_score:
                signal = "SELL"
            else:
                signal = "BUY" if price >= ema20 else "SELL"
            raw_score = buy_score if signal == "BUY" else sell_score
            indicator_breakdown = build_indicator_breakdown(checks, signal)

            htf_trend = get_htf_trend()
            daily_trend = get_daily_trend()
            conf_label, htf_aligned = confidence_label(raw_score, signal, htf_trend)
            session_tag = get_session()
            vol_label, vol_mult = volatility_state(atr_val, highs, lows, closes)
            pivots = get_pivot_levels()
            dxy_trend = get_dollar_index_trend()
            day_range = get_day_range()

            entry = price
            sl_dist = atr_val * SL_ATR_MULTIPLIER * vol_mult
            direction = 1 if signal == "BUY" else -1
            sl = entry - direction * sl_dist
            tps = [entry + direction * sl_dist * mult for mult in TP_RR_LEVELS]  # TP1..TP6
            sr = recent_support_resistance(closes)

            last_full_state = {
                "price": price,
                "closes": closes,
                "tps": tps,
                "sl": sl,
                "signal": signal,
            }

            # Close out any open trades that have hit the final TP (TP6) or SL.
            for event in check_open_trades(price):
                send_telegram_text(build_close_msg(event))
                print(f"[TRADE CLOSED] {event['signal']} {event['result']} pnl={event['pnl']:+.2f}")

            if not muted:
                for alert in check_near_misses(price):
                    send_telegram_text(alert)
                for alert in check_tp_progress(price):
                    send_telegram_text(alert)

            chart_buf = create_chart(price, closes, tps, sl, signal)
            analysis_text = market_analysis(chart_buf, price, rsi_val, macd_val)
            chart_buf.seek(0)

            price_source = "goldapi.io spot" if goldapi_price is not None else "Yahoo GC=F"
            print(
                f"{datetime.now():%H:%M} | ${price:.2f} ({price_source}) | RSI:{rsi_val:.1f} | "
                f"Signal:{signal} ({conf_label}) | Score B:{buy_score}/S:{sell_score} | "
                f"HTF:{htf_trend} | Session:{session_tag} | Vol:{vol_label} | DXY:{dxy_trend}"
            )

            # One message per event: chart + full info live in a single caption,
            # nothing scattered across separate text/photo sends.
            if not muted and datetime.now() - last_alert_time > timedelta(minutes=COOLDOWN_MINUTES):
                caption = build_update_msg(
                    price, rsi_val, macd_val, signal, entry, sl, tps, raw_score, 10,
                    analysis_text, conf_label, htf_aligned, get_open_trades(),
                    session_tag, vol_label, pivots, dxy_trend, day_range,
                    daily_trend, indicator_breakdown, sr,
                )
                send_telegram_photo(chart_buf, caption)
                last_alert_time = datetime.now()

            if not muted and signal != last_signal:
                chart_buf.seek(0)
                size_line = suggest_position_size(sl_dist)
                size_oz = None
                if risk_balance and sl_dist > 0:
                    size_oz = (risk_balance * (risk_percent / 100.0)) / sl_dist
                caption = build_signal_msg(
                    signal, price, entry, sl, tps, raw_score, 10, analysis_text,
                    conf_label, htf_aligned, session_tag, vol_label, size_line, dxy_trend,
                    daily_trend, indicator_breakdown, sr,
                )
                send_telegram_photo(chart_buf, caption)
                save_signal(signal, entry, sl, tps, analysis_text, size_oz)
                last_signal = signal
                print("[TG] Signal sent & logged")
            elif signal != last_signal:
                # Still track direction changes and log them even while muted.
                save_signal(signal, entry, sl, tps, analysis_text)
                last_signal = signal

            if date.today() != last_stats_date:
                send_telegram_text(get_stats())
                last_stats_date = date.today()

            if date.today().weekday() == 0 and date.today() != last_weekly_date:
                week_ago = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d %H:%M")
                send_telegram_text(get_stats(since=week_ago))
                last_weekly_date = date.today()

            time.sleep(LOOP_SECONDS)

        except Exception as e:
            print(f"[LOOP ERROR] {e}")
            time.sleep(60)


if __name__ == "__main__":
    main()
