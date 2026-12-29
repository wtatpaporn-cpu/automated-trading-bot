from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import csv
import io
import os
import random
import sys
import time
from zoneinfo import ZoneInfo

from alpaca.data.enums import DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockLatestQuoteRequest, StockLatestTradeRequest
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import (
    OrderClass,
    OrderSide,
    OrderStatus,
    OrderType,
    QueryOrderStatus,
    TimeInForce,
)
from alpaca.trading.requests import (
    GetOrdersRequest,
    LimitOrderRequest,
    StopLossRequest,
    StopOrderRequest,
    TakeProfitRequest,
)
from google import genai
from google.genai import types
import pandas as pd
from pydantic import BaseModel, Field
import yfinance as yf

# ==========================================
# 1. CONFIGURATION & VALIDATION
# ==========================================
ALPACA_API_KEY = os.environ.get("ALPACA_API_KEY")
ALPACA_SECRET_KEY = os.environ.get("ALPACA_SECRET_KEY")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
ALPACA_PAPER = os.environ.get("ALPACA_PAPER", "true").strip().lower() != "false"
RUN_SCREEN_WHEN_CLOSED = os.environ.get("RUN_SCREEN_WHEN_CLOSED", "false").strip().lower() == "true"
ALPACA_DATA_FEED_NAME = os.environ.get("ALPACA_DATA_FEED", "iex").strip().lower()

missing_keys = [
    name
    for name, val in [
        ("ALPACA_API_KEY", ALPACA_API_KEY),
        ("ALPACA_SECRET_KEY", ALPACA_SECRET_KEY),
        ("GEMINI_API_KEY", GEMINI_API_KEY),
    ]
    if not val
]
if missing_keys:
    sys.exit(f"Missing required environment variables: {', '.join(missing_keys)}")

NY_TZ = ZoneInfo("America/New_York")

# Portfolio & Risk Controls
MAX_STOCKS_PER_INDUSTRY = 4
MAX_STOCKS_PER_SECTOR = 7         # Prevent Tech/sector clustering on NDX+OEX watchlist
TARGET_ALLOCATION = 1000.0
MAX_ALLOCATION_MULTIPLIER = 1.5   # Cap single-order cost at 1.5x target allocation ($1500.00)
MAX_POSITION_VALUE = 3250.0       # Max total market value per ticker across add-on tranches (~3x)
ADD_ON_COOLDOWN_DAYS = 7          # Minimum days between filled add-on buys on the same held ticker
TAKE_PROFIT_PCT = 0.25
STOP_LOSS_PCT = 0.15
ENTRY_LIMIT_SLIPPAGE_PCT = 0.005  # +0.5% marketable limit buffer to keep bracket legs aligned
MAX_QUOTE_SPREAD_PCT = 0.02       # Ignore wide/stale quotes with >2% bid-ask spread
MAX_LIVE_PRICE_DRIFT_PCT = 0.10   # Reject live quotes >10% away from reference price
MAX_QUOTE_AGE_SECONDS = 300       # Ignore stale quotes/trades older than 5 minutes
MIN_STOCK_PRICE = 5.0             # Avoid sub-$5 / sub-penny tick issues on bracket orders

# Conviction Upgrade Controls (when an industry is already at MAX_STOCKS_PER_INDUSTRY)
ENABLE_INDUSTRY_UPGRADES = True
UPGRADE_MIN_SCORE = 9
UPGRADE_RANK_MARGIN = 0.10        # Newcomer quant_rank must beat weakest incumbent by +0.10
UPGRADE_SLIPPAGE_HAIRCUT = 0.98   # 2% conservative haircut on incumbent market_value pre-swap

# Margin Guardrails (1.00 = cash-only; 1.25–1.50 = margin enabled)
MAX_LEVERAGE = 1.5
MIN_REGT_BP_PCT = 0.25            # Keep >= 25% of equity as unused Reg-T buying power
MIN_EQUITY_FOR_MARGIN = 2500.0    # Safety floor below which margin turns off

# Screening & AI Controls
HISTORY_PERIOD = "1y"             # 1 year provides 200+ trading days for 200-SMA checks
BUY_MAX_BELOW_SMA50_PCT = 0.10    # Allow up to 10% below 50-SMA if still above 200-SMA
BUY_MAX_FORWARD_PE = 60.0
BUY_MIN_ROE = 0.08
BUY_MIN_REV_GROWTH = 0.06         # 6% floor trims stagnant 4-5% legacy growers
BUY_MIN_EARNINGS_GROWTH = -0.20   # Filter >20% earnings drops unless Fwd P/E signals a sharp turnaround
CYCLICAL_MIN_FCF_MARGIN = 8.0     # Allows Energy/Materials with >=0% rev growth & >=8% FCF margin
COMPOUNDER_MIN_REV_GROWTH = 0.04  # Mega-cap compounder path: 4%+ rev if EPS/FCF/ROE are strong
COMPOUNDER_MIN_EARN_GROWTH = 0.12
COMPOUNDER_MIN_FCF_MARGIN = 15.0
COMPOUNDER_MIN_ROE = 0.15
BUY_MAX_DIST_HIGH = 0.50
SELL_MIN_REV_GROWTH = 0.02        # Exit held positions if growth stalls AND trend weakens
MAX_CANDIDATES_FOR_AI = 33        # Cap batch size so Gemini's holistic ranking stays sharp
MIN_CONVICTION_SCORE = 7          # 8–10 = direct buy; 7 = sent to focused second-look AI scrutiny
AI_REJECT_COOLDOWN_DAYS = 2       # 2d cooldown for <=6/10 rejects (prevents 160-stock pool starvation)
AI_REJECT_SEVEN_COOLDOWN_DAYS = 1 # 1d cooldown for 7/10 skips (skip rest of today, review tomorrow)
INFO_FETCH_WORKERS = 5

# Active free-tier models supporting 1M context, Thinking, and Structured Outputs
GEMINI_MODELS = [
    "gemini-helium",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
]

ai_client = genai.Client(api_key=GEMINI_API_KEY)
alpaca_client = TradingClient(ALPACA_API_KEY, ALPACA_SECRET_KEY, paper=ALPACA_PAPER)
data_client = StockHistoricalDataClient(ALPACA_API_KEY, ALPACA_SECRET_KEY)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SCREEN_LOG_FILENAME = os.path.join(SCRIPT_DIR, "screen_log.csv")
TRADE_LOG_FILENAME = os.path.join(SCRIPT_DIR, "trade_log.csv")
WATCHLIST_FILE = os.path.join(SCRIPT_DIR, "watchlist.csv")
LOCK_FILENAME = os.path.join(SCRIPT_DIR, ".bot.lock")

# Drop secondary share classes to avoid double-allocating to the same company
DUAL_CLASS_DROP = {"GOOG", "FOX", "NWSA", "UA", "BRK.A"}


# ==========================================
# 2. SCHEMAS, HELPERS & LOGGING
# ==========================================
class CandidateEvaluation(BaseModel):
    symbol: str = Field(description="Exact ticker symbol from the candidate list")
    growth_and_business_score: int = Field(
        ge=1,
        le=3,
        description="1=slowing or weak positioning, 2=solid business & healthy growth, 3=standout growth runway and strong market position",
    )
    financial_health_score: int = Field(
        ge=0,
        le=3,
        description="Look at profit margins, ROE, operating/free cash flow, and debt together: 0=fragile/bloated debt or losing money, 1=mixed or noticeably flawed, 2=solid overall, 3=very profitable and financially clean",
    )
    valuation_and_upside_score: int = Field(
        ge=0,
        le=2,
        description="0=overpriced for its growth, 1=fair price, 2=attractively priced with clear room to run",
    )
    setup_and_news_score: int = Field(
        ge=0,
        le=2,
        description="0=overextended (RSI > 75), earnings within ~7 days, or bad news; 1=steady chart & routine news; 2=good entry timing with a real positive driver (strong earnings/guidance, buybacks, or large insider buying)",
    )
    pass_stock: bool = Field(
        description="True if total rubric score >= 7 and there are no major unresolved red flags"
    )
    news_impact: str = Field(
        description="1 plain-English sentence on what recent news or upcoming earnings actually mean"
    )
    bull_case: str = Field(
        description="1 plain-English sentence on why this stock can grow capital"
    )
    bear_case: str = Field(
        description="1 plain-English sentence on the biggest real blemish or risk (no filler)"
    )


class PortfolioJudgment(BaseModel):
    portfolio_summary: str = Field(
        description="2 plain-English sentences summarizing the candidates and which ones stand out"
    )
    evaluations: list[CandidateEvaluation] = Field(
        description="Evaluation for every candidate provided in the prompt"
    )


class SevenScrutinyDecision(BaseModel):
    symbol: str = Field(description="Exact ticker symbol from the 7/10 list")
    approve_buy: bool = Field(
        description="True if the upside and timing outweigh the catch at today's price; False if the catch is likely to cap near-term returns"
    )
    scrutiny_reason: str = Field(
        description="1 plain-English sentence explaining why this 7/10 is worth buying now or why waiting makes more sense"
    )


class SevenScrutinyJudgment(BaseModel):
    evaluations: list[SevenScrutinyDecision] = Field(
        description="Final scrutiny decision for every 7/10 candidate provided"
    )


def acquire_script_lock(lock_path: str):
    """Prevent overlapping cron/scheduler runs from placing duplicate orders."""
    fh = open(lock_path, "w", encoding="utf-8")
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fh.write(str(os.getpid()))
        fh.flush()
        return fh
    except OSError:
        fh.close()
        return None


def release_script_lock(fh, lock_path: str) -> None:
    if fh is None:
        return
    try:
        if os.name == "nt":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass
    finally:
        fh.close()
        try:
            os.remove(lock_path)
        except OSError:
            pass


def safe_float(data: dict, key: str, default: float | None = None) -> float | None:
    val = data.get(key)
    if isinstance(val, (int, float)) and pd.notna(val):
        return float(val)
    return default


def fmt_metric(val: float | None, suffix: str = "", decimals: int = 1) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"{val:.{decimals}f}{suffix}"


def fmt_signed_pct(val: float | None, decimals: int = 1) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"{val:+.{decimals}f}%"


def fmt_market_cap(val: float | None) -> str:
    if val is None or pd.isna(val) or val <= 0:
        return "N/A"
    if val >= 1e12:
        return f"${val / 1e12:.2f}T"
    if val >= 1e9:
        return f"${val / 1e9:.1f}B"
    if val >= 1e6:
        return f"${val / 1e6:.0f}M"
    return f"${val:,.0f}"


def to_yf_symbol(symbol: str) -> str:
    return symbol.strip().upper().replace(".", "-")


def to_alpaca_symbol(symbol: str) -> str:
    return symbol.strip().upper().replace("-", ".")


def passes_entry_trend(df_h: pd.DataFrame) -> bool:
    """True if above 50-SMA, or above 200-SMA and within BUY_MAX_BELOW_SMA50_PCT of 50-SMA."""
    if df_h.empty or len(df_h) < 50:
        return False
    px = float(df_h["Close"].iloc[-1])
    if px <= 0:
        return False
    sma50 = float(df_h["Close"].rolling(50).mean().iloc[-1])
    if px > sma50:
        return True
    if len(df_h) >= 200:
        sma200 = float(df_h["Close"].rolling(200).mean().iloc[-1])
        dist_below_sma50 = (sma50 - px) / sma50
        return px > sma200 and dist_below_sma50 <= BUY_MAX_BELOW_SMA50_PCT
    return False


def compute_quant_rank(
    rev: float,
    roe: float,
    fcf_margin: float | None,
    debt_to_equity: float | None,
    pe: float,
) -> float:
    growth_pct = max(rev * 100.0, 2.0)
    peg = pe / growth_pct
    peg_penalty = min(max(peg - 1.5, 0.0) * 0.05, 0.15)
    # Neutral 100% D/E baseline when missing so missing-data stocks don't get a "zero-debt" boost
    effective_dte = 100.0 if debt_to_equity is None else debt_to_equity
    return (
        rev
        + min(roe, 0.35)
        + (max(min(fcf_margin, 40.0), -20.0) / 100.0 if fcf_margin is not None else 0.0)
        - (min(max(effective_dte, 0.0), 300.0) / 1000.0)
        - peg_penalty
    )


def log_csv(filepath: str, headers: list[str], row: list) -> None:
    if os.path.isfile(filepath):
        try:
            with open(filepath, mode="r", newline="", encoding="utf-8") as f:
                existing_header = next(csv.reader(f), None)
            if existing_header is not None and len(existing_header) != len(headers):
                base, ext = os.path.splitext(filepath)
                backup_path = f"{base}.legacy_{datetime.now(NY_TZ).strftime('%Y%m%d_%H%M%S')}{ext}"
                os.replace(filepath, backup_path)
                print(
                    f"  [INFO] Archived mismatched CSV ({len(existing_header)} cols -> expected {len(headers)}) to {os.path.basename(backup_path)}"
                )
        except Exception as e:
            print(f"  [WARN] Could not verify CSV header for {filepath}: {e}")

    exists = os.path.isfile(filepath)
    clean_row = [str(val).replace("\r", " ").replace("\n", " ") for val in row]
    with open(filepath, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(headers)
        writer.writerow(clean_row)


def log_screen(
    timestamp: str,
    ticker: str,
    pe: str,
    roe: str,
    score: str,
    decision: str,
    notes: str = "",
) -> None:
    log_csv(
        SCREEN_LOG_FILENAME,
        ["Timestamp", "Ticker", "Forward P/E", "ROE (%)", "Score", "Decision", "Notes"],
        [timestamp, ticker, pe, roe, score, decision, notes],
    )


def log_trade(
    timestamp: str,
    ticker: str,
    action: str,
    qty: str,
    price: str,
    score: str,
    notes: str = "",
) -> None:
    log_csv(
        TRADE_LOG_FILENAME,
        ["Timestamp", "Ticker", "Action", "Qty", "Est. Price", "Score", "Notes"],
        [timestamp, ticker, action, qty, price, score, notes],
    )


def load_trade_state(today_str: str, add_on_cooldown_days: int = ADD_ON_COOLDOWN_DAYS) -> tuple[set[str], set[str], set[str]]:
    bought_today: set[str] = set()
    sold_today: set[str] = set()
    recent_buys: set[str] = set()
    csv_recent_buys: set[str] = set()
    today_date = datetime.strptime(today_str, "%Y-%m-%d").date()

    if os.path.isfile(TRADE_LOG_FILENAME):
        try:
            with open(TRADE_LOG_FILENAME, mode="r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    ts = str(row.get("Timestamp", ""))[:10]
                    if len(ts) != 10:
                        continue
                    try:
                        row_date = datetime.strptime(ts, "%Y-%m-%d").date()
                    except ValueError:
                        continue
                    sym = to_alpaca_symbol(row.get("Ticker", ""))
                    action = str(row.get("Action", "")).strip().upper()
                    if not sym or sym == "SYSTEM":
                        continue
                    age_days = (today_date - row_date).days
                    if action in ("BUY", "BUY_SUBMITTED"):
                        if age_days == 0:
                            bought_today.add(sym)
                        # Only legacy "BUY" rows act as fallback if Alpaca sync fails;
                        # "BUY_SUBMITTED" never blocks multi-day add-ons if a limit order never filled.
                        if action == "BUY" and 0 <= age_days < add_on_cooldown_days:
                            csv_recent_buys.add(sym)
                    elif action == "SELL" and age_days == 0:
                        sold_today.add(sym)
        except Exception as e:
            print(f"  [WARN] Could not read trade history: {e}")

    # Sync Alpaca closed FILLED orders so bracket exits & true filled add-ons drive cooldowns
    alpaca_synced = False
    try:
        lookback_days = max(1, add_on_cooldown_days)
        ny_start = (
            datetime.strptime(today_str, "%Y-%m-%d").replace(tzinfo=NY_TZ)
            - timedelta(days=lookback_days)
        )
        after_utc_naive = ny_start.astimezone(timezone.utc).replace(tzinfo=None)
        closed_orders = alpaca_client.get_orders(
            filter=GetOrdersRequest(
                status=QueryOrderStatus.CLOSED,
                after=after_utc_naive,
                limit=500,
                nested=False,
            )
        )
        for o in closed_orders:
            if o.status != OrderStatus.FILLED:
                continue
            sym = to_alpaca_symbol(o.symbol)
            ts_obj = getattr(o, "filled_at", None) or getattr(o, "submitted_at", None)
            if not isinstance(ts_obj, datetime):
                continue
            ord_et = ts_obj.astimezone(NY_TZ) if ts_obj.tzinfo else ts_obj.replace(tzinfo=timezone.utc).astimezone(NY_TZ)
            age_days = (today_date - ord_et.date()).days
            if o.side == OrderSide.BUY:
                if age_days == 0:
                    bought_today.add(sym)
                if 0 <= age_days < add_on_cooldown_days:
                    recent_buys.add(sym)
            elif o.side == OrderSide.SELL and age_days == 0:
                sold_today.add(sym)
        alpaca_synced = True
    except Exception as e:
        print(f"  [WARN] Could not sync closed Alpaca orders: {e}")

    if not alpaca_synced:
        recent_buys.update(csv_recent_buys)

    return bought_today, sold_today, recent_buys


def load_recent_ai_rejects(
    today_str: str,
    hard_cooldown_days: int = AI_REJECT_COOLDOWN_DAYS,
    seven_cooldown_days: int = AI_REJECT_SEVEN_COOLDOWN_DAYS,
) -> set[str]:
    cooldown_syms: set[str] = set()
    if (hard_cooldown_days <= 0 and seven_cooldown_days <= 0) or not os.path.isfile(SCREEN_LOG_FILENAME):
        return cooldown_syms
    try:
        today_date = datetime.strptime(today_str, "%Y-%m-%d").date()
        with open(SCREEN_LOG_FILENAME, mode="r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if str(row.get("Decision", "")).strip().upper() != "AI_REJECT":
                    continue
                ts = str(row.get("Timestamp", ""))[:10]
                if len(ts) != 10:
                    continue
                try:
                    row_date = datetime.strptime(ts, "%Y-%m-%d").date()
                except ValueError:
                    continue
                score_str = str(row.get("Score", "")).strip()
                row_cooldown = seven_cooldown_days if score_str.startswith("7/") else hard_cooldown_days
                if row_cooldown > 0 and 0 <= (today_date - row_date).days < row_cooldown:
                    sym = to_alpaca_symbol(row.get("Ticker", ""))
                    if sym and sym not in ("BATCH_AI", "SYSTEM"):
                        cooldown_syms.add(sym)
    except Exception as e:
        print(f"  [WARN] Could not read AI cooldown history: {e}")
    return cooldown_syms


_yf_info_cache: dict[str, tuple[yf.Ticker, dict]] = {}
_yf_hist_cache: dict[str, pd.DataFrame] = {}


def extract_ticker_history(batch_df: pd.DataFrame, yf_sym: str, multi: bool) -> pd.DataFrame:
    if batch_df is None or batch_df.empty:
        return pd.DataFrame()
    if isinstance(batch_df.columns, pd.MultiIndex):
        if yf_sym not in batch_df.columns.get_level_values(0):
            return pd.DataFrame()
        sub = batch_df[yf_sym].copy()
    elif not multi:
        sub = batch_df.copy()
    else:
        return pd.DataFrame()
    return sub.dropna(subset=["Close"]) if "Close" in sub.columns else pd.DataFrame()


def prefetch_history(alpaca_symbols: list[str], period: str = HISTORY_PERIOD) -> None:
    yf_syms = [to_yf_symbol(s) for s in alpaca_symbols if to_yf_symbol(s) not in _yf_hist_cache]
    if not yf_syms:
        return
    try:
        batch_df = yf.download(
            yf_syms,
            period=period,
            group_by="ticker",
            auto_adjust=True,
            progress=False,
            threads=True,
        )
        multi = len(yf_syms) > 1
        for alp_sym in alpaca_symbols:
            yf_sym = to_yf_symbol(alp_sym)
            if yf_sym not in _yf_hist_cache:
                extracted = extract_ticker_history(batch_df, yf_sym, multi)
                # Only cache non-empty results so failed batch items still get an individual retry
                if not extracted.empty:
                    _yf_hist_cache[yf_sym] = extracted
    except Exception as e:
        print(f"Batch history download warning ({e}); will fall back to per-ticker fetch.")


def _fetch_single_info(alpaca_symbol: str) -> tuple[str, yf.Ticker, dict]:
    yf_sym = to_yf_symbol(alpaca_symbol)
    ticker_obj = yf.Ticker(yf_sym)
    info: dict = {}
    for attempt in range(2):
        try:
            info = ticker_obj.info or {}
            if info:
                break
        except Exception:
            pass
        if attempt == 0:
            time.sleep(0.5 + random.uniform(0.0, 0.3))
    return yf_sym, ticker_obj, info


def prefetch_info(alpaca_symbols: list[str], max_workers: int = INFO_FETCH_WORKERS) -> None:
    pending = [s for s in alpaca_symbols if to_yf_symbol(s) not in _yf_info_cache]
    if not pending:
        return
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_fetch_single_info, sym): sym for sym in pending}
        for future in as_completed(futures):
            try:
                yf_sym, ticker_obj, info = future.result()
                if info:
                    _yf_info_cache[yf_sym] = (ticker_obj, info)
            except Exception as e:
                sym = futures[future]
                print(f"  [WARN] Info prefetch failed for {sym}: {e}")


def get_stock_info(alpaca_symbol: str) -> tuple[yf.Ticker, dict]:
    yf_sym = to_yf_symbol(alpaca_symbol)
    if yf_sym not in _yf_info_cache:
        _, ticker_obj, info = _fetch_single_info(alpaca_symbol)
        if info:
            _yf_info_cache[yf_sym] = (ticker_obj, info)
        else:
            return ticker_obj, {}
    return _yf_info_cache[yf_sym]


def get_stock_history(alpaca_symbol: str, period: str = HISTORY_PERIOD) -> pd.DataFrame:
    yf_sym = to_yf_symbol(alpaca_symbol)
    if yf_sym not in _yf_hist_cache:
        ticker_obj = _yf_info_cache[yf_sym][0] if yf_sym in _yf_info_cache else yf.Ticker(yf_sym)
        hist = ticker_obj.history(period=period, auto_adjust=True)
        _yf_hist_cache[yf_sym] = hist.dropna(subset=["Close"]) if not hist.empty else pd.DataFrame()
    return _yf_hist_cache[yf_sym]


def get_recent_headlines(stock: yf.Ticker, limit: int = 4) -> str:
    try:
        raw_news = stock.news or []
    except Exception:
        return "No recent news available."

    lines = []
    for item in raw_news[:limit]:
        content = item.get("content") if isinstance(item.get("content"), dict) else item
        title = content.get("title")
        if not title:
            continue

        pub_date = str(content.get("pubDate", ""))[:10]
        if not pub_date and isinstance(content.get("providerPublishTime"), (int, float)):
            pub_date = datetime.fromtimestamp(content["providerPublishTime"], tz=NY_TZ).strftime("%Y-%m-%d")

        summary = (content.get("summary") or "").strip()
        summary_snippet = f" — {summary[:140]}..." if summary else ""
        date_prefix = f"[{pub_date}] " if pub_date else ""
        lines.append(f"- {date_prefix}{title}{summary_snippet}")

    return "\n".join(lines) if lines else "No recent news available."


def _is_fresh_timestamp(ts_obj: object, max_age_sec: int = MAX_QUOTE_AGE_SECONDS) -> bool:
    """Fail closed if quote/trade timestamp is missing or unparseable."""
    if isinstance(ts_obj, str):
        try:
            ts_obj = datetime.fromisoformat(ts_obj.replace("Z", "+00:00"))
        except ValueError:
            return False
    if not isinstance(ts_obj, datetime):
        return False
    ts_utc = ts_obj if ts_obj.tzinfo else ts_obj.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - ts_utc).total_seconds() <= max_age_sec


def _preferred_feeds() -> tuple[DataFeed | None, ...]:
    if ALPACA_DATA_FEED_NAME == "sip":
        return (DataFeed.SIP, DataFeed.IEX)
    if ALPACA_DATA_FEED_NAME == "iex":
        return (DataFeed.IEX,)
    return (None, DataFeed.IEX)


def get_live_price(alpaca_symbol: str, ref_price: float | None = None) -> float | None:
    feeds = _preferred_feeds()

    # Prefer tight, fresh live ask quote; fall back to latest fresh trade
    for feed in feeds:
        try:
            req = (
                StockLatestQuoteRequest(symbol_or_symbols=alpaca_symbol)
                if feed is None
                else StockLatestQuoteRequest(symbol_or_symbols=alpaca_symbol, feed=feed)
            )
            quote = data_client.get_stock_latest_quote(req).get(alpaca_symbol)
            if quote is not None and _is_fresh_timestamp(getattr(quote, "timestamp", None)):
                ask_val = getattr(quote, "ask_price", None)
                bid_val = getattr(quote, "bid_price", None)
                if ask_val is None and isinstance(quote, dict):
                    ask_val = quote.get("ap")
                    bid_val = quote.get("bp")
                ask = float(ask_val) if ask_val else 0.0
                bid = float(bid_val) if bid_val else 0.0
                if ask > 0 and bid > 0 and ((ask - bid) / ask) <= MAX_QUOTE_SPREAD_PCT:
                    if not ref_price or abs(ask - ref_price) / ref_price <= MAX_LIVE_PRICE_DRIFT_PCT:
                        return ask
        except Exception:
            continue

    for feed in feeds:
        try:
            req = (
                StockLatestTradeRequest(symbol_or_symbols=alpaca_symbol)
                if feed is None
                else StockLatestTradeRequest(symbol_or_symbols=alpaca_symbol, feed=feed)
            )
            trade = data_client.get_stock_latest_trade(req).get(alpaca_symbol)
            if trade is not None and _is_fresh_timestamp(getattr(trade, "timestamp", None)):
                price_val = getattr(trade, "price", None)
                if price_val is None and isinstance(trade, dict):
                    price_val = trade.get("p")
                price = float(price_val) if price_val else 0.0
                if price > 0:
                    if not ref_price or abs(price - ref_price) / ref_price <= MAX_LIVE_PRICE_DRIFT_PCT:
                        return price
        except Exception:
            continue

    return None


def get_margin_budget(open_orders: list | None = None) -> float:
    account = alpaca_client.get_account()
    if open_orders is None:
        open_orders = alpaca_client.get_orders(
            filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500, nested=True)
        )

    pending_buy_reserve = 0.0
    for o in open_orders:
        if o.side == OrderSide.BUY:
            if o.notional:
                pending_buy_reserve += float(o.notional)
            elif o.qty:
                filled_qty = float(getattr(o, "filled_qty", 0) or 0)
                rem_qty = max(0.0, float(o.qty) - filled_qty)
                if rem_qty <= 0:
                    continue
                ref_price = o.limit_price or o.stop_price
                if ref_price:
                    pending_buy_reserve += rem_qty * float(ref_price)
                else:
                    sym = to_alpaca_symbol(o.symbol)
                    live_px = get_live_price(sym)
                    if live_px:
                        pending_buy_reserve += rem_qty * live_px

    equity = float(account.equity)
    long_mv = float(account.long_market_value)
    regt_bp = float(account.regt_buying_power)
    cash = float(account.cash)

    if MAX_LEVERAGE <= 1.0 or equity < MIN_EQUITY_FOR_MARGIN:
        return max(0.0, cash - pending_buy_reserve)

    max_exposure = equity * MAX_LEVERAGE
    leverage_room = max_exposure - long_mv - pending_buy_reserve
    bp_floor = equity * MIN_REGT_BP_PCT
    usable_regt_bp = regt_bp - bp_floor

    return max(0.0, min(leverage_room, usable_regt_bp))


def load_watchlist() -> list[str]:
    if os.path.isfile(WATCHLIST_FILE):
        try:
            with open(WATCHLIST_FILE, "r", encoding="utf-8-sig", errors="ignore") as f:
                lines = f.readlines()

            header_idx = None
            ticker_col = None
            for i, line in enumerate(lines):
                cols = [col.strip().strip('"') for col in line.split(",")]
                col_match = next((c for c in cols if c.lower() in ("ticker", "symbol")), None)
                if col_match is not None:
                    header_idx = i
                    ticker_col = col_match
                    break

            if header_idx is None or ticker_col is None:
                raise ValueError("No 'Ticker' or 'Symbol' column found in watchlist.csv")

            df = pd.read_csv(io.StringIO("".join(lines[header_idx:])), on_bad_lines="skip")
            df.columns = df.columns.str.strip()

            seen: set[str] = set()
            tickers: list[str] = []
            for raw in df[ticker_col].dropna():
                sym = to_alpaca_symbol(str(raw))
                if (
                    sym
                    and sym not in ("TICKER", "SYMBOL")
                    and sym not in DUAL_CLASS_DROP
                    and len(sym) <= 6
                    and sym not in seen
                ):
                    seen.add(sym)
                    tickers.append(sym)

            if tickers:
                print(f"Watchlist ({os.path.basename(WATCHLIST_FILE)}): {len(tickers)} unique tickers loaded.")
                return tickers
            raise ValueError("watchlist.csv contained 0 valid tickers")
        except Exception as e:
            print(f"[WARN] Failed to load {WATCHLIST_FILE} ({e}).")
    else:
        print(f"[WARN] {WATCHLIST_FILE} not found.")

    print("Using hardcoded default fallback watchlist.")
    return ["AAPL", "MSFT", "NVDA", "AVGO", "PLTR"]


def cancel_stale_buy_orders(orders: list, ny_now: datetime) -> bool:
    """Cancel unfilled GTC BUY orders carried over from previous trading days."""
    canceled_any = False
    today_date = ny_now.date()
    for o in orders:
        if o.side != OrderSide.BUY:
            continue
        sub_at = getattr(o, "submitted_at", None)
        if not isinstance(sub_at, datetime):
            continue
        sub_et = sub_at.astimezone(NY_TZ) if sub_at.tzinfo else sub_at.replace(tzinfo=timezone.utc).astimezone(NY_TZ)
        if sub_et.date() < today_date:
            sym = to_alpaca_symbol(o.symbol)
            try:
                alpaca_client.cancel_order_by_id(o.id)
                print(
                    f"  [CANCEL_STALE] Canceled prior-day unfilled BUY order for {sym} (submitted {sub_et.strftime('%Y-%m-%d')})."
                )
                canceled_any = True
            except Exception as e:
                print(f"  [WARN] Could not cancel stale BUY order {o.id} ({sym}): {e}")
    return canceled_any


def _order_provides_stop_protection(o) -> bool:
    """True for standalone stop/trailing-stop sells or bracket/OCO exit groups."""
    if o.side != OrderSide.SELL:
        return False
    o_type = getattr(o, "type", None) or getattr(o, "order_type", None)
    if o_type in (OrderType.STOP, OrderType.STOP_LIMIT, OrderType.TRAILING_STOP):
        return True
    if o.order_class in (OrderClass.BRACKET, OrderClass.OCO):
        return True
    for leg in getattr(o, "legs", None) or []:
        leg_type = getattr(leg, "type", None) or getattr(leg, "order_type", None)
        if leg.side == OrderSide.SELL and leg_type in (
            OrderType.STOP,
            OrderType.STOP_LIMIT,
            OrderType.TRAILING_STOP,
        ):
            return True
    return False


def ensure_protective_stop(
    sym: str,
    pos,
    current_time: str,
    current_open: list | None = None,
) -> None:
    pos_qty = float(pos.qty)
    ref_price = float(pos.current_price)
    if pos_qty <= 0 or ref_price <= 0:
        return

    if current_open is None:
        current_open = alpaca_client.get_orders(
            filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500, nested=True)
        )

    covered_stop_qty = 0.0
    locked_non_stop_qty = 0.0
    for o in current_open:
        if to_alpaca_symbol(o.symbol) != sym or o.side != OrderSide.SELL:
            continue
        rem_qty = max(0.0, float(o.qty or 0) - float(getattr(o, "filled_qty", 0) or 0))
        if _order_provides_stop_protection(o):
            covered_stop_qty += rem_qty
        else:
            locked_non_stop_qty += rem_qty

    qty_avail = float(getattr(pos, "qty_available", pos_qty) or pos_qty)
    uncovered_qty = min(max(0.0, pos_qty - covered_stop_qty - locked_non_stop_qty), qty_avail)
    if uncovered_qty < 1e-4:
        return

    sl = round(ref_price * (1 - STOP_LOSS_PCT), 2)
    if sl <= 0 or sl >= ref_price:
        return

    is_whole = abs(uncovered_qty - round(uncovered_qty)) < 1e-6
    qty_arg = int(round(uncovered_qty)) if is_whole else round(uncovered_qty, 6)
    tif = TimeInForce.GTC if is_whole else TimeInForce.DAY

    stop_order = StopOrderRequest(
        symbol=sym,
        qty=qty_arg,
        side=OrderSide.SELL,
        time_in_force=tif,
        stop_price=sl,
    )
    alpaca_client.submit_order(order_data=stop_order)
    print(f"  [STOP_RESTORED] {sym}: Submitted protective stop-loss for {qty_arg} sh @ ${sl:.2f} ({tif.value})")
    log_trade(
        current_time,
        sym,
        "STOP_RESTORED",
        str(qty_arg),
        f"{ref_price:.2f}",
        "N/A",
        f"Protective SL @ {sl:.2f}",
    )


def close_held_position(
    sym: str,
    ind: str,
    sec: str,
    reason: str,
    current_time: str,
    held_positions_map: dict,
    held_symbols: set[str],
    sold_today_symbols: set[str],
    industry_counts: dict[str, int],
    sector_counts: dict[str, int],
) -> None:
    print(f"  [SELL] {sym} ({reason})")
    current_open = alpaca_client.get_orders(
        filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500, nested=False)
    )
    for order in current_open:
        if to_alpaca_symbol(order.symbol) == sym:
            try:
                alpaca_client.cancel_order_by_id(order.id)
            except Exception as cancel_err:
                print(f"  [WARN] Cancel order {order.id} for {sym}: {cancel_err}")

    cleared = False
    for _ in range(12):
        check_open = alpaca_client.get_orders(
            filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500, nested=False)
        )
        if not any(to_alpaca_symbol(o.symbol) == sym for o in check_open):
            cleared = True
            break
        time.sleep(0.5)

    if not cleared:
        pos = held_positions_map.get(sym)
        if pos is not None:
            try:
                ensure_protective_stop(sym, pos, current_time)
            except Exception as stop_err:
                print(f"  [WARN] Failed to verify/restore protective stop for {sym}: {stop_err}")
        raise RuntimeError(f"Open orders for {sym} did not cancel in time; skipping close_position.")

    try:
        alpaca_client.close_position(sym)
    except Exception:
        pos = held_positions_map.get(sym)
        if pos is not None:
            try:
                ensure_protective_stop(sym, pos, current_time)
            except Exception as stop_err:
                print(f"  [WARN] Failed to restore protective stop for {sym}: {stop_err}")
        raise

    log_trade(current_time, sym, "SELL", "ALL", "MKT", "N/A", reason)
    held_symbols.discard(sym)
    held_positions_map.pop(sym, None)
    sold_today_symbols.add(sym)
    if ind in industry_counts:
        industry_counts[ind] = max(0, industry_counts[ind] - 1)
    if sec in sector_counts:
        sector_counts[sec] = max(0, sector_counts[sec] - 1)


def wait_for_sell_settlement(symbols: set[str]) -> list:
    latest_orders: list = []
    settled = False
    for _ in range(12):
        time.sleep(1.0)
        latest_orders = alpaca_client.get_orders(
            filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500, nested=True)
        )
        has_open_sell = any(
            o.side == OrderSide.SELL and to_alpaca_symbol(o.symbol) in symbols
            for o in latest_orders
        )
        live_pos_syms = {to_alpaca_symbol(p.symbol) for p in alpaca_client.get_all_positions()}
        if not has_open_sell and not (symbols & live_pos_syms):
            settled = True
            break
    if not settled:
        print(f"  [WARN] Sell settlement check timed out for {', '.join(sorted(symbols))}; proceeding conservatively.")
    return latest_orders


def _is_transient_gemini_error(err: Exception) -> bool:
    code = getattr(err, "code", None) or getattr(err, "status_code", None)
    if code in (408, 429, 500, 502, 503, 504):
        return True
    if code in (400, 401, 403, 404):
        return False
    msg = str(err).lower()
    return any(
        tok in msg
        for tok in (
            "503",
            "429",
            "504",
            "unavailable",
            "resource_exhausted",
            "overloaded",
            "high demand",
            "timeout",
            "deadline",
        )
    )


def _extract_parsed(resp, schema_cls):
    finish_reason = None
    if getattr(resp, "candidates", None):
        finish_reason = getattr(resp.candidates[0], "finish_reason", None)
    if getattr(resp, "parsed", None):
        return resp.parsed
    if getattr(resp, "text", None):
        try:
            return schema_cls.model_validate_json(resp.text)
        except Exception as parse_err:
            raise ValueError(f"JSON parse error (finish_reason={finish_reason}): {parse_err}") from parse_err
    raise ValueError(f"Empty response from Gemini (finish_reason={finish_reason}).")


def call_gemini_structured(prompt: str, system_instruction: str, schema_cls, stage_label: str):
    thinking_high = types.ThinkingLevel.HIGH if hasattr(types, "ThinkingLevel") else "HIGH"
    thinking_med = types.ThinkingLevel.MEDIUM if hasattr(types, "ThinkingLevel") else "MEDIUM"

    # Try each active model up to 2 times on HIGH thinking, then fall back to MEDIUM
    for model_name in GEMINI_MODELS:
        for attempt in range(2):
            try:
                resp = ai_client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        response_mime_type="application/json",
                        response_schema=schema_cls,
                        thinking_config=types.ThinkingConfig(thinking_level=thinking_high),
                    ),
                )
                parsed = _extract_parsed(resp, schema_cls)
                print(f"  [INFO] {stage_label} completed with {model_name} (HIGH thinking).")
                return parsed
            except Exception as e:
                code = getattr(e, "code", None) or getattr(e, "status_code", None)
                msg = str(e).lower()
                if code == 404 or "not_found" in msg or "not found" in msg:
                    print(f"  [INFO] {model_name} unavailable for this key; skipping to next fallback.")
                    break
                if code in (401, 403):
                    print(f"  [ERROR] Auth/permission Gemini error on {model_name}: {e}")
                    return None
                if code == 400:
                    print(f"  [WARN] Bad request on {model_name} ({e}); trying fallback model...")
                    break
                if not _is_transient_gemini_error(e):
                    print(f"  [WARN] Unexpected error on {model_name} ({e}); trying fallback...")
                    break
                wait_sec = (2.0 * (attempt + 1)) + random.uniform(1.0, 3.5)
                print(f"  [WARN] {model_name} high demand/timeout ({e}); retrying in {wait_sec:.1f}s...")
                time.sleep(wait_sec)

    for model_name in GEMINI_MODELS:
        try:
            resp = ai_client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    response_mime_type="application/json",
                    response_schema=schema_cls,
                    thinking_config=types.ThinkingConfig(thinking_level=thinking_med),
                ),
            )
            parsed = _extract_parsed(resp, schema_cls)
            print(f"  [INFO] {stage_label} completed with {model_name} (MEDIUM thinking fallback).")
            return parsed
        except Exception as e:
            print(f"  [WARN] Fallback {model_name} (MEDIUM) failed: {e}")

    return None


def format_candidate_block(c: dict) -> str:
    eg_pct = c["earnings_growth"] * 100 if c["earnings_growth"] is not None else None
    gm_pct = c["gross_margin"] * 100 if c["gross_margin"] is not None else None
    om_pct = c["op_margin"] * 100 if c["op_margin"] is not None else None
    pm_pct = c["pm"] * 100 if c["pm"] is not None else None
    si_pct = c["short_pct"] * 100 if c["short_pct"] is not None else None
    status_line = (
        f"ALREADY HELD (${c['held_mv']:,.0f} position, {c['held_pnl_pct']:+.1f}% unrealized) — evaluate for adding another tranche"
        if c["is_held"]
        else "New candidate"
    )
    return f"""### {c['name']} ({c['symbol']})
- Position Status: {status_line}
- Sector / Industry: {c['sector']} / {c['industry']} | Market Cap: {fmt_market_cap(c['market_cap'])}
- Price: ${c['price']:.2f} | Dist from 52w High: {c['dist_from_high'] * 100:.1f}% | Next Earnings: {c['earnings_date']}
- Technicals: 20d Return: {c['ret_20d']:+.1f}% | vs 50-SMA: {c['pct_above_sma50']:+.1f}% | vs 200-SMA: {fmt_signed_pct(c['pct_above_sma200'])} | 14d RSI: {c['rsi_14']:.1f} | Short Float: {fmt_metric(si_pct, '%')}
- Valuation & Growth: Forward P/E: {c['pe']:.1f} | Trailing P/E: {fmt_metric(c['trailing_pe'])} | Rev Growth: {c['rev'] * 100:.1f}% | Earnings Growth: {fmt_metric(eg_pct, '%')} | Analyst Upside: {fmt_metric(c['analyst_upside'], '%')}
- Margins & Health: Gross Margin: {fmt_metric(gm_pct, '%')} | Op Margin: {fmt_metric(om_pct, '%')} | Net Margin: {fmt_metric(pm_pct, '%')} | ROE: {c['roe'] * 100:.1f}% | Op Cash Flow Margin: {fmt_metric(c['ocf_margin'], '%')} | FCF Margin: {fmt_metric(c['fcf_margin'], '%')} | Debt/Equity: {fmt_metric(c['debt_to_equity'], '%')}
- Business Overview: {c['summary']}
- Recent Headlines:
{c['news']}"""


def find_upgrade_incumbent(
    ind: str,
    cand_rank: float,
    audit_records: list[dict],
    held_symbols: set[str],
    bought_today_symbols: set[str],
) -> dict | None:
    eligible = [
        r
        for r in audit_records
        if r["industry"] == ind
        and r["symbol"] in held_symbols
        and r["symbol"] not in bought_today_symbols
    ]
    if not eligible:
        return None
    weakest = min(
        eligible,
        key=lambda r: r["quant_rank"] if r["quant_rank"] is not None else -999.0,
    )
    weakest_rank = weakest["quant_rank"] if weakest["quant_rank"] is not None else -999.0
    if cand_rank > weakest_rank + UPGRADE_RANK_MARGIN:
        return weakest
    return None


def can_candidate_be_bought_pre_ai(
    cand: dict,
    available_budget: float,
    industry_counts: dict[str, int],
    sector_counts: dict[str, int],
    audit_records: list[dict],
    held_symbols: set[str],
    bought_today_symbols: set[str],
) -> bool:
    """Skip un-buyable names before Gemini so we don't waste AI slots or cooldowns."""
    if cand["is_held"]:
        return available_budget >= TARGET_ALLOCATION

    ind = cand["industry"]
    sec = cand["sector"]
    at_industry_cap = ind != "Unknown" and industry_counts.get(ind, 0) >= MAX_STOCKS_PER_INDUSTRY
    at_sector_cap = sec != "Unknown" and sector_counts.get(sec, 0) >= MAX_STOCKS_PER_SECTOR

    if at_industry_cap:
        if not ENABLE_INDUSTRY_UPGRADES:
            return False
        inc = find_upgrade_incumbent(
            ind,
            cand["quant_rank"],
            audit_records,
            held_symbols,
            bought_today_symbols,
        )
        return inc is not None

    if at_sector_cap:
        return False

    return available_budget >= TARGET_ALLOCATION


# ==========================================
# 3. MAIN WORKFLOW
# ==========================================
def main() -> None:
    lock_fh = acquire_script_lock(LOCK_FILENAME)
    if lock_fh is None:
        print("Another bot instance is already running. Exiting cleanly.")
        return

    try:
        ny_now = datetime.now(NY_TZ)
        current_time = ny_now.strftime("%Y-%m-%d %H:%M:%S")
        today_str = ny_now.strftime("%Y-%m-%d")

        clock = alpaca_client.get_clock()
        if not clock.is_open and not RUN_SCREEN_WHEN_CLOSED:
            print(f"Market is currently closed. Next open: {clock.next_open}. Exiting before screening/AI calls.")
            log_trade(
                current_time,
                "SYSTEM",
                "SKIP_CLOSED",
                "0",
                "N/A",
                "N/A",
                f"Market closed; next open at {clock.next_open}",
            )
            return

        watchlist = load_watchlist()
        bought_today_symbols, sold_today_symbols, recent_buy_symbols = load_trade_state(
            today_str, ADD_ON_COOLDOWN_DAYS
        )
        ai_cooldown_symbols = load_recent_ai_rejects(
            today_str, AI_REJECT_COOLDOWN_DAYS, AI_REJECT_SEVEN_COOLDOWN_DAYS
        )
        if ai_cooldown_symbols:
            print(
                f"AI cooldown ({AI_REJECT_SEVEN_COOLDOWN_DAYS}d for 7/10, {AI_REJECT_COOLDOWN_DAYS}d for <=6/10): "
                f"skipping {len(ai_cooldown_symbols)} recently rejected ticker(s)."
            )

        # ==========================================
        # 4. PORTFOLIO AUDIT & REBALANCING
        # ==========================================
        open_orders = alpaca_client.get_orders(
            filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500, nested=True)
        )
        if clock.is_open and cancel_stale_buy_orders(open_orders, ny_now):
            time.sleep(1.0)
            open_orders = alpaca_client.get_orders(
                filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500, nested=True)
            )

        positions = alpaca_client.get_all_positions()
        # Only track long positions managed by this strategy (ignore any manual shorts)
        held_positions_map = {
            to_alpaca_symbol(p.symbol): p
            for p in positions
            if float(p.qty) > 0
        }
        held_symbols = set(held_positions_map.keys())
        open_buy_order_symbols = {
            to_alpaca_symbol(o.symbol) for o in open_orders if o.side == OrderSide.BUY
        }

        print("Downloading 1-year price history for watchlist and held positions...")
        prefetch_history(list(dict.fromkeys(watchlist + list(held_symbols))), period=HISTORY_PERIOD)

        trend_watchlist: list[str] = []
        skipped_order_or_recent = 0
        skipped_ai_cooldown = 0

        for symbol in watchlist:
            is_held = symbol in held_symbols
            if symbol in ai_cooldown_symbols:
                skipped_ai_cooldown += 1
                continue
            if (
                symbol in open_buy_order_symbols
                or symbol in sold_today_symbols
                or (is_held and symbol in recent_buy_symbols)
            ):
                skipped_order_or_recent += 1
                continue
            if is_held and float(held_positions_map[symbol].market_value) + TARGET_ALLOCATION > MAX_POSITION_VALUE:
                skipped_order_or_recent += 1
                continue
            df_h = get_stock_history(symbol, period=HISTORY_PERIOD)
            if passes_entry_trend(df_h):
                trend_watchlist.append(symbol)

        info_targets = list(dict.fromkeys(list(held_symbols) + trend_watchlist))
        print(f"Fetching fundamentals in parallel for {len(info_targets)} held/trend-eligible symbols...")
        prefetch_info(info_targets, max_workers=INFO_FETCH_WORKERS)

        industry_counts: dict[str, int] = {}
        sector_counts: dict[str, int] = {}
        audit_records: list[dict] = []

        for sym, p in held_positions_map.items():
            try:
                _, info = get_stock_info(sym)
                df_p = get_stock_history(sym, period=HISTORY_PERIOD)

                sec = info.get("sector") or "Unknown"
                ind = info.get("industry") or "Unknown"
                rev = safe_float(info, "revenueGrowth")
                pe = safe_float(info, "forwardPE")
                roe = safe_float(info, "returnOnEquity")
                debt_to_equity = safe_float(info, "debtToEquity")
                fcf = safe_float(info, "freeCashflow")
                total_rev = safe_float(info, "totalRevenue")
                fcf_margin = (fcf / total_rev * 100) if (fcf is not None and total_rev and total_rev > 0) else None

                q_rank: float | None = None
                if rev is not None and roe is not None and pe is not None and pe > 0:
                    q_rank = compute_quant_rank(rev, roe, fcf_margin, debt_to_equity, pe)

                if not df_p.empty and len(df_p) >= 200:
                    px_p = float(df_p["Close"].iloc[-1])
                    sma50_p = float(df_p["Close"].rolling(50).mean().iloc[-1])
                    sma200_p = float(df_p["Close"].rolling(200).mean().iloc[-1])
                    above_sma50 = px_p > sma50_p
                    uptrend = above_sma50 or (px_p > sma200_p)
                    trend_fail_reason = "Below both 50-day and 200-day SMA"
                elif not df_p.empty and len(df_p) >= 50:
                    px_p = float(df_p["Close"].iloc[-1])
                    sma50_p = float(df_p["Close"].rolling(50).mean().iloc[-1])
                    above_sma50 = px_p > sma50_p
                    uptrend = above_sma50
                    trend_fail_reason = "Below 50-day SMA (<200 bars history)"
                else:
                    print(f"  [WARN] Insufficient history (<50 bars) for held position {sym}; skipping trend sell check.")
                    above_sma50 = True
                    uptrend = True
                    trend_fail_reason = ""

                cyclical_exempt = (
                    sec in {"Energy", "Basic Materials"}
                    and rev is not None
                    and rev >= 0.0
                    and fcf_margin is not None
                    and fcf_margin >= CYCLICAL_MIN_FCF_MARGIN
                )

                rev_fail_reason = ""
                if rev is None:
                    print(f"  [WARN] Missing revenueGrowth for held position {sym}; skipping growth sell check.")
                    rev_ok = True
                elif cyclical_exempt or rev >= SELL_MIN_REV_GROWTH:
                    rev_ok = True
                elif rev >= 0.0 and above_sma50:
                    # Don't liquidate an uptrending winner over a single soft positive YoY comp quarter
                    rev_ok = True
                else:
                    rev_ok = False
                    rev_fail_reason = (
                        f"Revenue contraction ({rev * 100:.1f}%)"
                        if rev < 0.0
                        else f"Slowing revenue ({rev * 100:.1f}%) below 50-SMA"
                    )

                audit_records.append(
                    {
                        "symbol": sym,
                        "sector": sec,
                        "industry": ind,
                        "rev": rev,
                        "rev_ok": rev_ok,
                        "rev_fail_reason": rev_fail_reason,
                        "uptrend": uptrend,
                        "trend_fail_reason": trend_fail_reason,
                        "quant_rank": q_rank,
                        "market_value": float(p.market_value),
                        "avg_entry": float(p.avg_entry_price),
                        "current_price": float(p.current_price),
                        "qty": float(p.qty),
                    }
                )
                industry_counts[ind] = industry_counts.get(ind, 0) + 1
                sector_counts[sec] = sector_counts.get(sec, 0) + 1
            except Exception as e:
                print(f"  [ERROR] Gathering audit data for {sym}: {e}")
                industry_counts["Unknown"] = industry_counts.get("Unknown", 0) + 1
                sector_counts["Unknown"] = sector_counts.get("Unknown", 0) + 1

        sold_this_run: set[str] = set()
        if not clock.is_open:
            print(f"Market is currently closed (next open: {clock.next_open}). Skipping portfolio sells/rebalancing.")
        else:
            remaining_records = []
            for rec in audit_records:
                if rec["symbol"] in bought_today_symbols:
                    remaining_records.append(rec)
                    continue
                if not (rec["rev_ok"] and rec["uptrend"]):
                    try:
                        reason = rec["rev_fail_reason"] if not rec["rev_ok"] else rec["trend_fail_reason"]
                        close_held_position(
                            rec["symbol"],
                            rec["industry"],
                            rec["sector"],
                            reason,
                            current_time,
                            held_positions_map,
                            held_symbols,
                            sold_today_symbols,
                            industry_counts,
                            sector_counts,
                        )
                        sold_this_run.add(rec["symbol"])
                    except Exception as e:
                        print(f"  [ERROR] Selling {rec['symbol']}: {e}")
                        log_trade(current_time, rec["symbol"], "SELL_ERROR", "ALL", "MKT", "N/A", str(e)[:200])
                        remaining_records.append(rec)
                else:
                    remaining_records.append(rec)

            by_industry: dict[str, list[dict]] = {}
            for rec in remaining_records:
                if rec["industry"] != "Unknown":
                    by_industry.setdefault(rec["industry"], []).append(rec)

            for ind, recs in by_industry.items():
                if len(recs) > MAX_STOCKS_PER_INDUSTRY:
                    trimmable = [r for r in recs if r["symbol"] not in bought_today_symbols]
                    recs_sorted = sorted(
                        trimmable,
                        key=lambda r: (
                            r["quant_rank"] if r["quant_rank"] is not None else -999.0,
                            r["rev"] if r["rev"] is not None else -999.0,
                        ),
                    )
                    excess_count = len(recs) - MAX_STOCKS_PER_INDUSTRY
                    for rec in recs_sorted[:excess_count]:
                        try:
                            close_held_position(
                                rec["symbol"],
                                ind,
                                rec["sector"],
                                f"Industry cap exceeded ({ind})",
                                current_time,
                                held_positions_map,
                                held_symbols,
                                sold_today_symbols,
                                industry_counts,
                                sector_counts,
                            )
                            sold_this_run.add(rec["symbol"])
                        except Exception as e:
                            print(f"  [ERROR] Trimming {rec['symbol']}: {e}")
                            log_trade(current_time, rec["symbol"], "SELL_ERROR", "ALL", "MKT", "N/A", str(e)[:200])

            if sold_this_run:
                open_orders = wait_for_sell_settlement(sold_this_run)
                open_buy_order_symbols = {
                    to_alpaca_symbol(o.symbol) for o in open_orders if o.side == OrderSide.BUY
                }

            for sym in list(held_symbols):
                pos = held_positions_map.get(sym)
                if pos is None:
                    continue
                try:
                    ensure_protective_stop(sym, pos, current_time, current_open=open_orders)
                except Exception as e:
                    print(f"  [WARN] Protective stop audit error for {sym}: {e}")

            audit_records = [r for r in audit_records if r["symbol"] in held_symbols]

        available_budget = get_margin_budget(open_orders=open_orders)
        print(f"Post-audit status: {len(held_symbols)} held positions | Available budget: ${available_budget:.2f}")

        # ==========================================
        # 5. QUANTITATIVE & TECHNICAL PRE-SCREEN
        # ==========================================
        pre_screened: list[dict] = []
        now_ts = time.time()

        for symbol in trend_watchlist:
            is_held = symbol in held_symbols
            held_mv = 0.0
            held_pnl_pct = 0.0
            if is_held:
                pos_obj = held_positions_map[symbol]
                held_mv = float(pos_obj.market_value)
                plpc = getattr(pos_obj, "unrealized_plpc", None)
                held_pnl_pct = float(plpc) * 100 if plpc is not None else 0.0

            try:
                df_hist = get_stock_history(symbol, period=HISTORY_PERIOD)
                if df_hist.empty or len(df_hist) < 50:
                    continue

                price = float(df_hist["Close"].iloc[-1])
                if price < MIN_STOCK_PRICE:
                    log_screen(
                        current_time,
                        symbol,
                        "N/A",
                        "N/A",
                        "N/A",
                        "REJECTED",
                        f"Price ${price:.2f} below ${MIN_STOCK_PRICE:.2f} minimum",
                    )
                    continue

                sma50 = float(df_hist["Close"].rolling(50).mean().iloc[-1])
                sma200 = float(df_hist["Close"].rolling(200).mean().iloc[-1]) if len(df_hist) >= 200 else None

                base_20d = float(df_hist["Close"].iloc[-21])
                ret_20d = ((price / base_20d - 1.0) * 100) if base_20d > 0 else 0.0
                pct_above_sma50 = (price / sma50 - 1.0) * 100
                pct_above_sma200 = ((price / sma200 - 1.0) * 100) if sma200 else None

                delta = df_hist["Close"].diff()
                avg_gain = delta.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
                avg_loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
                last_gain, last_loss = avg_gain.iloc[-1], avg_loss.iloc[-1]
                if pd.isna(last_gain) or pd.isna(last_loss):
                    rsi_14 = 50.0
                elif last_loss == 0:
                    rsi_14 = 100.0 if last_gain > 0 else 50.0
                else:
                    rs = last_gain / last_loss
                    rsi_14 = float(100 - (100 / (1 + rs)))

                stock, info = get_stock_info(symbol)

                pe = safe_float(info, "forwardPE")
                trailing_pe = safe_float(info, "trailingPE")
                roe = safe_float(info, "returnOnEquity")
                high = safe_float(info, "fiftyTwoWeekHigh")
                rev = safe_float(info, "revenueGrowth")
                pm = safe_float(info, "profitMargins")
                earnings_growth = safe_float(info, "earningsGrowth")

                if pe is None or roe is None or high is None or rev is None or high <= 0:
                    log_screen(current_time, symbol, "N/A", "N/A", "N/A", "REJECTED", "Missing Fundamental Data")
                    continue

                dist_from_high = (high - price) / high
                if dist_from_high > BUY_MAX_DIST_HIGH:
                    log_screen(
                        current_time,
                        symbol,
                        f"{pe:.2f}",
                        f"{roe * 100:.1f}%",
                        "N/A",
                        "REJECTED",
                        f"Too Far From 52w High ({dist_from_high * 100:.1f}%)",
                    )
                    continue

                sector = info.get("sector") or "Unknown"
                industry = info.get("industry") or "Unknown"

                debt_to_equity = safe_float(info, "debtToEquity")
                fcf = safe_float(info, "freeCashflow")
                ocf = safe_float(info, "operatingCashflow")
                total_rev = safe_float(info, "totalRevenue")
                fcf_margin = (fcf / total_rev * 100) if (fcf is not None and total_rev and total_rev > 0) else None
                ocf_margin = (ocf / total_rev * 100) if (ocf is not None and total_rev and total_rev > 0) else None

                cyclical_passes = (
                    sector in {"Energy", "Basic Materials"}
                    and rev >= 0.0
                    and fcf_margin is not None
                    and fcf_margin >= CYCLICAL_MIN_FCF_MARGIN
                )
                compounder_passes = (
                    rev >= COMPOUNDER_MIN_REV_GROWTH
                    and earnings_growth is not None
                    and earnings_growth >= COMPOUNDER_MIN_EARN_GROWTH
                    and fcf_margin is not None
                    and fcf_margin >= COMPOUNDER_MIN_FCF_MARGIN
                    and roe >= COMPOUNDER_MIN_ROE
                )
                rev_passes = (rev >= BUY_MIN_REV_GROWTH) or cyclical_passes or compounder_passes

                turnaround_exempt = (
                    trailing_pe is not None
                    and trailing_pe > 0
                    and 0 < pe <= trailing_pe * 0.75
                )
                earnings_ok = (
                    earnings_growth is None
                    or earnings_growth >= BUY_MIN_EARNINGS_GROWTH
                    or turnaround_exempt
                )

                fail_reasons = []
                if not (0 < pe <= BUY_MAX_FORWARD_PE):
                    fail_reasons.append(f"Forward P/E={pe:.1f}")
                if roe < BUY_MIN_ROE:
                    fail_reasons.append(f"ROE={roe * 100:.1f}%")
                if not rev_passes:
                    fail_reasons.append(f"RevGrowth={rev * 100:.1f}%")
                if not earnings_ok:
                    fail_reasons.append(f"EarnGrowth={earnings_growth * 100:.1f}%")
                if pm is not None and pm <= -0.10:
                    fail_reasons.append(f"ProfitMargin={pm * 100:.1f}%")

                if fail_reasons:
                    log_screen(
                        current_time,
                        symbol,
                        f"{pe:.2f}",
                        f"{roe * 100:.1f}%",
                        "N/A",
                        "REJECTED",
                        f"Failed Fundamental Pre-Screen ({', '.join(fail_reasons)})",
                    )
                    continue

                gross_margin = safe_float(info, "grossMargins")
                op_margin = safe_float(info, "operatingMargins")
                market_cap = safe_float(info, "marketCap")
                short_pct = safe_float(info, "shortPercentOfFloat")

                target_price = safe_float(info, "targetMeanPrice")
                analyst_upside = ((target_price / price - 1.0) * 100) if target_price else None

                earn_ts = info.get("earningsTimestampStart") or info.get("earningsTimestamp")
                if isinstance(earn_ts, (int, float)) and earn_ts >= now_ts:
                    earnings_str = datetime.fromtimestamp(earn_ts, tz=NY_TZ).strftime("%Y-%m-%d")
                else:
                    earnings_str = "Unknown"

                summary = (info.get("longBusinessSummary") or "No summary available.")[:600]
                news_block = get_recent_headlines(stock, limit=4)
                time.sleep(0.15)
                quant_rank = compute_quant_rank(rev, roe, fcf_margin, debt_to_equity, pe)

                pre_screened.append(
                    {
                        "symbol": symbol,
                        "name": info.get("shortName", symbol),
                        "is_held": is_held,
                        "held_mv": held_mv,
                        "held_pnl_pct": held_pnl_pct,
                        "sector": sector,
                        "industry": industry,
                        "market_cap": market_cap,
                        "price": price,
                        "pe": pe,
                        "trailing_pe": trailing_pe,
                        "roe": roe,
                        "rev": rev,
                        "earnings_growth": earnings_growth,
                        "gross_margin": gross_margin,
                        "op_margin": op_margin,
                        "pm": pm,
                        "debt_to_equity": debt_to_equity,
                        "fcf_margin": fcf_margin,
                        "ocf_margin": ocf_margin,
                        "short_pct": short_pct,
                        "analyst_upside": analyst_upside,
                        "earnings_date": earnings_str,
                        "dist_from_high": dist_from_high,
                        "ret_20d": ret_20d,
                        "pct_above_sma50": pct_above_sma50,
                        "pct_above_sma200": pct_above_sma200,
                        "rsi_14": rsi_14,
                        "quant_rank": quant_rank,
                        "summary": summary,
                        "news": news_block,
                    }
                )
            except Exception as e:
                print(f"  [ERROR] Pre-screening {symbol}: {e}")
                log_screen(current_time, symbol, "N/A", "N/A", "N/A", "ERROR", str(e)[:200])

        # Filter out un-buyable names BEFORE sending to Gemini so we don't burn AI cooldowns
        buyable_candidates = [
            c
            for c in pre_screened
            if can_candidate_be_bought_pre_ai(
                c,
                available_budget,
                industry_counts,
                sector_counts,
                audit_records,
                held_symbols,
                bought_today_symbols,
            )
        ]
        skipped_unbuyable = len(pre_screened) - len(buyable_candidates)

        buyable_candidates.sort(key=lambda c: c["quant_rank"], reverse=True)
        ai_batch = buyable_candidates[:MAX_CANDIDATES_FOR_AI]

        print(
            f"Funnel: {len(watchlist)} watchlist | "
            f"ai_cooldown={skipped_ai_cooldown} | "
            f"held_or_recent={skipped_order_or_recent} | "
            f"trend_pass={len(trend_watchlist)} | "
            f"quant_pass={len(pre_screened)} | "
            f"unbuyable_skipped={skipped_unbuyable} | "
            f"sent_to_ai={len(ai_batch)}"
        )

        # ==========================================
        # 6. HOLISTIC AI EVALUATION + 7/10 SECOND-LOOK SCRUTINY
        # ==========================================
        qualified_candidates: list[dict] = []
        pass_decision_label = "AI_PASS" if clock.is_open else "DRY_RUN_PASS"
        reject_decision_label = "AI_REJECT" if clock.is_open else "DRY_RUN_REJECT"

        if not ai_batch:
            print("No actionable candidates to send to Gemini. Skipping AI evaluation.")
        else:
            SYSTEM_INSTRUCTION = (
                "You are a practical stock analyst looking for strong opportunities to grow capital. "
                "Score each candidate strictly on its own merits using the 4-part rubric (1 to 10 points). "
                "Write in plain, everyday English—state facts and numbers simply without Wall Street jargon "
                "or dramatic buzzwords. Look at the whole picture: growth, margins, ROE, cash flow, debt, "
                "valuation, chart setup (including both 50-day and 200-day SMAs), and news. "
                "A stock slightly below its 50-day SMA while comfortably above its 200-day SMA may simply be "
                "a healthy pullback, not a broken trend. If a stock is marked ALREADY HELD, evaluate whether "
                "buying more of it at today's price and setup is genuinely attractive right now. "
                "Do not nitpick normal things (like debt under ~100% D/E when profitability is strong), "
                "treat routine single-bank analyst notes as neutral noise, and count large insider stock buys "
                "as positive. If an otherwise good company has any noticeable blemish (stretched price, heavy "
                "cash burn, high debt, cyclical/demand risk, slowing margins, or headline noise), keep its total "
                "at 7 at best. Reserve 8–10 for clean opportunities with no major blemishes."
            )

            candidate_blocks = [format_candidate_block(c) for c in ai_batch]

            holistic_prompt = f"""
Score this cohort of {len(ai_batch)} pre-screened stocks as of {today_str} strictly on standalone quality and upside potential.
Do NOT adjust scores for portfolio slots, sector counts, or cash budget—separate code handles sizing and limits.

Rubric (Total = 1 to 10; Passing requires >= {MIN_CONVICTION_SCORE}):
1. `growth_and_business_score` (1–3): 1=slowing or weak positioning, 2=solid business & growth, 3=standout growth runway & market position.
2. `financial_health_score` (0–3): Judge margins, ROE, operating/free cash flow, and debt together. 0=weak/fragile finances, 1=mixed or clearly flawed, 2=solid overall, 3=high profitability & clean balance sheet.
3. `valuation_and_upside_score` (0–2): 0=expensive for its growth, 1=fair price, 2=attractive price with room to appreciate.
4. `setup_and_news_score` (0–2): 0=RSI > 75, earnings within ~7 days, weakening chart, or real headline trouble; 1=healthy trend or mild pullback with routine news; 2=good setup plus a concrete positive driver (earnings/guidance raise, buybacks, or large insider buying).

Scoring Anchor:
- 8–10: Clean growth opportunity across fundamentals, price, and timing.
- 7: Good company with a noticeable blemish (any real flaw in valuation, cash flow/capex, debt, margins, cyclicality, or news)—keep blemished companies at 7 at best.
- <= 6: Multiple flaws, weak risk/reward, or unresolved red flags.

Set `pass_stock=True` if total score >= {MIN_CONVICTION_SCORE} and there are no unresolved red flags.

Candidates:
{chr(10).join(candidate_blocks)}
""".strip()

            judgment = call_gemini_structured(
                holistic_prompt,
                SYSTEM_INSTRUCTION,
                PortfolioJudgment,
                "Gemini Pass 1 (cohort)",
            )

            if judgment is None:
                print("  [ERROR] Holistic Gemini evaluation failed across all fallback models.")
                log_screen(current_time, "BATCH_AI", "N/A", "N/A", "N/A", "ERROR", "Gemini batch call failed across fallbacks")
            else:
                print(f"\nGemini Cohort View: {judgment.portfolio_summary}\n")
                candidates_by_sym = {c["symbol"]: c for c in ai_batch}
                seen_evals: set[str] = set()
                seven_candidates: list[dict] = []

                for ev in judgment.evaluations:
                    sym = to_alpaca_symbol(ev.symbol)
                    if sym not in candidates_by_sym or sym in seen_evals:
                        continue
                    seen_evals.add(sym)

                    cand = candidates_by_sym[sym]
                    score = (
                        ev.growth_and_business_score
                        + ev.financial_health_score
                        + ev.valuation_and_upside_score
                        + ev.setup_and_news_score
                    )
                    rubric_str = (
                        f"Growth {ev.growth_and_business_score}/3, "
                        f"Fin {ev.financial_health_score}/3, "
                        f"Val {ev.valuation_and_upside_score}/2, "
                        f"Setup {ev.setup_and_news_score}/2"
                    )
                    notes = (
                        f"Rubric: {rubric_str} | "
                        f"News: {ev.news_impact} | Bull: {ev.bull_case} | Bear: {ev.bear_case}"
                    )
                    held_tag = " [ADD-ON]" if cand["is_held"] else ""

                    if ev.pass_stock and score >= 8:
                        qualified_candidates.append(
                            {
                                "symbol": sym,
                                "score": score,
                                "quant_rank": cand["quant_rank"],
                                "sector": cand["sector"],
                                "industry": cand["industry"],
                                "price": cand["price"],
                                "pe": cand["pe"],
                                "roe": cand["roe"],
                                "notes": notes,
                            }
                        )
                        print(f"  [PASS]{held_tag} {sym} (Score {score}/10 | {rubric_str}) | Bull: {ev.bull_case} | Catch: {ev.bear_case}")
                        log_screen(
                            current_time,
                            sym,
                            f"{cand['pe']:.2f}",
                            f"{cand['roe'] * 100:.1f}%",
                            f"{score}/10",
                            pass_decision_label,
                            notes,
                        )
                    elif ev.pass_stock and score == 7:
                        seven_candidates.append(
                            {
                                "cand": cand,
                                "score": score,
                                "rubric_str": rubric_str,
                                "bull_case": ev.bull_case,
                                "bear_case": ev.bear_case,
                                "news_impact": ev.news_impact,
                                "notes": notes,
                            }
                        )
                    else:
                        print(f"  [REJECT]{held_tag} {sym} (Score {score}/10 | {rubric_str}) | {ev.bear_case}")
                        log_screen(
                            current_time,
                            sym,
                            f"{cand['pe']:.2f}",
                            f"{cand['roe'] * 100:.1f}%",
                            f"{score}/10",
                            reject_decision_label,
                            notes,
                        )

                # Pass 2: Balanced risk/reward check on 7/10 candidates
                if seven_candidates:
                    print(f"\nRunning focused second-look scrutiny on {len(seven_candidates)} 7/10 candidate(s)...")
                    scrutiny_system = (
                        f"You are doing a balanced final check on 7/10 stock picks before committing ${TARGET_ALLOCATION:,.0f} each. "
                        "Write in plain, everyday English. Each stock scored 7/10 because it has both real strengths "
                        "and a noticeable catch. Weigh the upside and current timing objectively against the catch—approve "
                        "if risk/reward looks favorable at today's price, or pass if the catch is likely to hold returns back."
                    )
                    scrutiny_blocks = []
                    for item in seven_candidates:
                        c = item["cand"]
                        scrutiny_blocks.append(
                            f"""{format_candidate_block(c)}
- First-Pass Score: 7/10 ({item['rubric_str']})
- First-Pass Bull Case: {item['bull_case']}
- First-Pass Catch / Risk: {item['bear_case']}
- First-Pass News Read: {item['news_impact']}"""
                        )

                    scrutiny_prompt = f"""
Review these {len(seven_candidates)} 7/10 candidates as of {today_str} and make a practical buy-or-wait call.

For each ticker:
- Set `approve_buy=True` if the business quality, chart timing, and valuation provide a sensible margin of safety and favorable risk/reward despite the catch.
- Set `approve_buy=False` if the catch creates an unfavorable near-term setup (for example: overbought RSI after a steep run, earnings within ~7 days with poor cushion, unresolved legal/M&A overhang, or stretched valuation with thin growth).
- If marked ALREADY HELD, only approve adding another ${TARGET_ALLOCATION:,.0f} tranche if today's setup is genuinely compelling.

7/10 Candidates:
{chr(10).join(scrutiny_blocks)}
""".strip()

                    scrutiny_judgment = call_gemini_structured(
                        scrutiny_prompt,
                        scrutiny_system,
                        SevenScrutinyJudgment,
                        "Gemini Pass 2 (7/10 scrutiny)",
                    )

                    seven_by_sym = {item["cand"]["symbol"]: item for item in seven_candidates}
                    if scrutiny_judgment is None:
                        print("  [WARN] 7/10 scrutiny call failed; skipping unverified 7/10s for this run.")
                        for item in seven_candidates:
                            c = item["cand"]
                            log_screen(
                                current_time,
                                c["symbol"],
                                f"{c['pe']:.2f}",
                                f"{c['roe'] * 100:.1f}%",
                                "7/10",
                                "AI_SCRUTINY_ERROR",
                                f"{item['notes']} | Scrutiny call failed",
                            )
                    else:
                        seen_scrutiny: set[str] = set()
                        for dec in scrutiny_judgment.evaluations:
                            sym = to_alpaca_symbol(dec.symbol)
                            if sym not in seven_by_sym or sym in seen_scrutiny:
                                continue
                            seen_scrutiny.add(sym)

                            item = seven_by_sym[sym]
                            c = item["cand"]
                            held_tag = " [ADD-ON]" if c["is_held"] else ""
                            full_notes = f"{item['notes']} | Scrutiny: {dec.scrutiny_reason}"

                            if dec.approve_buy:
                                qualified_candidates.append(
                                    {
                                        "symbol": sym,
                                        "score": item["score"],
                                        "quant_rank": c["quant_rank"],
                                        "sector": c["sector"],
                                        "industry": c["industry"],
                                        "price": c["price"],
                                        "pe": c["pe"],
                                        "roe": c["roe"],
                                        "notes": full_notes,
                                    }
                                )
                                print(f"  [PASS - 7/10 VERIFIED]{held_tag} {sym} | {dec.scrutiny_reason}")
                                log_screen(
                                    current_time,
                                    sym,
                                    f"{c['pe']:.2f}",
                                    f"{c['roe'] * 100:.1f}%",
                                    "7/10",
                                    pass_decision_label,
                                    full_notes,
                                )
                            else:
                                print(f"  [REJECT - 7/10 SCRUTINY]{held_tag} {sym} | {dec.scrutiny_reason}")
                                log_screen(
                                    current_time,
                                    sym,
                                    f"{c['pe']:.2f}",
                                    f"{c['roe'] * 100:.1f}%",
                                    "7/10",
                                    reject_decision_label,
                                    full_notes,
                                )

                        for sym in set(seven_by_sym) - seen_scrutiny:
                            item = seven_by_sym[sym]
                            c = item["cand"]
                            print(f"  [WARN] 7/10 scrutiny omitted {sym}; skipping.")
                            log_screen(
                                current_time,
                                sym,
                                f"{c['pe']:.2f}",
                                f"{c['roe'] * 100:.1f}%",
                                "7/10",
                                "AI_SCRUTINY_OMITTED",
                                f"{item['notes']} | Omitted in Pass 2",
                            )

                missing_from_ai = set(candidates_by_sym) - seen_evals
                if missing_from_ai:
                    print(f"  [WARN] Gemini omitted {len(missing_from_ai)} candidate(s): {', '.join(sorted(missing_from_ai))}")
                    for m_sym in sorted(missing_from_ai):
                        m_cand = candidates_by_sym[m_sym]
                        log_screen(
                            current_time,
                            m_sym,
                            f"{m_cand['pe']:.2f}",
                            f"{m_cand['roe'] * 100:.1f}%",
                            "N/A",
                            "AI_OMITTED",
                            "Omitted from Gemini response",
                        )

        qualified_candidates.sort(key=lambda item: (item["score"], item["quant_rank"]), reverse=True)
        print(f"Screening complete: {len(qualified_candidates)} approved (ranked by conviction & quant rank).")

        # ==========================================
        # 7. EXECUTE ORDERS (MARKETABLE LIMIT + GTC BRACKETS)
        # ==========================================
        if not clock.is_open:
            print(f"Market is currently closed. Next open: {clock.next_open}. Skipping order execution.")
            log_trade(
                current_time,
                "SYSTEM",
                "SKIP_CLOSED",
                "0",
                "N/A",
                "N/A",
                f"Market closed; next open at {clock.next_open}",
            )
        else:
            max_allowed_cost = TARGET_ALLOCATION * MAX_ALLOCATION_MULTIPLIER

            for candidate in qualified_candidates:
                sym = candidate["symbol"]
                sec = candidate["sector"]
                ind = candidate["industry"]
                score = candidate["score"]
                cand_rank = candidate["quant_rank"]
                ref_price = candidate["price"]

                is_addon = sym in held_symbols
                if sym in open_buy_order_symbols or sym in sold_today_symbols or (is_addon and sym in recent_buy_symbols):
                    print(f"  [SKIP] {sym}: Open BUY order exists, sold today, or bought within {ADD_ON_COOLDOWN_DAYS}d.")
                    continue

                at_industry_cap = (
                    (not is_addon)
                    and ind != "Unknown"
                    and industry_counts.get(ind, 0) >= MAX_STOCKS_PER_INDUSTRY
                )
                at_sector_cap = (
                    (not is_addon)
                    and sec != "Unknown"
                    and sector_counts.get(sec, 0) >= MAX_STOCKS_PER_SECTOR
                )
                upgrade_incumbent: dict | None = None

                if at_industry_cap:
                    if ENABLE_INDUSTRY_UPGRADES and score >= UPGRADE_MIN_SCORE:
                        upgrade_incumbent = find_upgrade_incumbent(
                            ind, cand_rank, audit_records, held_symbols, bought_today_symbols
                        )
                    if upgrade_incumbent is None:
                        print(f"  [SKIP] {sym}: Industry cap ({MAX_STOCKS_PER_INDUSTRY}) reached for {ind}.")
                        continue
                elif at_sector_cap:
                    print(f"  [SKIP] {sym}: Sector cap ({MAX_STOCKS_PER_SECTOR}) reached for {sec}.")
                    continue

                if upgrade_incumbent is None and available_budget < TARGET_ALLOCATION:
                    print(
                        f"  [SKIP] {sym}: Remaining budget (${available_budget:.2f}) is below target allocation (${TARGET_ALLOCATION:.2f})."
                    )
                    continue

                try:
                    price = get_live_price(sym, ref_price=ref_price)
                    if price is None or price < MIN_STOCK_PRICE:
                        print(f"  [SKIP] {sym}: Could not retrieve valid fresh live Alpaca quote/trade (>= ${MIN_STOCK_PRICE:.2f}).")
                        continue

                    entry_limit = round(price * (1 + ENTRY_LIMIT_SLIPPAGE_PCT), 2)
                    if entry_limit > max_allowed_cost:
                        print(
                            f"  [SKIP] {sym}: Entry limit (${entry_limit:.2f}) exceeds max per-order cap (${max_allowed_cost:.2f}) for integer bracket orders."
                        )
                        continue

                    qty = max(1, int(round(TARGET_ALLOCATION / price)))
                    if entry_limit * qty > max_allowed_cost:
                        qty = max(1, int(TARGET_ALLOCATION // entry_limit))
                    estimated_cost = entry_limit * qty

                    projected_budget = available_budget + (
                        upgrade_incumbent["market_value"] * UPGRADE_SLIPPAGE_HAIRCUT
                        if upgrade_incumbent
                        else 0.0
                    )

                    if is_addon:
                        current_mv = float(held_positions_map[sym].market_value)
                        remaining_pos_room = max(0.0, MAX_POSITION_VALUE - current_mv)
                        cap_budget = min(projected_budget, remaining_pos_room)
                    else:
                        cap_budget = projected_budget

                    if estimated_cost > cap_budget and qty > 1:
                        max_affordable_qty = int(cap_budget // entry_limit)
                        if max_affordable_qty >= 1:
                            qty = max_affordable_qty
                            estimated_cost = entry_limit * qty

                    if estimated_cost > max_allowed_cost:
                        print(
                            f"  [SKIP] {sym}: Order cost (${estimated_cost:.2f}) exceeds max per-order cap (${max_allowed_cost:.2f})."
                        )
                        continue

                    if is_addon and (float(held_positions_map[sym].market_value) + estimated_cost) > MAX_POSITION_VALUE:
                        print(
                            f"  [SKIP] {sym}: Adding ${estimated_cost:.2f} would exceed max position cap (${MAX_POSITION_VALUE:.2f})."
                        )
                        continue

                    if estimated_cost > projected_budget:
                        print(
                            f"  [SKIP] {sym}: {qty} share(s) cost ${estimated_cost:.2f}, exceeding projected budget (${projected_budget:.2f})."
                        )
                        continue

                    tp = round(price * (1 + TAKE_PROFIT_PCT), 2)
                    sl = round(price * (1 - STOP_LOSS_PCT), 2)
                    if tp <= entry_limit or sl >= price or sl <= 0:
                        print(
                            f"  [SKIP] {sym}: Invalid bracket levels (price={price:.2f}, limit={entry_limit:.2f}, tp={tp}, sl={sl})."
                        )
                        continue

                    if upgrade_incumbent is not None:
                        inc_sym = upgrade_incumbent["symbol"]
                        inc_rank = upgrade_incumbent["quant_rank"]
                        inc_rank_str = f"{inc_rank:.2f}" if inc_rank is not None else "N/A"
                        print(
                            f"  [UPGRADE] Rotating {inc_sym} (rank {inc_rank_str}) -> {sym} (Score {score}/10, rank {cand_rank:.2f}) in {ind}"
                        )
                        close_held_position(
                            inc_sym,
                            ind,
                            upgrade_incumbent["sector"],
                            f"Conviction upgrade to {sym} (Score {score}/10)",
                            current_time,
                            held_positions_map,
                            held_symbols,
                            sold_today_symbols,
                            industry_counts,
                            sector_counts,
                        )
                        audit_records = [r for r in audit_records if r["symbol"] != inc_sym]
                        open_orders = wait_for_sell_settlement({inc_sym})
                        open_buy_order_symbols = {
                            to_alpaca_symbol(o.symbol) for o in open_orders if o.side == OrderSide.BUY
                        }
                        available_budget = get_margin_budget(open_orders=open_orders)

                        if estimated_cost > available_budget and qty > 1:
                            max_affordable_qty = int(available_budget // entry_limit)
                            if max_affordable_qty >= 1:
                                qty = max_affordable_qty
                                estimated_cost = entry_limit * qty

                        if estimated_cost > available_budget:
                            print(
                                f"  [SKIP] {sym}: Post-swap budget (${available_budget:.2f}) below required ${estimated_cost:.2f}."
                            )
                            continue

                    order = LimitOrderRequest(
                        symbol=sym,
                        qty=qty,
                        side=OrderSide.BUY,
                        limit_price=entry_limit,
                        time_in_force=TimeInForce.GTC,
                        order_class=OrderClass.BRACKET,
                        take_profit=TakeProfitRequest(limit_price=tp),
                        stop_loss=StopLossRequest(stop_price=sl),
                    )

                    alpaca_client.submit_order(order_data=order)
                    buy_label = "BUY ADD-ON GTC" if is_addon else "BUY GTC"
                    print(
                        f"  [{buy_label}] {sym} (Score {score}/10 | {qty} shares @ limit ${entry_limit:.2f}, live ~${price:.2f}) [TP: {tp} | SL: {sl}]"
                    )

                    held_symbols.add(sym)
                    open_buy_order_symbols.add(sym)
                    bought_today_symbols.add(sym)
                    recent_buy_symbols.add(sym)
                    if not is_addon:
                        industry_counts[ind] = industry_counts.get(ind, 0) + 1
                        sector_counts[sec] = sector_counts.get(sec, 0) + 1
                    available_budget -= estimated_cost

                    note_prefix = "Add-on tranche | " if is_addon else ""
                    log_trade(
                        current_time,
                        sym,
                        "BUY_SUBMITTED",
                        str(qty),
                        f"{entry_limit:.2f}",
                        f"{score}/10",
                        f"{note_prefix}GTC Bracket submitted. Live: {price:.2f}, Limit: {entry_limit}, TP: {tp}, SL: {sl}",
                    )
                except Exception as e:
                    print(f"  [ERROR] Buying {sym}: {e}")
                    log_trade(current_time, sym, "BUY_ERROR", "0", "N/A", f"{score}/10", str(e)[:200])

        print("Execution finished.")
    finally:
        release_script_lock(lock_fh, LOCK_FILENAME)


if __name__ == "__main__":
    main()
