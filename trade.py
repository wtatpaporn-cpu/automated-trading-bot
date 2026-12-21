from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import csv
import io
import os
import random
import sys
import time

from alpaca.data.enums import DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockLatestQuoteRequest, StockLatestTradeRequest
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderClass, OrderSide, QueryOrderStatus, TimeInForce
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

# Portfolio & Risk Controls
MAX_STOCKS_PER_INDUSTRY = 4
TARGET_ALLOCATION = 1000.0
MAX_ALLOCATION_MULTIPLIER = 1.5   # Cap max single-position cost at 1.5x target ($1500.00)
TAKE_PROFIT_PCT = 0.25
STOP_LOSS_PCT = 0.15
ENTRY_LIMIT_SLIPPAGE_PCT = 0.005  # +0.5% marketable limit buffer to keep bracket legs aligned
MAX_QUOTE_SPREAD_PCT = 0.02       # Ignore wide/stale quotes with >2% bid-ask spread
MAX_LIVE_PRICE_DRIFT_PCT = 0.10   # Reject live quotes >10% away from reference price

# Conviction Upgrade Controls (when an industry is already at MAX_STOCKS_PER_INDUSTRY)
ENABLE_INDUSTRY_UPGRADES = True
UPGRADE_MIN_SCORE = 9
UPGRADE_RANK_MARGIN = 0.10        # Newcomer quant_rank must beat weakest incumbent by +0.10

# Margin Guardrails (set MAX_LEVERAGE = 1.25 to 1.5 when ready to use margin)
MAX_LEVERAGE = 1.5                # 1.00 = cash-only; 1.5 = max 1.5x equity exposure
MIN_REGT_BP_PCT = 0.25            # Keep >= 25% of equity as unused Reg-T buying power
MIN_EQUITY_FOR_MARGIN = 2500.0    # Safety floor below which margin turns off

# Screening & AI Controls
BUY_MAX_FORWARD_PE = 90.0
BUY_MIN_ROE = 0.08
BUY_MIN_REV_GROWTH = 0.04         # 4% floor lets mature compounders (AAPL, MSFT, COST) pass
CYCLICAL_MIN_FCF_MARGIN = 8.0     # Allows Energy/Materials with >=0% rev growth & >=8% FCF margin
BUY_MAX_DIST_HIGH = 0.50
SELL_MIN_REV_GROWTH = 0.02        # Exit only if growth stalls near zero/negative
MAX_CANDIDATES_FOR_AI = 33        # Cap batch size so Gemini's holistic ranking stays sharp
MIN_CONVICTION_SCORE = 7
INFO_FETCH_WORKERS = 5

# Active free-tier models supporting 1M context, Thinking, and Structured Outputs
GEMINI_MODELS = [
    "gemini-4-hydrogen",
    "gemini-helium",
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

# Drop secondary share classes to avoid double-allocating to the same company
DUAL_CLASS_DROP = {"GOOG", "FOX", "NWSA", "UA", "BRK.A"}


# ==========================================
# 2. SCHEMAS, HELPERS & LOGGING
# ==========================================
class CandidateEvaluation(BaseModel):
    symbol: str = Field(description="Exact ticker symbol from the candidate list")
    conviction_score: int = Field(
        ge=1,
        le=10,
        description="1 to 10 score based on moat, FCF/balance sheet, growth durability, news catalysts, valuation, and technical extension",
    )
    pass_stock: bool = Field(
        description="True only if conviction_score >= threshold, no unresolved news/earnings red flags exist, and it fits the portfolio"
    )
    news_impact: str = Field(
        description="1 sentence on whether recent headlines or upcoming earnings show a catalyst, red flag, or routine noise"
    )
    bull_case: str = Field(
        description="1 sentence on specific competitive advantage, FCF quality, or growth driver"
    )
    bear_case: str = Field(
        description="1 sentence on main valuation, balance sheet, overextension, or execution risk"
    )


class PortfolioJudgment(BaseModel):
    portfolio_summary: str = Field(
        description="2 sentences summarizing relative quality across the cohort, sector concentration, and top selections"
    )
    evaluations: list[CandidateEvaluation] = Field(
        description="Evaluation for every candidate provided in the prompt"
    )


def safe_float(data: dict, key: str, default: float | None = None) -> float | None:
    val = data.get(key)
    if isinstance(val, (int, float)) and pd.notna(val):
        return float(val)
    return default


def fmt_metric(val: float | None, suffix: str = "", decimals: int = 1) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"{val:.{decimals}f}{suffix}"


def to_yf_symbol(symbol: str) -> str:
    return symbol.strip().upper().replace(".", "-")


def to_alpaca_symbol(symbol: str) -> str:
    return symbol.strip().upper().replace("-", ".")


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
    return (
        rev
        + min(roe, 0.35)
        + (max(min(fcf_margin, 40.0), -20.0) / 100.0 if fcf_margin is not None else 0.0)
        - (min(max(debt_to_equity, 0.0), 300.0) / 1000.0 if debt_to_equity is not None else 0.0)
        - peg_penalty
    )


def log_csv(filepath: str, headers: list[str], row: list) -> None:
    if os.path.isfile(filepath):
        try:
            with open(filepath, mode="r", newline="", encoding="utf-8") as f:
                existing_header = next(csv.reader(f), None)
            if existing_header is not None and len(existing_header) != len(headers):
                base, ext = os.path.splitext(filepath)
                backup_path = f"{base}.legacy_{datetime.now().strftime('%Y%m%d_%H%M%S')}{ext}"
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


def load_today_trade_symbols(today: str) -> tuple[set[str], set[str]]:
    bought_today: set[str] = set()
    sold_today: set[str] = set()
    if not os.path.isfile(TRADE_LOG_FILENAME):
        return bought_today, sold_today
    try:
        with open(TRADE_LOG_FILENAME, mode="r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                ts = str(row.get("Timestamp", ""))
                if not ts.startswith(today):
                    continue
                sym = to_alpaca_symbol(row.get("Ticker", ""))
                action = str(row.get("Action", "")).strip().upper()
                if not sym or sym == "SYSTEM":
                    continue
                if action == "BUY":
                    bought_today.add(sym)
                elif action == "SELL":
                    sold_today.add(sym)
    except Exception as e:
        print(f"  [WARN] Could not read today's trade history: {e}")
    return bought_today, sold_today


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


def prefetch_history(alpaca_symbols: list[str], period: str = "6mo") -> None:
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
                _yf_hist_cache[yf_sym] = extract_ticker_history(batch_df, yf_sym, multi)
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
            time.sleep(0.5)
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
                _yf_info_cache[yf_sym] = (ticker_obj, info)
            except Exception as e:
                sym = futures[future]
                print(f"  [WARN] Info prefetch failed for {sym}: {e}")


def get_stock_info(alpaca_symbol: str) -> tuple[yf.Ticker, dict]:
    yf_sym = to_yf_symbol(alpaca_symbol)
    if yf_sym not in _yf_info_cache:
        _, ticker_obj, info = _fetch_single_info(alpaca_symbol)
        _yf_info_cache[yf_sym] = (ticker_obj, info)
    return _yf_info_cache[yf_sym]


def get_stock_history(alpaca_symbol: str, period: str = "6mo") -> pd.DataFrame:
    yf_sym = to_yf_symbol(alpaca_symbol)
    if yf_sym not in _yf_hist_cache:
        ticker_obj = _yf_info_cache[yf_sym][0] if yf_sym in _yf_info_cache else yf.Ticker(yf_sym)
        hist = ticker_obj.history(period=period, auto_adjust=True)
        _yf_hist_cache[yf_sym] = hist.dropna(subset=["Close"]) if not hist.empty else pd.DataFrame()
    return _yf_hist_cache[yf_sym]


def get_recent_headlines(stock: yf.Ticker, limit: int = 5) -> str:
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
            pub_date = datetime.fromtimestamp(content["providerPublishTime"]).strftime("%Y-%m-%d")

        summary = (content.get("summary") or "").strip()
        summary_snippet = f" — {summary[:140]}..." if summary else ""
        date_prefix = f"[{pub_date}] " if pub_date else ""
        lines.append(f"- {date_prefix}{title}{summary_snippet}")

    return "\n".join(lines) if lines else "No recent news available."


def get_live_price(alpaca_symbol: str, ref_price: float | None = None) -> float | None:
    # Prefer tight live ask quote; fall back to latest trade if spread is wide or stale
    for feed in (None, DataFeed.IEX):
        try:
            req = (
                StockLatestQuoteRequest(symbol_or_symbols=alpaca_symbol)
                if feed is None
                else StockLatestQuoteRequest(symbol_or_symbols=alpaca_symbol, feed=feed)
            )
            quotes = data_client.get_stock_latest_quote(req)
            quote = quotes.get(alpaca_symbol)
            if quote is not None:
                ask_val = getattr(quote, "ask_price", None)
                bid_val = getattr(quote, "bid_price", None)
                if ask_val is None and isinstance(quote, dict):
                    ask_val = quote.get("ap")
                    bid_val = quote.get("bp")
                ask = float(ask_val) if ask_val else 0.0
                bid = float(bid_val) if bid_val else 0.0
                if ask > 0 and bid > 0 and ((ask - bid) / ask) <= MAX_QUOTE_SPREAD_PCT:
                    if ref_price is None or abs(ask - ref_price) / ref_price <= MAX_LIVE_PRICE_DRIFT_PCT:
                        return ask
        except Exception:
            continue

    for feed in (None, DataFeed.IEX):
        try:
            req = (
                StockLatestTradeRequest(symbol_or_symbols=alpaca_symbol)
                if feed is None
                else StockLatestTradeRequest(symbol_or_symbols=alpaca_symbol, feed=feed)
            )
            trades = data_client.get_stock_latest_trade(req)
            trade = trades.get(alpaca_symbol)
            if trade is not None:
                price_val = getattr(trade, "price", None)
                if price_val is None and isinstance(trade, dict):
                    price_val = trade.get("p")
                price = float(price_val) if price_val else 0.0
                if price > 0:
                    if ref_price is None or abs(price - ref_price) / ref_price <= MAX_LIVE_PRICE_DRIFT_PCT:
                        return price
        except Exception:
            continue

    return None


def get_margin_budget(open_orders: list | None = None) -> float:
    account = alpaca_client.get_account()
    if open_orders is None:
        open_orders = alpaca_client.get_orders(
            filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500)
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

    # Cash does not pre-deduct open buy orders, so subtract pending_buy_reserve
    if MAX_LEVERAGE <= 1.0 or equity < MIN_EQUITY_FOR_MARGIN:
        return max(0.0, cash - pending_buy_reserve)

    # long_mv only counts filled positions, whereas regt_bp already deducts open buy orders
    max_exposure = equity * MAX_LEVERAGE
    leverage_room = max_exposure - long_mv - pending_buy_reserve
    bp_floor = equity * MIN_REGT_BP_PCT
    usable_regt_bp = regt_bp - bp_floor

    return max(0.0, min(leverage_room, usable_regt_bp))


# ==========================================
# 3. LOAD WATCHLIST & CHECK MARKET CLOCK
# ==========================================
def load_watchlist() -> list[str]:
    if os.path.isfile(WATCHLIST_FILE):
        try:
            with open(WATCHLIST_FILE, "r", encoding="utf-8", errors="ignore") as f:
                lines = f.readlines()

            header_idx = None
            ticker_col = None
            for i, line in enumerate(lines):
                cols = [col.strip().strip('"') for col in line.split(",")]
                col_match = next((c for c in cols if c in ("Ticker", "Symbol")), None)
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


current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
today_str = current_time[:10]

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
    sys.exit(0)

watchlist = load_watchlist()
bought_today_symbols, sold_today_symbols = load_today_trade_symbols(today_str)


# ==========================================
# 4. PORTFOLIO AUDIT & REBALANCING
# ==========================================
positions = alpaca_client.get_all_positions()
open_orders = alpaca_client.get_orders(
    filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500)
)

held_positions_map = {to_alpaca_symbol(p.symbol): p for p in positions}
held_symbols = set(held_positions_map.keys())
open_order_symbols = {to_alpaca_symbol(o.symbol) for o in open_orders}

print("Downloading 6-month price history for watchlist and held positions...")
prefetch_history(list(dict.fromkeys(watchlist + list(held_symbols))), period="6mo")

# Prefetch Yahoo info for held positions + watchlist stocks above their 50-day SMA
above_sma_watchlist: list[str] = []
for symbol in watchlist:
    if symbol in held_symbols or symbol in open_order_symbols or symbol in sold_today_symbols:
        continue
    df_h = get_stock_history(symbol, period="6mo")
    if not df_h.empty and len(df_h) >= 50:
        px = float(df_h["Close"].iloc[-1])
        sma50 = float(df_h["Close"].rolling(50).mean().iloc[-1])
        if px > 0 and px > sma50:
            above_sma_watchlist.append(symbol)

info_targets = list(dict.fromkeys(list(held_symbols) + above_sma_watchlist))
print(f"Fetching fundamentals in parallel for {len(info_targets)} held/uptrending symbols...")
prefetch_info(info_targets, max_workers=INFO_FETCH_WORKERS)

industry_counts: dict[str, int] = {}
audit_records: list[dict] = []

for sym, p in held_positions_map.items():
    try:
        _, info = get_stock_info(sym)
        df_p = get_stock_history(sym, period="6mo")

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

        if not df_p.empty and len(df_p) >= 50:
            uptrend = float(df_p["Close"].iloc[-1]) > float(df_p["Close"].rolling(50).mean().iloc[-1])
        else:
            print(f"  [WARN] Insufficient history (<50 bars) for held position {sym}; skipping trend sell check.")
            uptrend = True

        rev_ok = True if rev is None else (rev >= SELL_MIN_REV_GROWTH)
        if rev is None:
            print(f"  [WARN] Missing revenueGrowth for held position {sym}; skipping growth sell check.")

        audit_records.append(
            {
                "symbol": sym,
                "industry": ind,
                "rev": rev,
                "rev_ok": rev_ok,
                "uptrend": uptrend,
                "quant_rank": q_rank,
                "market_value": float(p.market_value),
                "avg_entry": float(p.avg_entry_price),
                "current_price": float(p.current_price),
                "qty": float(p.qty),
            }
        )
        industry_counts[ind] = industry_counts.get(ind, 0) + 1
    except Exception as e:
        print(f"  [ERROR] Gathering audit data for {sym}: {e}")
        industry_counts["Unknown"] = industry_counts.get("Unknown", 0) + 1


def ensure_protective_stop(
    sym: str,
    pos_qty: float,
    ref_price: float,
    current_open: list | None = None,
) -> None:
    if pos_qty <= 0 or ref_price <= 0:
        return
    if current_open is None:
        current_open = alpaca_client.get_orders(
            filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500)
        )
    has_sell_order = any(
        to_alpaca_symbol(o.symbol) == sym and o.side == OrderSide.SELL for o in current_open
    )
    if has_sell_order:
        return

    sl = round(ref_price * (1 - STOP_LOSS_PCT), 2)
    if sl <= 0 or sl >= ref_price:
        return

    tif = TimeInForce.GTC if float(pos_qty).is_integer() else TimeInForce.DAY
    qty_arg = int(pos_qty) if float(pos_qty).is_integer() else pos_qty
    stop_order = StopOrderRequest(
        symbol=sym,
        qty=qty_arg,
        side=OrderSide.SELL,
        time_in_force=tif,
        stop_price=sl,
    )
    alpaca_client.submit_order(order_data=stop_order)
    print(f"  [STOP_RESTORED] {sym}: Submitted protective stop-loss @ ${sl:.2f} ({tif.value})")
    log_trade(current_time, sym, "STOP_RESTORED", str(qty_arg), f"{ref_price:.2f}", "N/A", f"Protective SL @ {sl:.2f}")


def close_held_position(sym: str, ind: str, reason: str) -> None:
    print(f"  [SELL] {sym} ({reason})")
    current_open = alpaca_client.get_orders(
        filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500)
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
            filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500)
        )
        if not any(to_alpaca_symbol(o.symbol) == sym for o in check_open):
            cleared = True
            break
        time.sleep(0.5)

    if not cleared:
        raise RuntimeError(f"Open orders for {sym} did not cancel in time; skipping close_position.")

    try:
        alpaca_client.close_position(sym)
    except Exception:
        # Never leave a position naked if close_position fails after bracket cancellation
        pos = held_positions_map.get(sym)
        if pos is not None:
            try:
                ensure_protective_stop(sym, float(pos.qty), float(pos.current_price))
            except Exception as stop_err:
                print(f"  [WARN] Failed to restore protective stop for {sym}: {stop_err}")
        raise

    log_trade(current_time, sym, "SELL", "ALL", "MKT", "N/A", reason)
    held_symbols.discard(sym)
    held_positions_map.pop(sym, None)
    sold_today_symbols.add(sym)
    if ind in industry_counts:
        industry_counts[ind] = max(0, industry_counts[ind] - 1)


def wait_for_sell_settlement(symbols: set[str]) -> list:
    latest_orders: list = []
    for _ in range(12):
        time.sleep(1.0)
        latest_orders = alpaca_client.get_orders(
            filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500)
        )
        if not any(o.side == OrderSide.SELL and to_alpaca_symbol(o.symbol) in symbols for o in latest_orders):
            break
    return latest_orders


sold_any = False
if not clock.is_open:
    print(f"Market is currently closed (next open: {clock.next_open}). Skipping portfolio sells/rebalancing.")
else:
    remaining_records = []
    for rec in audit_records:
        if not (rec["rev_ok"] and rec["uptrend"]):
            try:
                reason = "Revenue growth audit fail" if not rec["rev_ok"] else "Below 50-day SMA trend fail"
                close_held_position(rec["symbol"], rec["industry"], reason)
                sold_any = True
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
            recs_sorted = sorted(
                recs,
                key=lambda r: r["rev"] if r["rev"] is not None else float("inf"),
            )
            excess_count = len(recs_sorted) - MAX_STOCKS_PER_INDUSTRY
            for rec in recs_sorted[:excess_count]:
                try:
                    close_held_position(rec["symbol"], ind, f"Industry cap exceeded ({ind})")
                    sold_any = True
                except Exception as e:
                    print(f"  [ERROR] Trimming {rec['symbol']}: {e}")
                    log_trade(current_time, rec["symbol"], "SELL_ERROR", "ALL", "MKT", "N/A", str(e)[:200])

    # Audit remaining held positions for missing stop-loss protection
    if sold_any:
        open_orders = wait_for_sell_settlement(sold_today_symbols)
        open_order_symbols = {to_alpaca_symbol(o.symbol) for o in open_orders}

    for sym in list(held_symbols):
        pos = held_positions_map.get(sym)
        if pos is None:
            continue
        try:
            ensure_protective_stop(
                sym, float(pos.qty), float(pos.current_price), current_open=open_orders
            )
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

for symbol in watchlist:
    if symbol in held_symbols or symbol in open_order_symbols or symbol in sold_today_symbols:
        continue

    try:
        df_hist = get_stock_history(symbol, period="6mo")
        if df_hist.empty or len(df_hist) < 50:
            log_screen(current_time, symbol, "N/A", "N/A", "N/A", "REJECTED", "Insufficient Price History (<50 bars)")
            continue

        price = float(df_hist["Close"].iloc[-1])
        sma50 = float(df_hist["Close"].rolling(50).mean().iloc[-1])

        if price <= 0 or price <= sma50:
            log_screen(current_time, symbol, "N/A", "N/A", "N/A", "REJECTED", "Below 50-Day SMA")
            continue

        # Momentum / overextension metrics (Wilder 14-day RSI)
        ret_20d = (price / float(df_hist["Close"].iloc[-21]) - 1.0) * 100
        pct_above_sma50 = (price / sma50 - 1.0) * 100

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
        pm = safe_float(info, "profitMargins", 0.0)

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
        total_rev = safe_float(info, "totalRevenue")
        fcf_margin = (fcf / total_rev * 100) if (fcf is not None and total_rev and total_rev > 0) else None

        rev_passes = (rev >= BUY_MIN_REV_GROWTH) or (
            sector in {"Energy", "Basic Materials"}
            and rev >= 0.0
            and fcf_margin is not None
            and fcf_margin >= CYCLICAL_MIN_FCF_MARGIN
        )

        if not (
            (0 < pe <= BUY_MAX_FORWARD_PE)
            and (roe >= BUY_MIN_ROE)
            and rev_passes
            and (pm is not None and pm > -0.10)
        ):
            log_screen(
                current_time,
                symbol,
                f"{pe:.2f}",
                f"{roe * 100:.1f}%",
                "N/A",
                "REJECTED",
                "Failed Fundamental Pre-Screen",
            )
            continue

        target_price = safe_float(info, "targetMeanPrice")
        analyst_upside = ((target_price / price - 1.0) * 100) if target_price else None

        earn_ts = info.get("earningsTimestampStart") or info.get("earningsTimestamp")
        if isinstance(earn_ts, (int, float)) and earn_ts >= now_ts:
            earnings_str = datetime.fromtimestamp(earn_ts).strftime("%Y-%m-%d")
        else:
            earnings_str = "Unknown"

        summary = (info.get("longBusinessSummary") or "No summary available.")[:600]
        news_block = get_recent_headlines(stock, limit=4)
        quant_rank = compute_quant_rank(rev, roe, fcf_margin, debt_to_equity, pe)

        pre_screened.append(
            {
                "symbol": symbol,
                "name": info.get("shortName", symbol),
                "sector": sector,
                "industry": industry,
                "price": price,
                "pe": pe,
                "trailing_pe": trailing_pe,
                "roe": roe,
                "rev": rev,
                "pm": pm,
                "debt_to_equity": debt_to_equity,
                "fcf_margin": fcf_margin,
                "analyst_upside": analyst_upside,
                "earnings_date": earnings_str,
                "dist_from_high": dist_from_high,
                "ret_20d": ret_20d,
                "pct_above_sma50": pct_above_sma50,
                "rsi_14": rsi_14,
                "quant_rank": quant_rank,
                "summary": summary,
                "news": news_block,
            }
        )
        time.sleep(0.15)
    except Exception as e:
        print(f"  [ERROR] Pre-screening {symbol}: {e}")
        log_screen(current_time, symbol, "N/A", "N/A", "N/A", "ERROR", str(e)[:200])

# Keep top N survivors so the holistic Gemini prompt stays sharp
pre_screened.sort(key=lambda c: c["quant_rank"], reverse=True)
if len(pre_screened) > MAX_CANDIDATES_FOR_AI:
    print(f"Pre-screen yielded {len(pre_screened)} survivors; passing top {MAX_CANDIDATES_FOR_AI} to Gemini.")
    pre_screened = pre_screened[:MAX_CANDIDATES_FOR_AI]
else:
    print(f"Quantitative/technical pre-screen complete: {len(pre_screened)} survivors.")


# ==========================================
# 6. HOLISTIC AI EVALUATION (MULTI-MODEL FALLBACK)
# ==========================================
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


def call_gemini_with_fallback(prompt: str, system_instruction: str) -> PortfolioJudgment | None:
    thinking_high = types.ThinkingLevel.HIGH if hasattr(types, "ThinkingLevel") else "HIGH"
    thinking_med = types.ThinkingLevel.MEDIUM if hasattr(types, "ThinkingLevel") else "MEDIUM"

    # Try each active model up to 2 times on HIGH thinking, then fall back to MEDIUM on fastest backups
    for model_name in GEMINI_MODELS:
        for attempt in range(2):
            try:
                resp = ai_client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        response_mime_type="application/json",
                        response_schema=PortfolioJudgment,
                        thinking_config=types.ThinkingConfig(thinking_level=thinking_high),
                    ),
                )
                if not resp.text and not resp.parsed:
                    raise ValueError("Empty response from Gemini.")
                print(f"  [INFO] Gemini evaluation completed with {model_name} (HIGH thinking).")
                return resp.parsed or PortfolioJudgment.model_validate_json(resp.text)
            except Exception as e:
                code = getattr(e, "code", None) or getattr(e, "status_code", None)
                msg = str(e).lower()
                if code == 404 or "not_found" in msg or "not found" in msg:
                    print(f"  [INFO] {model_name} unavailable for this key; skipping to next fallback.")
                    break
                if code in (400, 401, 403):
                    print(f"  [ERROR] Non-retryable Gemini error on {model_name}: {e}")
                    return None
                if not _is_transient_gemini_error(e):
                    print(f"  [WARN] Unexpected error on {model_name} ({e}); trying fallback...")
                    break
                wait_sec = (2.0 * (attempt + 1)) + random.uniform(1.0, 3.5)
                print(f"  [WARN] {model_name} high demand/timeout ({e}); retrying in {wait_sec:.1f}s...")
                time.sleep(wait_sec)

    for model_name in ("gemini-4-hydrogen", "gemini-3.5-flash-lite"):
        try:
            resp = ai_client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    response_mime_type="application/json",
                    response_schema=PortfolioJudgment,
                    thinking_config=types.ThinkingConfig(thinking_level=thinking_med),
                ),
            )
            if resp.text or resp.parsed:
                print(f"  [INFO] Gemini evaluation completed with {model_name} (MEDIUM thinking fallback).")
                return resp.parsed or PortfolioJudgment.model_validate_json(resp.text)
        except Exception as e:
            print(f"  [WARN] Fallback {model_name} (MEDIUM) failed: {e}")

    return None


qualified_candidates: list[dict] = []

if not pre_screened:
    print("No candidates passed the quantitative/technical pre-screen. Skipping Gemini evaluation.")
else:
    SYSTEM_INSTRUCTION = (
        "You are a skeptical institutional portfolio manager evaluating a screened cohort of equities "
        "holistically. Never use generic filler phrases such as 'high-conviction', 'industry leader', "
        "or 'strong fundamentals'. Compare candidates against each other and against the existing "
        "portfolio. Penalize debt-inflated ROE, negative/weak FCF margins, overextended RSI (>75) or "
        "parabolic short-term runs, and imminent earnings dates (within ~7 days) that create gap risk."
    )

    holdings_summary = ", ".join(sorted(held_symbols)) if held_symbols else "None (100% cash)"
    industry_summary = (
        ", ".join(f"{k}: {v}" for k, v in sorted(industry_counts.items()) if v > 0)
        or "None"
    )
    approx_slots = int(available_budget // TARGET_ALLOCATION)

    candidate_blocks = []
    for c in pre_screened:
        candidate_blocks.append(
            f"""### {c['name']} ({c['symbol']})
- Sector / Industry: {c['sector']} / {c['industry']}
- Price: ${c['price']:.2f} | Dist from 52w High: {c['dist_from_high'] * 100:.1f}% | Next Earnings: {c['earnings_date']}
- Technicals: 20d Return: {c['ret_20d']:+.1f}% | Above 50-SMA: {c['pct_above_sma50']:+.1f}% | 14d RSI: {c['rsi_14']:.1f}
- Valuation & Quality: Forward P/E: {c['pe']:.1f} | Trailing P/E: {fmt_metric(c['trailing_pe'])} | ROE: {c['roe'] * 100:.1f}% | Rev Growth: {c['rev'] * 100:.1f}%
- Margins & Balance Sheet: Profit Margin: {c['pm'] * 100:.1f}% | FCF Margin: {fmt_metric(c['fcf_margin'], '%')} | Debt/Equity: {fmt_metric(c['debt_to_equity'], '%')} | Analyst Target Upside: {fmt_metric(c['analyst_upside'], '%')}
- Business Overview: {c['summary']}
- Recent Headlines:
{c['news']}"""
        )

    holistic_prompt = f"""
Evaluate this entire cohort of {len(pre_screened)} pre-screened stocks as of {today_str} and judge them holistically.

Portfolio Context:
- Currently Held Symbols: {holdings_summary}
- Current Industry Counts (Max {MAX_STOCKS_PER_INDUSTRY} per industry): {industry_summary}
- Available Budget: ${available_budget:.2f} (~{approx_slots} new ${TARGET_ALLOCATION:.0f} slots available)

Instructions:
1. Evaluate EVERY candidate in the list below and compare them relative to each other (valuation vs. FCF/balance-sheet quality, moat durability, technical extension, and sector diversification).
2. Check headlines and Next Earnings dates for material red flags (guidance cuts, legal/accounting probes, executive departures, dilution, demand slowdowns, or imminent binary earnings gap risk).
3. Reject a stock (`pass_stock=False`) if recent news shows an unresolved material red flag, if it is dangerously overextended short-term, or if stronger peers in the cohort outclass it. If an industry is already at the cap of {MAX_STOCKS_PER_INDUSTRY}, do NOT auto-reject a standout candidate solely for industry count—still score it honestly (`1–10`) if its quality, growth, and momentum clearly beat weaker peers.
4. Only set `pass_stock=True` if `conviction_score >= {MIN_CONVICTION_SCORE}`.

Candidates:
{chr(10).join(candidate_blocks)}
""".strip()

    judgment = call_gemini_with_fallback(holistic_prompt, SYSTEM_INSTRUCTION)

    if judgment is None:
        print("  [ERROR] Holistic Gemini evaluation failed across all fallback models.")
        log_screen(current_time, "BATCH_AI", "N/A", "N/A", "N/A", "ERROR", "Gemini batch call failed across fallbacks")
    else:
        print(f"\nGemini Portfolio View: {judgment.portfolio_summary}\n")
        candidates_by_sym = {c["symbol"]: c for c in pre_screened}
        seen_evals: set[str] = set()

        for ev in judgment.evaluations:
            sym = to_alpaca_symbol(ev.symbol)
            if sym not in candidates_by_sym or sym in seen_evals:
                continue
            seen_evals.add(sym)

            cand = candidates_by_sym[sym]
            score = ev.conviction_score
            passed = ev.pass_stock and score >= MIN_CONVICTION_SCORE
            notes = f"News: {ev.news_impact} | Bull: {ev.bull_case} | Bear: {ev.bear_case}"

            if passed:
                qualified_candidates.append(
                    {
                        "symbol": sym,
                        "score": score,
                        "quant_rank": cand["quant_rank"],
                        "industry": cand["industry"],
                        "price": cand["price"],
                        "pe": cand["pe"],
                        "roe": cand["roe"],
                        "notes": notes,
                    }
                )
                print(f"  [PASS] {sym} (Score {score}/10) | {ev.bull_case}")
                log_screen(
                    current_time,
                    sym,
                    f"{cand['pe']:.2f}",
                    f"{cand['roe'] * 100:.1f}%",
                    f"{score}/10",
                    "AI_PASS",
                    notes,
                )
            else:
                print(f"  [REJECT] {sym} (Score {score}/10) | {ev.bear_case}")
                log_screen(
                    current_time,
                    sym,
                    f"{cand['pe']:.2f}",
                    f"{cand['roe'] * 100:.1f}%",
                    f"{score}/10",
                    "AI_REJECT",
                    notes,
                )

        missing_from_ai = set(candidates_by_sym) - seen_evals
        if missing_from_ai:
            print(f"  [WARN] Gemini omitted {len(missing_from_ai)} candidate(s): {', '.join(sorted(missing_from_ai))}")

qualified_candidates.sort(key=lambda item: (item["score"], item["quant_rank"]), reverse=True)
print(f"Screening complete: {len(qualified_candidates)} approved (ranked by conviction & quant rank).")


# ==========================================
# 7. EXECUTE ORDERS (MARKETABLE LIMIT + GTC BRACKETS)
# ==========================================
def find_upgrade_incumbent(ind: str, cand_rank: float) -> dict | None:
    eligible = [
        r
        for r in audit_records
        if r["industry"] == ind
        and r["symbol"] in held_symbols
        and r["symbol"] not in bought_today_symbols
        and r["quant_rank"] is not None
    ]
    if not eligible:
        return None
    weakest = min(eligible, key=lambda r: r["quant_rank"])
    if cand_rank > weakest["quant_rank"] + UPGRADE_RANK_MARGIN:
        return weakest
    return None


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
        ind = candidate["industry"]
        score = candidate["score"]
        cand_rank = candidate["quant_rank"]
        ref_price = candidate["price"]

        if sym in held_symbols or sym in open_order_symbols or sym in sold_today_symbols:
            print(f"  [SKIP] {sym}: Already held, has an open order, or sold today.")
            continue

        at_industry_cap = ind != "Unknown" and industry_counts.get(ind, 0) >= MAX_STOCKS_PER_INDUSTRY
        upgrade_incumbent: dict | None = None

        if at_industry_cap:
            if ENABLE_INDUSTRY_UPGRADES and score >= UPGRADE_MIN_SCORE:
                upgrade_incumbent = find_upgrade_incumbent(ind, cand_rank)
            if upgrade_incumbent is None:
                print(f"  [SKIP] {sym}: Industry cap ({MAX_STOCKS_PER_INDUSTRY}) reached for {ind}.")
                continue

        if upgrade_incumbent is None and available_budget < TARGET_ALLOCATION:
            print(
                f"  [SKIP] {sym}: Remaining budget (${available_budget:.2f}) is below target allocation (${TARGET_ALLOCATION:.2f})."
            )
            continue

        try:
            price = get_live_price(sym, ref_price=ref_price)
            if price is None or price <= 0:
                print(f"  [SKIP] {sym}: Could not retrieve valid live Alpaca quote/trade.")
                continue

            entry_limit = round(price * (1 + ENTRY_LIMIT_SLIPPAGE_PCT), 2)
            if entry_limit > max_allowed_cost:
                print(
                    f"  [SKIP] {sym}: Entry limit (${entry_limit:.2f}) exceeds max per-position cap (${max_allowed_cost:.2f}) for integer bracket orders."
                )
                continue

            qty = max(1, int(round(TARGET_ALLOCATION / price)))
            if entry_limit * qty > max_allowed_cost:
                qty = max(1, int(TARGET_ALLOCATION // entry_limit))
            estimated_cost = entry_limit * qty

            if estimated_cost > max_allowed_cost:
                print(
                    f"  [SKIP] {sym}: Position cost (${estimated_cost:.2f}) exceeds max per-position cap (${max_allowed_cost:.2f})."
                )
                continue

            projected_budget = available_budget + (
                upgrade_incumbent["market_value"] if upgrade_incumbent else 0.0
            )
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
                print(
                    f"  [UPGRADE] Rotating {inc_sym} (rank {upgrade_incumbent['quant_rank']:.2f}) -> {sym} (Score {score}/10, rank {cand_rank:.2f}) in {ind}"
                )
                close_held_position(inc_sym, ind, f"Conviction upgrade to {sym} (Score {score}/10)")
                audit_records = [r for r in audit_records if r["symbol"] != inc_sym]
                open_orders = wait_for_sell_settlement({inc_sym})
                open_order_symbols = {to_alpaca_symbol(o.symbol) for o in open_orders}
                available_budget = get_margin_budget(open_orders=open_orders)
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
            print(
                f"  [BUY GTC] {sym} (Score {score}/10 | {qty} shares @ limit ${entry_limit:.2f}, live ~${price:.2f}) [TP: {tp} | SL: {sl}]"
            )

            held_symbols.add(sym)
            bought_today_symbols.add(sym)
            industry_counts[ind] = industry_counts.get(ind, 0) + 1
            available_budget -= estimated_cost
            log_trade(
                current_time,
                sym,
                "BUY",
                str(qty),
                f"{entry_limit:.2f}",
                f"{score}/10",
                f"GTC Bracket submitted. Limit: {entry_limit}, TP: {tp}, SL: {sl}",
            )
        except Exception as e:
            print(f"  [ERROR] Buying {sym}: {e}")
            log_trade(current_time, sym, "BUY_ERROR", "0", "N/A", f"{score}/10", str(e)[:200])

print("Execution finished.")
