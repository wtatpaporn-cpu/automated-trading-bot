from datetime import datetime
import csv
import io
import os
import sys
import time

from alpaca.data.enums import DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockLatestTradeRequest
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderClass, OrderSide, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import (
    GetOrdersRequest,
    MarketOrderRequest,
    StopLossRequest,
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

MAX_STOCKS_PER_INDUSTRY = 3
TARGET_ALLOCATION = 1000.0
MAX_ALLOCATION_MULTIPLIER = 1.25  # Skip stocks > $1250/share since brackets require integer qty
TAKE_PROFIT_PCT = 0.25
STOP_LOSS_PCT = 0.15

BUY_MAX_FORWARD_PE = 90.0
BUY_MIN_ROE = 0.08
BUY_MIN_REV_GROWTH = 0.12
BUY_MAX_DIST_HIGH = 0.50
SELL_MIN_REV_GROWTH = 0.05
MIN_CONVICTION_SCORE = 8

# Now that Gemini is called once holistically, you can also upgrade to "gemini-3.6-flash" if desired
GEMINI_MODEL = "gemini-3.8-flash"

ai_client = genai.Client(api_key=GEMINI_API_KEY)
alpaca_client = TradingClient(ALPACA_API_KEY, ALPACA_SECRET_KEY, paper=ALPACA_PAPER)
data_client = StockHistoricalDataClient(ALPACA_API_KEY, ALPACA_SECRET_KEY)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SCREEN_LOG_FILENAME = os.path.join(SCRIPT_DIR, "screen_log.csv")
TRADE_LOG_FILENAME = os.path.join(SCRIPT_DIR, "trade_log.csv")
WATCHLIST_FILENAME = os.path.join(SCRIPT_DIR, "watchlist.csv")


# ==========================================
# 2. SCHEMAS, HELPERS & LOGGING
# ==========================================
class CandidateEvaluation(BaseModel):
    symbol: str = Field(description="Exact ticker symbol from the candidate list")
    conviction_score: int = Field(
        ge=1,
        le=10,
        description="1 to 10 score based on moat, growth durability, news catalysts, valuation, and portfolio fit",
    )
    pass_stock: bool = Field(
        description="True only if conviction_score >= threshold, no unresolved news red flags exist, and it fits the portfolio"
    )
    news_impact: str = Field(
        description="1 sentence on whether recent headlines show a catalyst, red flag, or routine noise"
    )
    bull_case: str = Field(
        description="1 sentence on specific competitive advantage or growth driver"
    )
    bear_case: str = Field(
        description="1 sentence on main valuation, competitive, or execution risk"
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


def to_yf_symbol(symbol: str) -> str:
    return symbol.strip().upper().replace(".", "-")


def to_alpaca_symbol(symbol: str) -> str:
    return symbol.strip().upper().replace("-", ".")


def log_csv(filepath: str, headers: list[str], row: list) -> None:
    exists = os.path.isfile(filepath)
    with open(filepath, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(headers)
        writer.writerow(row)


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


# Per-run caches to avoid redundant Yahoo Finance requests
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


def get_stock_info(alpaca_symbol: str) -> tuple[yf.Ticker, dict]:
    yf_sym = to_yf_symbol(alpaca_symbol)
    if yf_sym not in _yf_info_cache:
        ticker_obj = yf.Ticker(yf_sym)
        info = ticker_obj.info or {}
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


def get_live_price(alpaca_symbol: str, fallback_price: float) -> float:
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
                price = getattr(trade, "price", None)
                if price is None and isinstance(trade, dict):
                    price = trade.get("p")
                if price and float(price) > 0:
                    return float(price)
        except Exception:
            continue
    return fallback_price


def get_available_cash() -> float:
    account = alpaca_client.get_account()
    open_orders = alpaca_client.get_orders(
        filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500)
    )

    pending_buy_reserve = 0.0
    for o in open_orders:
        if o.side == OrderSide.BUY:
            if o.notional:
                pending_buy_reserve += float(o.notional)
            elif o.qty and o.limit_price:
                pending_buy_reserve += float(o.qty) * float(o.limit_price)

    raw_cash = float(account.cash)
    buying_power = float(account.buying_power)
    return max(0.0, min(raw_cash - pending_buy_reserve, buying_power))


# ==========================================
# 3. LOAD WATCHLIST & PREFETCH HISTORY
# ==========================================
def load_watchlist(filepath: str) -> list[str]:
    try:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
        header_idx = next(
            i
            for i, line in enumerate(lines)
            if "Symbol" in [col.strip().strip('"') for col in line.split(",")]
        )
        csv_buffer = io.StringIO("".join(lines[header_idx:]))
        df = pd.read_csv(csv_buffer, on_bad_lines="skip")
        df.columns = df.columns.str.strip()

        seen = set()
        tickers = []
        for raw in df["Symbol"].dropna():
            sym = to_alpaca_symbol(str(raw))
            if sym and sym != "SYMBOL" and len(sym) <= 6 and sym not in seen:
                seen.add(sym)
                tickers.append(sym)
        print(f"Watchlist: {len(tickers)} unique tickers loaded.")
        return tickers
    except Exception as e:
        print(f"Watchlist load failed ({e}); using default fallback list.")
        return ["AAPL", "MSFT", "NVDA", "AVGO", "PLTR"]


current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
today_str = current_time[:10]

watchlist = load_watchlist(WATCHLIST_FILENAME)
print("Downloading 6-month price history for watchlist...")
prefetch_history(watchlist, period="6mo")


# ==========================================
# 4. QUANTITATIVE & TECHNICAL PRE-SCREEN
# ==========================================
pre_screened: list[dict] = []

for symbol in watchlist:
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

        # Only fetch Yahoo .info for stocks in a confirmed uptrend
        stock, info = get_stock_info(symbol)

        pe = safe_float(info, "forwardPE")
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

        if not (
            (0 < pe <= BUY_MAX_FORWARD_PE)
            and (roe >= BUY_MIN_ROE)
            and (rev >= BUY_MIN_REV_GROWTH)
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

        sector = info.get("sector") or "Unknown"
        industry = info.get("industry") or "Unknown"
        summary = (info.get("longBusinessSummary") or "No summary available.")[:300]
        news_block = get_recent_headlines(stock, limit=4)

        pre_screened.append(
            {
                "symbol": symbol,
                "name": info.get("shortName", symbol),
                "sector": sector,
                "industry": industry,
                "price": price,
                "pe": pe,
                "roe": roe,
                "rev": rev,
                "pm": pm,
                "dist_from_high": dist_from_high,
                "summary": summary,
                "news": news_block,
            }
        )
        time.sleep(0.15)
    except Exception as e:
        print(f"  [ERROR] Pre-screening {symbol}: {e}")
        log_screen(current_time, symbol, "N/A", "N/A", "N/A", "ERROR", str(e)[:200])

print(f"Quantitative/technical pre-screen complete: {len(pre_screened)} survivors.")


# ==========================================
# 5. PORTFOLIO AUDIT & REBALANCING (MARKET HOURS ONLY)
# ==========================================
clock = alpaca_client.get_clock()
positions = alpaca_client.get_all_positions()
open_orders = alpaca_client.get_orders(
    filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500)
)

held_symbols = {to_alpaca_symbol(p.symbol) for p in positions}
open_order_symbols = {to_alpaca_symbol(o.symbol) for o in open_orders}

held_syms_list = list(held_symbols)
prefetch_history(held_syms_list, period="6mo")

industry_counts: dict[str, int] = {}
audit_records: list[dict] = []

for p in positions:
    sym = to_alpaca_symbol(p.symbol)
    try:
        _, info = get_stock_info(sym)
        df_p = get_stock_history(sym, period="6mo")

        ind = info.get("industry") or "Unknown"
        rev = safe_float(info, "revenueGrowth")  # None means missing data (do NOT force-sell)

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
            }
        )
        industry_counts[ind] = industry_counts.get(ind, 0) + 1
    except Exception as e:
        print(f"  [ERROR] Gathering audit data for {sym}: {e}")
        industry_counts["Unknown"] = industry_counts.get("Unknown", 0) + 1


def close_held_position(sym: str, ind: str, reason: str) -> None:
    print(f"  [SELL] {sym} ({reason})")
    for order in open_orders:
        if to_alpaca_symbol(order.symbol) == sym:
            try:
                alpaca_client.cancel_order_by_id(order.id)
            except Exception as cancel_err:
                # Expected if an OCO sibling leg auto-canceled on Alpaca's backend
                print(f"  [WARN] Cancel order {order.id} for {sym}: {cancel_err}")

    # Poll briefly so Alpaca unlocks shares held by TP/SL exit legs
    for _ in range(10):
        current_open = alpaca_client.get_orders(
            filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500)
        )
        if not any(to_alpaca_symbol(o.symbol) == sym for o in current_open):
            break
        time.sleep(0.5)

    alpaca_client.close_position(sym)
    log_trade(current_time, sym, "SELL", "ALL", "MKT", "N/A", reason)
    held_symbols.discard(sym)
    if ind in industry_counts:
        industry_counts[ind] = max(0, industry_counts[ind] - 1)


sold_any = False
if not clock.is_open:
    print(f"Market is currently closed (next open: {clock.next_open}). Skipping portfolio sells/rebalancing.")
else:
    # Step A: Sell positions failing fundamental growth or 50-day SMA uptrend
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
        else:
            remaining_records.append(rec)

    # Step B: Trim overweight industries starting with lowest revenue growth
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

if sold_any:
    time.sleep(2.5)
    open_orders = alpaca_client.get_orders(
        filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500)
    )
    open_order_symbols = {to_alpaca_symbol(o.symbol) for o in open_orders}

available_cash = get_available_cash()
print(f"Post-audit status: {len(held_symbols)} held positions | Available cash: ${available_cash:.2f}")


# ==========================================
# 6. HOLISTIC AI EVALUATION (SINGLE BATCH CALL)
# ==========================================
qualified_candidates: list[dict] = []

if not pre_screened:
    print("No candidates passed the quantitative/technical pre-screen. Skipping Gemini evaluation.")
else:
    SYSTEM_INSTRUCTION = (
        "You are a skeptical institutional portfolio manager evaluating a screened cohort of equities "
        "holistically. Never use generic filler phrases such as 'high-conviction', 'industry leader', "
        "or 'strong fundamentals'. Compare candidates against each other and against the existing "
        "portfolio, citing concrete business drivers, competitive dynamics, and news catalysts/risks."
    )

    holdings_summary = (
        ", ".join(sorted(held_symbols)) if held_symbols else "None (100% cash)"
    )
    industry_summary = (
        ", ".join(f"{k}: {v}" for k, v in sorted(industry_counts.items()) if v > 0)
        or "None"
    )
    approx_slots = int(available_cash // TARGET_ALLOCATION)

    candidate_blocks = []
    for c in pre_screened:
        candidate_blocks.append(
            f"""### {c['name']} ({c['symbol']})
- Sector / Industry: {c['sector']} / {c['industry']}
- Price: ${c['price']:.2f} | Dist from 52w High: {c['dist_from_high'] * 100:.1f}%
- Forward P/E: {c['pe']:.1f} | ROE: {c['roe'] * 100:.1f}% | Rev Growth: {c['rev'] * 100:.1f}% | Profit Margin: {c['pm'] * 100:.1f}%
- Business Overview: {c['summary']}
- Recent Headlines:
{c['news']}"""
        )

    holistic_prompt = f"""
Evaluate this entire cohort of {len(pre_screened)} pre-screened stocks as of {today_str} and judge them holistically.

Portfolio Context:
- Currently Held Symbols: {holdings_summary}
- Current Industry Counts (Max {MAX_STOCKS_PER_INDUSTRY} per industry): {industry_summary}
- Available Cash: ${available_cash:.2f} (~{approx_slots} new ${TARGET_ALLOCATION:.0f} slots available)

Instructions:
1. Evaluate EVERY candidate in the list below and compare them relative to each other (valuation vs. growth durability, moat quality, and sector/industry diversification).
2. Check headlines for material red flags (guidance cuts, legal/accounting probes, executive departures, dilution, demand slowdowns) or positive catalysts (earnings beats, major contracts, product launches).
3. Reject a stock (`pass_stock=False`) if recent news shows an unresolved material red flag, if it duplicates an already overweight industry, or if stronger peers in the cohort outclass it.
4. Only set `pass_stock=True` if `conviction_score >= {MIN_CONVICTION_SCORE}`.

Candidates:
{chr(10).join(candidate_blocks)}
""".strip()

    judgment: PortfolioJudgment | None = None
    for attempt in range(3):
        try:
            resp = ai_client.models.generate_content(
                model=GEMINI_MODEL,
                contents=holistic_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    response_mime_type="application/json",
                    response_schema=PortfolioJudgment,
                    temperature=0.2,
                ),
            )
            if not resp.text and not resp.parsed:
                raise ValueError("Empty response from Gemini.")
            judgment = resp.parsed or PortfolioJudgment.model_validate_json(resp.text)
            break
        except Exception as e:
            wait_sec = 2 ** (attempt + 1)
            print(f"  [WARN] Gemini batch call attempt {attempt + 1} failed ({e}); retrying in {wait_sec}s...")
            time.sleep(wait_sec)

    if judgment is None:
        print("  [ERROR] Holistic Gemini evaluation failed after retries.")
        log_screen(current_time, "BATCH_AI", "N/A", "N/A", "N/A", "ERROR", "Gemini batch call failed")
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

qualified_candidates.sort(key=lambda item: item["score"], reverse=True)
print(f"Screening complete: {len(qualified_candidates)} approved (ranked by conviction).")


# ==========================================
# 7. EXECUTE ORDERS (MARKET CHECK + GTC BRACKETS)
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
        ind = candidate["industry"]
        score = candidate["score"]

        if sym in held_symbols or sym in open_order_symbols:
            print(f"  [SKIP] {sym}: Already held or has an open order.")
            continue

        if ind != "Unknown" and industry_counts.get(ind, 0) >= MAX_STOCKS_PER_INDUSTRY:
            print(f"  [SKIP] {sym}: Industry cap ({MAX_STOCKS_PER_INDUSTRY}) reached for {ind}.")
            continue

        if available_cash < TARGET_ALLOCATION:
            print(
                f"Stopping: Available cash (${available_cash:.2f}) is below target allocation (${TARGET_ALLOCATION:.2f})."
            )
            break

        try:
            price = get_live_price(sym, fallback_price=candidate["price"])
            if price <= 0:
                continue

            if price > max_allowed_cost:
                print(
                    f"  [SKIP] {sym}: Live share price (${price:.2f}) exceeds max per-position cap (${max_allowed_cost:.2f}) for integer bracket orders."
                )
                continue

            qty = max(1, int(round(TARGET_ALLOCATION / price)))
            estimated_cost = price * qty

            if estimated_cost > available_cash:
                print(
                    f"  [SKIP] {sym}: {qty} share(s) cost ${estimated_cost:.2f}, exceeding available cash (${available_cash:.2f})."
                )
                continue

            tp = round(price * (1 + TAKE_PROFIT_PCT), 2)
            sl = round(price * (1 - STOP_LOSS_PCT), 2)
            if tp <= price or sl >= price or sl <= 0:
                print(f"  [SKIP] {sym}: Invalid bracket levels (price={price:.2f}, tp={tp}, sl={sl}).")
                continue

            order = MarketOrderRequest(
                symbol=sym,
                qty=qty,
                side=OrderSide.BUY,
                time_in_force=TimeInForce.GTC,
                order_class=OrderClass.BRACKET,
                take_profit=TakeProfitRequest(limit_price=tp),
                stop_loss=StopLossRequest(stop_price=sl),
            )

            alpaca_client.submit_order(order_data=order)
            print(
                f"  [BUY GTC] {sym} (Score {score}/10 | {qty} shares @ ~${price:.2f}) [TP: {tp} | SL: {sl}]"
            )

            held_symbols.add(sym)
            industry_counts[ind] = industry_counts.get(ind, 0) + 1
            available_cash -= estimated_cost
            log_trade(
                current_time,
                sym,
                "BUY",
                str(qty),
                f"{price:.2f}",
                f"{score}/10",
                f"GTC Bracket submitted. TP: {tp}, SL: {sl}",
            )
        except Exception as e:
            print(f"  [ERROR] Buying {sym}: {e}")
            log_trade(current_time, sym, "BUY_ERROR", "0", "N/A", f"{score}/10", str(e)[:200])

print("Execution finished.")
