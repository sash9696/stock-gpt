"""
StockGPT Tools - Data fetching functions for the Research Agent
"""

import yfinance as yf
from duckduckgo_search import DDGS
from datetime import datetime
import json

# Some Indian stocks have changed listed entities / parent names.
# Map user-facing symbols to the actual Yahoo Finance ticker roots when needed.
SYMBOL_OVERRIDES = {
    # Zomato is now listed under its parent Eternal on some data providers
    "ZOMATO": "ETERNAL",
}


def get_stock_info(symbol: str) -> dict:
    """
    Get basic stock information including price, valuations, and company details.

    Args:
        symbol: NSE stock symbol (e.g., ZOMATO, RELIANCE)

    Returns:
        Dictionary with stock data
    """
    try:
        # Resolve to underlying Yahoo Finance symbol if we have an override
        base_symbol = SYMBOL_OVERRIDES.get(symbol.upper(), symbol.upper())

        # Use NSE symbol by default (e.g. ZOMATO.NS or ETERNAL.NS)
        ticker = yf.Ticker(f"{base_symbol}.NS")

        # Newer yfinance versions deprecate .info, prefer get_info / fast_info
        try:
            info = ticker.get_info()
        except Exception:
            info = {}

        fast = getattr(ticker, "fast_info", {}) or {}

        # Try to get 1y history; if empty, fall back to max available
        hist = ticker.history(period="1y")
        if hist is None or hist.empty:
            hist = ticker.history(period="max")

        current_price = None
        one_year_return = None

        if hist is not None and not hist.empty:
            current_price = hist["Close"].iloc[-1]
            # Use first close as 1-year anchor if range is long enough
            year_ago_price = hist["Close"].iloc[0]
            if year_ago_price:
                one_year_return = ((current_price - year_ago_price) / year_ago_price) * 100
        else:
            # Fallback to info / fast_info if no history
            current_price = info.get("currentPrice") or fast.get("lastPrice") or fast.get("last_price")

        market_cap_raw = info.get("marketCap") or fast.get("market_cap") or fast.get("marketCap")

        return {
            "symbol": symbol,
            "data_symbol": base_symbol,
            "name": info.get("longName", symbol),
            "current_price": round(current_price, 2) if current_price else None,
            "market_cap": _format_market_cap(market_cap_raw),
            "market_cap_raw": market_cap_raw,
            "pe_ratio": round(info.get("trailingPE", 0), 2) if info.get("trailingPE") else "N/A",
            "pb_ratio": round(info.get("priceToBook", 0), 2) if info.get("priceToBook") else "N/A",
            "dividend_yield": f"{info.get('dividendYield', 0) * 100:.2f}%" if info.get("dividendYield") else "N/A",
            "week_52_high": info.get("fiftyTwoWeekHigh"),
            "week_52_low": info.get("fiftyTwoWeekLow"),
            "sector": info.get("sector", "N/A"),
            "industry": info.get("industry", "N/A"),
            "one_year_return": f"{one_year_return:.1f}%" if one_year_return is not None else "N/A",
            "description": (info.get("longBusinessSummary", "")[:500] + "...") if info.get("longBusinessSummary") else "N/A",
            "website": info.get("website", "N/A"),
            "employees": info.get("fullTimeEmployees", "N/A"),
        }
    except Exception as e:
        return {"error": str(e), "symbol": symbol}


def get_financials(symbol: str) -> dict:
    """
    Get financial statements - revenue, profit, margins for last 3 years.

    Args:
        symbol: NSE stock symbol

    Returns:
        Dictionary with financial data
    """
    try:
        # Resolve to underlying Yahoo Finance symbol if we have an override
        base_symbol = SYMBOL_OVERRIDES.get(symbol.upper(), symbol.upper())

        ticker = yf.Ticker(f"{base_symbol}.NS")
        income = ticker.income_stmt
        balance = ticker.balance_sheet

        financials = []
        if income is not None and not income.empty:
            for col in income.columns[:3]:  # Last 3 years
                year = col.strftime("%Y") if hasattr(col, 'strftime') else str(col)[:4]

                revenue = income.loc["Total Revenue", col] if "Total Revenue" in income.index else 0
                net_income = income.loc["Net Income", col] if "Net Income" in income.index else 0
                gross_profit = income.loc["Gross Profit", col] if "Gross Profit" in income.index else 0
                operating_income = income.loc["Operating Income", col] if "Operating Income" in income.index else 0

                financials.append({
                    "year": year,
                    "revenue": _format_currency(revenue),
                    "revenue_raw": float(revenue) if revenue else 0,
                    "net_income": _format_currency(net_income),
                    "net_income_raw": float(net_income) if net_income else 0,
                    "gross_margin": f"{(gross_profit/revenue*100):.1f}%" if revenue and gross_profit else "N/A",
                    "operating_margin": f"{(operating_income/revenue*100):.1f}%" if revenue and operating_income else "N/A",
                    "net_margin": f"{(net_income/revenue*100):.1f}%" if revenue and net_income else "N/A",
                })

        # Get balance sheet metrics
        balance_metrics = {}
        if balance is not None and not balance.empty:
            latest = balance.columns[0]
            total_debt = balance.loc["Total Debt", latest] if "Total Debt" in balance.index else 0
            total_equity = balance.loc["Total Equity Gross Minority Interest", latest] if "Total Equity Gross Minority Interest" in balance.index else 0
            cash = balance.loc["Cash And Cash Equivalents", latest] if "Cash And Cash Equivalents" in balance.index else 0

            balance_metrics = {
                "debt_to_equity": f"{(total_debt/total_equity):.2f}x" if total_equity and total_debt else "N/A",
                "cash_position": _format_currency(cash),
            }

        return {
            "symbol": symbol,
            "data_symbol": base_symbol,
            "financials": financials,
            "balance_metrics": balance_metrics,
        }
    except Exception as e:
        return {"error": str(e), "symbol": symbol, "financials": []}


def get_technicals(symbol: str) -> dict:
    """
    Get technical indicators - moving averages, RSI, volume, returns.

    Args:
        symbol: NSE stock symbol

    Returns:
        Dictionary with technical data
    """
    try:
        # Resolve to underlying Yahoo Finance symbol if we have an override
        base_symbol = SYMBOL_OVERRIDES.get(symbol.upper(), symbol.upper())

        ticker = yf.Ticker(f"{base_symbol}.NS")
        hist = ticker.history(period="1y")

        # If 1-year data is empty, try to fall back to max available history
        if hist is None or hist.empty:
            hist = ticker.history(period="max")

        if hist is None or hist.empty:
            return {
                "error": "No historical data available from Yahoo Finance for this symbol",
                "symbol": symbol,
                "data_symbol": base_symbol,
            }

        current_price = hist['Close'].iloc[-1]

        # Moving averages
        ma_20 = hist['Close'].rolling(window=20).mean().iloc[-1]
        ma_50 = hist['Close'].rolling(window=50).mean().iloc[-1]
        ma_200 = hist['Close'].rolling(window=200).mean().iloc[-1] if len(hist) >= 200 else None

        # RSI calculation (14-day)
        delta = hist['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        current_rsi = rsi.iloc[-1]

        # Volume
        avg_volume = hist['Volume'].mean()
        recent_volume = hist['Volume'].iloc[-5:].mean()  # Last 5 days

        # Returns
        returns = {}
        periods = [("1_month", 21), ("3_month", 63), ("6_month", 126), ("1_year", 252)]
        for name, days in periods:
            if len(hist) >= days:
                old_price = hist['Close'].iloc[-days]
                ret = ((current_price - old_price) / old_price) * 100
                returns[name] = f"{ret:.1f}%"
            else:
                returns[name] = "N/A"

        return {
            "symbol": symbol,
            "data_symbol": base_symbol,
            "current_price": round(current_price, 2),
            "moving_averages": {
                "ma_20": round(ma_20, 2),
                "ma_50": round(ma_50, 2),
                "ma_200": round(ma_200, 2) if ma_200 else "N/A",
                "price_vs_ma_20": "Above" if current_price > ma_20 else "Below",
                "price_vs_ma_50": "Above" if current_price > ma_50 else "Below",
                "price_vs_ma_200": "Above" if ma_200 and current_price > ma_200 else ("Below" if ma_200 else "N/A"),
            },
            "rsi_14": round(current_rsi, 1),
            "rsi_signal": "Overbought" if current_rsi > 70 else ("Oversold" if current_rsi < 30 else "Neutral"),
            "volume": {
                "avg_daily": f"{avg_volume/1e6:.2f}M",
                "recent_5d": f"{recent_volume/1e6:.2f}M",
                "volume_trend": "Above average" if recent_volume > avg_volume else "Below average",
            },
            "returns": returns,
            "trend": "Bullish" if current_price > ma_50 and current_price > ma_20 else "Bearish" if current_price < ma_50 and current_price < ma_20 else "Mixed",
        }
    except Exception as e:
        return {"error": str(e), "symbol": symbol}


def search_news(query: str, max_results: int = 5) -> list:
    """
    Search for recent news about a company/stock.

    Args:
        query: Company name or stock-related search term
        max_results: Maximum number of results to return

    Returns:
        List of news articles with title, source, date, snippet
    """
    try:
        with DDGS() as ddgs:
            results = list(ddgs.news(f"{query} stock India", max_results=max_results))

            news = []
            for r in results:
                news.append({
                    "title": r.get("title", ""),
                    "source": r.get("source", ""),
                    "date": r.get("date", "")[:10] if r.get("date") else "",
                    "url": r.get("url", ""),
                    "snippet": (r.get("body", "")[:200] + "...") if r.get("body") else "",
                })
            return news
    except Exception as e:
        return [{"error": str(e)}]


def web_search(query: str, max_results: int = 5) -> list:
    """
    General web search for additional context about a stock/company.

    Args:
        query: Search query (e.g., "Zomato analyst rating 2026")
        max_results: Maximum number of results

    Returns:
        List of search results with title, snippet, url
    """
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))

            search_results = []
            for r in results:
                search_results.append({
                    "title": r.get("title", ""),
                    "snippet": (r.get("body", "")[:300] + "...") if r.get("body") else "",
                    "url": r.get("href", ""),
                })
            return search_results
    except Exception as e:
        return [{"error": str(e)}]


# Helper functions
def _format_market_cap(value):
    """Format market cap in Crores (Indian format)"""
    if not value:
        return "N/A"
    crores = value / 10000000  # 1 Cr = 10 million
    if crores >= 100000:
        return f"{crores/100000:.2f} Lakh Cr"
    elif crores >= 1000:
        return f"{crores/1000:.2f}K Cr"
    else:
        return f"{crores:.0f} Cr"


def _format_currency(value):
    """Format currency in Crores"""
    if not value or value == 0:
        return "N/A"
    crores = abs(float(value)) / 10000000
    sign = "-" if value < 0 else ""
    if crores >= 1000:
        return f"{sign}{crores/1000:.1f}K Cr"
    else:
        return f"{sign}{crores:.0f} Cr"


# Tool definitions for OpenAI function calling
TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "get_stock_info",
            "description": "Get basic stock information including current price, P/E ratio, P/B ratio, market cap, 52-week range, sector, and company description. Use this for fundamental overview.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "NSE stock symbol in uppercase (e.g., ZOMATO, RELIANCE, TCS, INFY, HDFCBANK)"
                    }
                },
                "required": ["symbol"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_financials",
            "description": "Get financial statements including revenue, net income, margins for the last 3 years, plus balance sheet metrics like debt-to-equity and cash position.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "NSE stock symbol in uppercase (e.g., ZOMATO, RELIANCE)"
                    }
                },
                "required": ["symbol"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_technicals",
            "description": "Get technical analysis data including moving averages (20/50/200 DMA), RSI, volume analysis, and historical returns (1M/3M/6M/1Y).",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "NSE stock symbol in uppercase (e.g., ZOMATO, RELIANCE)"
                    }
                },
                "required": ["symbol"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_news",
            "description": "Search for recent news articles about a company or stock. Returns headlines, sources, dates, and snippets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Company name or search term (e.g., 'Zomato', 'Reliance Industries')"
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of news articles to return (default: 5)",
                        "default": 5
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "General web search for additional context like analyst opinions, recent developments, or specific information not covered by other tools.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query (e.g., 'Zomato Blinkit profitability 2026')"
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of results (default: 5)",
                        "default": 5
                    }
                },
                "required": ["query"]
            }
        }
    }
]


if __name__ == "__main__":
    # Test the tools
    print("Testing get_stock_info...")
    print(json.dumps(get_stock_info("ZOMATO"), indent=2))

    print("\nTesting get_financials...")
    print(json.dumps(get_financials("ZOMATO"), indent=2))

    print("\nTesting get_technicals...")
    print(json.dumps(get_technicals("ZOMATO"), indent=2))

    print("\nTesting search_news...")
    print(json.dumps(search_news("Zomato"), indent=2))
