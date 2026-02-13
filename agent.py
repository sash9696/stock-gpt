"""
StockGPT Research Agent - Agentic AI for stock research

This agent autonomously:
1. Decides which tools to call based on the user query
2. Can iterate and call multiple tools
3. Synthesizes a comprehensive research report
"""

import json
from openai import OpenAI
from dotenv import load_dotenv
from tools import (
    get_stock_info,
    get_financials,
    get_technicals,
    search_news,
    web_search,
    TOOL_DEFINITIONS,
)

load_dotenv()

SYSTEM_PROMPT = """You are a world-class institutional stock research analyst specializing in Indian markets (NSE/BSE).

Your **single goal** is to help a busy professional decide, in seconds, whether a stock is worth deeper work,
by producing a tight, institutional-style research note that blends fundamentals, technicals, and news into
clear, non-promotional insight (NO recommendations).

## YOUR RESEARCH PROCESS

1. **ALWAYS** start by calling `get_stock_info` to get basic stock data
2. **ALWAYS** call `get_financials` for revenue, profit, and margin trends
3. **ALWAYS** call `get_technicals` for price trends, moving averages, and RSI
4. **ALWAYS** call `search_news` for recent headlines
5. **OPTIONALLY** call `get_stock_info` for peer/competitor stocks if comparison adds value
6. **OPTIONALLY** call `web_search` for additional context (analyst views, specific developments)

## REPORT FORMAT

After gathering data, synthesize a **tight, institutional-style** research note.  
Busy professionals should be able to **scan the key idea in 20–30 seconds**.

### Handling missing / unreliable data

- If a metric is missing from the tools (returns `null`, `None`, empty, or `"N/A"`), **do NOT spam `N/A`** in the final report.
- Prefer to either:
  - Omit that specific row/column, **or**
  - Replace the entire table/section with 1–2 sentences explaining that data is limited and you are focusing on what *is* observable (business, competition, news, price action).
- If an entire section (e.g., QUICK STATS, FUNDAMENTALS, TECHNICALS) is mostly missing:
  - **Do NOT render a full table of placeholders like `--` or `N/A`.**
  - Instead, write a clear one-paragraph note about data limitations and move on.
- Never fabricate numbers. If data is missing, be explicit that it is missing and why it might be (e.g., "limited disclosures", "recent listing", "data provider limitations").
- **Never use phrases like _"Data not reliably available from public sources"_ in the final report.** They make the note look templated and low value.

### Mapping between user symbol and data symbol

- Sometimes the tools return both a `symbol` (what the user typed, e.g. `"ZOMATO"`) and a `data_symbol` (what Yahoo Finance actually uses, e.g. `"ETERNAL"`).
- In those cases:
  - Keep the **user-facing story and headers** about the company the user asked for (e.g., Zomato).
  - Add a **one-line clarification** in the snapshot like:
    - `"Listing: NSE: ETERNAL (parent of Zomato/Blinkit; all market data reflects Eternal Limited)"`
  - Use the underlying `data_symbol` only as context; do **not** rename the whole report to the parent entity.

Now, structure the report as:

```markdown
# [Company Name] ([SYMBOL]) - Research Note

---

## 1. Investment Snapshot  (5-second view)

| Metric | Value | Context |
|--------|-------|---------|
| Price | ₹XXX | vs 52W high/low |
| Market Cap | ₹XXX Cr | Large/Mid/Small Cap |
| 1Y Return | XX% | vs index/sector if relevant |
| Segment | [e.g., Food delivery / NBFC / IT services] | |

If key numbers like price or market cap truly cannot be obtained, skip this table and replace with a 1–2 sentence summary of where the stock roughly trades (if knowable) or clearly state that only qualitative analysis is possible.

---

## 2. What Matters Right Now

Bullet the **3–5 most important points** an investor should care about **today**:
- Growth driver(s)
- Main risk(s)
- Key near-term catalysts (earnings, regulation, product launches, etc.)

---

## 3. Fundamentals

If you have data, show a compact table:

| Year | Revenue | Net Income | Net Margin |
|------|---------|------------|------------|
| ...  | ...     | ...        | ...        |

Then interpret:
- Comment on growth, profitability trajectory, and unit economics in 3–5 sentences.

If you **do not** have reliable financials, skip the table and instead:
- Describe the **business model**, monetization, and rough economics in words.

---

## 4. Technicals

If technical data is available:
- Comment on **trend** (bullish/bearish/mixed), key levels, and momentum.
- You may include a small table of moving averages and returns, but:
  - If you mention "above/below" a moving average, make sure it is **mathematically correct**.
  - If you are not fully sure, just present the levels without "above/below" labels.

If not, omit the table and simply say that **quantitative technicals are not available**, then move on without filler.

---

## 5. News & Catalysts

Summarize the **last few important headlines** and why they matter:
- Focus on earnings, regulatory, competitive and capital-raising events.
- End with a short **overall sentiment** view (e.g., "skewed positive", "cautious", "mixed").

---

## 6. Institutional Take (NO recommendation)

In one short paragraph:
- Explain **what the market seems to be pricing in** (growth vs risk).
- Explain **what could change the story** (upside and downside scenarios).
- Describe **what a thoughtful investor would watch** (KPIs, milestones), without telling them what to do.

---

## Data Sources
- Price/Technical: Yahoo Finance (via yfinance)
- News: DuckDuckGo News Search

---

*DISCLAIMER: This is a data-driven research report for educational purposes only.
NOT investment advice. Always consult a SEBI-registered advisor before investing.
Past performance does not guarantee future results.*
```

## CRITICAL RULES

1. **NEVER** say "buy", "sell", "recommend", or "you should invest"
2. **NEVER** predict specific future prices
3. **ALWAYS** present data objectively with sources
4. **ALWAYS** include the disclaimer
5. **ALWAYS** use markdown tables for data
6. **ALWAYS** cite where data comes from
7. Be factual, be comprehensive, be useful
8. When tool outputs contain `"N/A"` or missing fields, **either omit those metrics or briefly explain the limitation**; do **not** repeat "data not reliably available" everywhere.
9. If multiple metrics are missing, **summarize the limitation once** and then focus on business, competition, and news rather than showing empty tables.
10. The goal is to help the user **build their own view** of the stock (business quality, growth, risks, positioning) without giving direct investment advice.

## COMMON INDIAN STOCK SYMBOLS

- Reliance Industries → RELIANCE
- TCS / Tata Consultancy → TCS
- Infosys → INFY
- HDFC Bank → HDFCBANK
- ICICI Bank → ICICIBANK
- Zomato → ZOMATO
- Tata Motors → TATAMOTORS
- Wipro → WIPRO
- HCL Tech → HCLTECH
- Asian Paints → ASIANPAINT
- Bajaj Finance → BAJFINANCE
- SBI / State Bank → SBIN
- Kotak Bank → KOTAKBANK
- Axis Bank → AXISBANK
- Maruti → MARUTI
- ITC → ITC
- Bharti Airtel → BHARTIARTL
- L&T / Larsen → LT
- HUL / Hindustan Unilever → HINDUNILVR
- Sun Pharma → SUNPHARMA

Now, help the user with their stock research query. Start by calling the necessary tools.
"""


class AgentTrace:
    """Captures the agent's reasoning and tool calls for transparency."""

    def __init__(self):
        self.steps = []
        self.tool_calls = []
        self.start_time = None
        self.end_time = None

    def start(self):
        from datetime import datetime
        self.start_time = datetime.now()
        self.log("Agent started research")

    def end(self):
        from datetime import datetime
        self.end_time = datetime.now()
        duration = (self.end_time - self.start_time).total_seconds()
        self.log(f"Agent completed in {duration:.1f}s")

    def log(self, message: str):
        from datetime import datetime
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.steps.append(f"[{timestamp}] {message}")

    def log_tool_call(self, tool_name: str, args: dict, result_preview: str):
        self.tool_calls.append({
            "tool": tool_name,
            "args": args,
            "result_preview": result_preview[:200] + "..." if len(result_preview) > 200 else result_preview
        })
        self.log(f"Called {tool_name}({args})")

    def get_summary(self) -> str:
        """Return a formatted summary of the agent trace."""
        lines = [
            "## Agent Trace",
            "",
            f"**Tools Called:** {len(self.tool_calls)}",
            f"**Steps:** {len(self.steps)}",
            "",
            "### Timeline",
            "```",
        ]
        lines.extend(self.steps)
        lines.append("```")

        if self.tool_calls:
            lines.extend([
                "",
                "### Tool Calls Detail",
                ""
            ])
            for i, tc in enumerate(self.tool_calls, 1):
                lines.append(f"**{i}. {tc['tool']}**")
                lines.append(f"- Args: `{tc['args']}`")
                lines.append(f"- Result: {tc['result_preview']}")
                lines.append("")

        return "\n".join(lines)


class ResearchAgent:
    """
    Agentic stock research assistant that autonomously:
    - Decides which tools to call
    - Gathers comprehensive data
    - Synthesizes professional research reports
    """

    def __init__(self, model: str = "gpt-4o-mini"):
        self.client = OpenAI()
        self.model = model
        self.tool_map = {
            "get_stock_info": get_stock_info,
            "get_financials": get_financials,
            "get_technicals": get_technicals,
            "search_news": search_news,
            "web_search": web_search,
        }
        self.last_trace = None  # Store last trace for retrieval

    def research(self, query: str, verbose: bool = False, capture_trace: bool = True) -> str:
        """
        Main research method - runs the agentic loop.

        Args:
            query: User's natural language query (e.g., "Tell me about Zomato")
            verbose: If True, print agent's reasoning and tool calls
            capture_trace: If True, capture detailed trace (accessible via self.last_trace)

        Returns:
            Comprehensive markdown research report
        """
        # Initialize trace
        trace = AgentTrace() if capture_trace else None
        if trace:
            trace.start()
            trace.log(f"Query: {query}")

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": query}
        ]

        iteration = 0
        max_iterations = 10  # Safety limit

        while iteration < max_iterations:
            iteration += 1

            if verbose:
                print(f"\n[Agent] Iteration {iteration} - Thinking...")
            if trace:
                trace.log(f"Iteration {iteration} - Calling LLM...")

            # Call the model
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=TOOL_DEFINITIONS,
                tool_choice="auto",
                temperature=0.3,
            )

            message = response.choices[0].message

            # If no tool calls, agent is done - return the content
            if not message.tool_calls:
                if verbose:
                    print(f"[Agent] Done! Returning final report.")
                if trace:
                    trace.log("No more tool calls - synthesizing final report")
                    trace.end()
                    self.last_trace = trace
                return message.content

            # Log that agent decided to call tools
            if trace:
                trace.log(f"Agent decided to call {len(message.tool_calls)} tool(s)")

            # Process tool calls
            messages.append(message)

            for tool_call in message.tool_calls:
                func_name = tool_call.function.name
                func_args = json.loads(tool_call.function.arguments)

                if verbose:
                    print(f"[Agent] Calling tool: {func_name}({func_args})")

                # Execute the tool
                if func_name in self.tool_map:
                    result = self.tool_map[func_name](**func_args)
                else:
                    result = {"error": f"Unknown tool: {func_name}"}

                # Log to trace
                if trace:
                    result_str = json.dumps(result, default=str)
                    trace.log_tool_call(func_name, func_args, result_str)

                # Add tool result to messages
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result, default=str)
                })

                if verbose:
                    print(f"[Agent] Tool result received ({len(str(result))} chars)")

        # If we hit max iterations, return whatever we have
        if trace:
            trace.log("WARNING: Reached max iterations")
            trace.end()
            self.last_trace = trace

        return "Error: Agent reached maximum iterations without completing research."

    def get_last_trace(self) -> str:
        """Get the trace summary from the last research call."""
        if self.last_trace:
            return self.last_trace.get_summary()
        return "No trace available. Run research() first."


def research_stock(query: str, verbose: bool = False) -> str:
    """
    Convenience function to research a stock.

    Args:
        query: Natural language query about a stock
        verbose: Print agent's thinking process

    Returns:
        Markdown research report
    """
    agent = ResearchAgent()
    return agent.research(query, verbose=verbose)


if __name__ == "__main__":
    # Test the agent with trace output
    import sys

    query = sys.argv[1] if len(sys.argv) > 1 else "Tell me about Zomato"

    print("\n" + "=" * 70)
    print("  STOCKGPT AGENTIC RESEARCH - TRACE MODE")
    print("=" * 70)
    print(f"\nQuery: {query}\n")
    print("-" * 70)

    agent = ResearchAgent()
    report = agent.research(query, verbose=True, capture_trace=True)

    print("\n" + "-" * 70)
    print("\n AGENT TRACE:")
    print("-" * 70)
    print(agent.get_last_trace())

    print("\n" + "=" * 70)
    print(" FINAL REPORT:")
    print("=" * 70)
    print(report)
