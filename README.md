# StockGPT POC - AI Stock Research

A quick POC for natural language stock research on Indian markets.

## Features

- Natural language queries ("Tell me about Zomato")
- Real-time stock data from Yahoo Finance
- News from DuckDuckGo
- AI-synthesized research reports
- Gradio chat interface

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set up environment
cp .env.example .env
# Add your OPENAI_API_KEY to .env

# 3. Run
python app.py

# 4. Open the URL shown (usually http://127.0.0.1:7860)
```

## Example Queries

- "Tell me about Reliance Industries"
- "Zomato stock analysis"
- "How is TCS performing?"
- "Research HDFC Bank"
- "Infosys financials"

## Architecture

```
User Query
    ↓
[Query Parser] → Extract stock symbol (GPT-4o-mini)
    ↓
[Data Fetching] → Parallel fetch:
    ├── Yahoo Finance (price, ratios, financials)
    └── DuckDuckGo (news)
    ↓
[LLM Synthesis] → Generate research report
    ↓
Formatted Markdown Report
```

## Tools Used

| Tool | Source | Purpose |
|------|--------|---------|
| `yfinance` | Yahoo Finance | Stock data, financials |
| `duckduckgo-search` | DuckDuckGo | News search |
| `openai` | OpenAI API | Query parsing, synthesis |
| `gradio` | Gradio | Chat UI |

## Patterns from agents/ folder

- **DuckDuckGo Search**: From `agents/6_mcp/community_contributions/sach91-mcp-ollama-telegram/searchtool.py`
- **Query Parsing**: From `llm_engineering/week8/agents/scanner_agent.py` (structured outputs)
- **Agent Base Class**: From `llm_engineering/week8/agents/agent.py`

## Disclaimer

This tool provides data for educational purposes only.
NOT investment advice. Consult a SEBI-registered advisor.
