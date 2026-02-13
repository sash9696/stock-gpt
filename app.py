"""
StockGPT POC - Agentic AI Stock Research
Natural Language Stock Research for Indian Markets

This version uses an agentic approach where:
- The Research Agent decides which tools to call
- It can iterate and gather more data if needed
- Reports are quality-checked before delivery
- Agent traces are captured for transparency
"""

import gradio as gr
from datetime import datetime
import os
from dotenv import load_dotenv

from agent import ResearchAgent
from evaluator import evaluate_report, get_report_score

load_dotenv()

# Initialize the Research Agent
agent = ResearchAgent(model="gpt-4o-mini")


def research_stock(query: str, show_trace: bool = False) -> tuple:
    """
    Main function to research a stock using the agentic approach.

    The agent autonomously:
    1. Decides which tools to call based on the query
    2. Gathers comprehensive data (stock info, financials, technicals, news)
    3. Can iterate to get more data (e.g., peer comparison)
    4. Synthesizes a professional research report

    Returns:
        tuple: (report, trace) if show_trace else (report, "")
    """
    if not query.strip():
        return ("Please enter a query about a stock. For example: 'Tell me about Reliance' or 'Zomato stock analysis'", "")

    try:
        # Run the agentic research with trace capture
        report = agent.research(query, verbose=True, capture_trace=True)

        # Get the trace
        trace = agent.get_last_trace() if show_trace else ""

        return (report, trace)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return (f"Error during research: {str(e)}\n\nPlease try again or check your API key.", "")


# ============== GRADIO INTERFACE ==============

with gr.Blocks(title="StockGPT - AI Stock Research") as demo:

    gr.Markdown("""
    # StockGPT - Agentic AI Stock Research

    **Powered by an AI Research Agent** that autonomously gathers data and synthesizes comprehensive reports.

    Ask about any Indian stock in natural language:
    - "Tell me about Reliance Industries"
    - "Zomato stock analysis"
    - "How is TCS performing?"
    - "Compare Infosys with TCS" *(agent will fetch both)*
    """)

    with gr.Row():
        with gr.Column(scale=2):
            chatbot = gr.Chatbot(
                height=500,
                show_label=False,
            )

            with gr.Row():
                msg = gr.Textbox(
                    placeholder="Tell me about Zomato...",
                    show_label=False,
                    scale=8,
                )
                submit = gr.Button("Research", scale=1, variant="primary")

            with gr.Row():
                show_trace = gr.Checkbox(
                    label="Show Agent Trace",
                    value=True,
                    info="See what tools the agent calls"
                )

        with gr.Column(scale=1):
            gr.Markdown("### Agent Trace")
            trace_output = gr.Markdown(
                value="*Agent trace will appear here after a query...*"
            )

    # Example queries
    gr.Examples(
        examples=[
            "Tell me about Zomato",
            "Reliance Industries stock analysis",
            "How is TCS performing?",
            "Research HDFC Bank",
            "Infosys financials and technicals",
        ],
        inputs=msg,
        label="Try these examples:"
    )

    with gr.Accordion("How it works (Agentic AI)", open=False):
        gr.Markdown("""
        ### Research Agent Architecture

        Unlike traditional chatbots, StockGPT uses an **autonomous research agent** that:

        1. **Understands your query** and identifies the stock(s) you're asking about
        2. **Decides which tools to use** based on your question:
           - `get_stock_info` - Basic stock data (price, P/E, market cap)
           - `get_financials` - Revenue, profit, margins (3 years)
           - `get_technicals` - Moving averages, RSI, volume
           - `search_news` - Recent headlines
           - `web_search` - Additional context
        3. **Can iterate** - If it needs more data (like peer comparison), it calls more tools
        4. **Synthesizes** everything into a professional research report
        5. **Quality checks** the report before delivering

        This is true **agentic AI** - the agent reasons about what data it needs and acts autonomously.

        **Check "Show Agent Trace"** to see exactly what tools the agent calls!
        """)

    gr.Markdown("""
    ---
    **Disclaimer:** This tool provides data and analysis for **educational purposes only**.
    It is **NOT investment advice**. Always consult a SEBI-registered advisor before investing.

    *Data sources: Yahoo Finance (via yfinance), DuckDuckGo Search*
    """)

    # Event handlers (Gradio 6.x uses messages format by default)
    def respond(message, chat_history, show_trace_enabled):
        """Process user message and generate response"""
        if not message.strip():
            return "", chat_history, ""

        # Add user message
        chat_history = chat_history + [{"role": "user", "content": message}]

        # Generate response
        report, trace = research_stock(message, show_trace=show_trace_enabled)

        # Add assistant response
        chat_history = chat_history + [{"role": "assistant", "content": report}]

        trace_text = trace if show_trace_enabled else "*Trace disabled*"

        return "", chat_history, trace_text

    # Wire up the interface
    msg.submit(
        respond, [msg, chatbot, show_trace], [msg, chatbot, trace_output]
    )

    submit.click(
        respond, [msg, chatbot, show_trace], [msg, chatbot, trace_output]
    )


if __name__ == "__main__":
    print("\n" + "="*60)
    print("StockGPT - Agentic AI Stock Research")
    print("="*60)
    print("\nStarting Gradio server...")
    print("The Research Agent will autonomously gather data and")
    print("synthesize comprehensive reports for any Indian stock.\n")

    demo.launch(share=True)
