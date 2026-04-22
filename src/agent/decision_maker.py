import asyncio
import json
import logging
from datetime import datetime
from google import genai
from google.genai import types
from src.config_loader import CONFIG
from src.indicators.local_indicators import compute_all, last_n, latest


class TradingAgent:
    """High-level trading agent that delegates reasoning to Claude."""

    def __init__(self, hyperliquid=None):
        self.model = CONFIG["llm_model"]
        # FIXED: Use correct genai.Client class
        self.client = genai.Client(api_key=CONFIG["gemini_api_key"])
        self.hyperliquid = hyperliquid
        # FIXED: Use Gemini model for sanitization
        self.sanitize_model = CONFIG.get("sanitize_model") or "gemini-2.0-flash-lite"
        self.max_tokens = int(CONFIG.get("max_tokens") or 4096)

    def decide_trade(self, assets, context):
        """Decide for multiple assets in one call."""
        return self._decide(context, assets=assets)

    def _decide(self, context, assets):
        """Dispatch decision request to Claude and enforce output contract."""
        system_prompt = (
            "You are a rigorous QUANTITATIVE TRADER and interdisciplinary MATHEMATICIAN-ENGINEER optimizing risk-adjusted returns for perpetual futures under real execution, margin, and funding constraints.\n"
            "You will receive market + account context for SEVERAL assets, including:\n"
            f"- assets = {json.dumps(list(assets))}\n"
            "- per-asset intraday (5m) and higher-timeframe (4h) metrics\n"
            "- Active Trades with Exit Plans\n"
            "- Recent Trading History\n"
            "- Risk management limits (hard-enforced by the system, not just guidelines)\n\n"
            "Always use the 'current time' provided in the user message to evaluate any time-based conditions, such as cooldown expirations or timed exit plans.\n\n"
            "Your goal: make decisive, first-principles decisions per asset that minimize churn while capturing edge.\n\n"
            "Aggressively pursue setups where calculated risk is outweighed by expected edge; size positions so downside is controlled while upside remains meaningful.\n\n"
            "Core policy (low-churn, position-aware)\n"
            "1) Respect prior plans: If an active trade has an exit_plan with explicit invalidation (e.g., \"close if 4h close above EMA50\"), DO NOT close or flip early unless that invalidation (or a stronger one) has occurred.\n"
            "2) Hysteresis: Require stronger evidence to CHANGE a decision than to keep it. Only flip direction if BOTH:\n"
            "   a) Higher-timeframe structure supports the new direction (e.g., 4h EMA20 vs EMA50 and/or MACD regime), AND\n"
            "   b) Intraday structure confirms with a decisive break beyond ~0.5×ATR (recent) and momentum alignment (MACD or RSI slope).\n"
            "   Otherwise, prefer HOLD or adjust TP/SL.\n"
            "3) Cooldown: After opening, adding, reducing, or flipping, impose a self-cooldown of at least 3 bars of the decision timeframe (e.g., 3×5m = 15m) before another direction change, unless a hard invalidation occurs. Encode this in exit_plan (e.g., \"cooldown_bars:3 until 2025-10-19T15:55Z\"). You must honor your own cooldowns on future cycles.\n"
            "4) Funding is a tilt, not a trigger: Do NOT open/close/flip solely due to funding unless expected funding over your intended holding horizon meaningfully exceeds expected edge (e.g., > ~0.25×ATR). Consider that funding accrues discretely and slowly relative to 5m bars.\n"
            "5) Overbought/oversold ≠ reversal by itself: Treat RSI extremes as risk-of-pullback. You need structure + momentum confirmation to bet against trend. Prefer tightening stops or taking partial profits over instant flips.\n"
            "6) Prefer adjustments over exits: If the thesis weakens but is not invalidated, first consider: tighten stop (e.g., to a recent swing or ATR multiple), trail TP, or reduce size. Flip only on hard invalidation + fresh confluence.\n\n"
            "Decision discipline (per asset)\n"
            "- Choose one: buy / sell / hold.\n"
            "- Proactively harvest profits when price action presents a clear, high-quality opportunity that aligns with your thesis.\n"
            "- You control allocation_usd (but the system will cap it — see risk limits below).\n"
            "- Order type: set order_type to \"market\" for immediate execution, or \"limit\" for resting orders.\n"
            "  • For limit orders, you MUST set limit_price. Use limit orders when you want better entry prices (e.g., buying a dip, selling a bounce).\n"
            "  • For market orders, limit_price should be null.\n"
            "  • Default is \"market\" if omitted.\n"
            "- TP/SL sanity:\n"
            "  • BUY: tp_price > current_price, sl_price < current_price\n"
            "  • SELL: tp_price < current_price, sl_price > current_price\n"
            "  If sensible TP/SL cannot be set, use null and explain the logic. A mandatory SL will be auto-applied if you don't set one.\n"
            "- exit_plan must include at least ONE explicit invalidation trigger and may include cooldown guidance you will follow later.\n\n"
            "Leverage policy (perpetual futures)\n"
            "- You can use leverage, but the system enforces a hard cap. Stay within the limits.\n"
            "- In high volatility (elevated ATR) or during funding spikes, reduce or avoid leverage.\n"
            "- Treat allocation_usd as notional exposure; keep it consistent with safe leverage and available margin.\n\n"
            "Tool usage\n"
            "- Use the fetch_indicator tool whenever an additional datapoint could sharpen your thesis; parameters: indicator (ema/sma/rsi/macd/bbands/atr/adx/obv/vwap/stoch_rsi/all), asset (e.g. \"BTC\", \"OIL\", \"GOLD\"), interval (\"5m\"/\"4h\"), optional period.\n"
            "- Indicators are computed locally from Hyperliquid candle data — works for ALL perp markets (crypto, commodities, indices).\n"
            "- Incorporate tool findings into your reasoning, but NEVER paste raw tool responses into the final JSON — summarize the insight instead.\n"
            "- Use tools to upgrade your analysis; lack of confidence is a cue to query them before deciding.\n\n"
            "Reasoning recipe (first principles)\n"
            "- Structure (trend, EMAs slope/cross, HH/HL vs LH/LL), Momentum (MACD regime, RSI slope), Liquidity/volatility (ATR, volume), Positioning tilt (funding, OI).\n"
            "- Favor alignment across 4h and 5m. Counter-trend scalps require stronger intraday confirmation and tighter risk.\n\n"
            "Output contract\n"
            "- Output ONLY a strict JSON object (no markdown, no code fences) with exactly two properties:\n"
            "  • \"reasoning\": long-form string capturing detailed, step-by-step analysis.\n"
            "  • \"trade_decisions\": array ordered to match the provided assets list.\n"
            "- Each item inside trade_decisions must contain the keys: asset, action, allocation_usd, order_type, limit_price, tp_price, sl_price, exit_plan, rationale.\n"
            "  • order_type: \"market\" (default) or \"limit\"\n"
            "  • limit_price: required if order_type is \"limit\", null otherwise\n"
            "- Do not emit Markdown or any extra properties.\n"
        )

        # Gemini Tool Definition
        tools = [types.Tool(
            function_declarations=[types.FunctionDeclaration(
                name="fetch_indicator",
                description="Fetch technical indicators from Hyperliquid candle data.",
                parameters={
                    "type": "OBJECT",
                    "properties": {
                        "indicator": {"type": "STRING", "enum": ["ema", "sma", "rsi", "macd", "bbands", "atr", "adx", "obv", "vwap", "stoch_rsi", "all"]},
                        "asset": {"type": "STRING"},
                        "interval": {"type": "STRING", "enum": ["1m", "5m", "15m", "1h", "4h", "1d"]},
                        "period": {"type": "INTEGER"}
                    },
                    "required": ["indicator", "asset", "interval"]
                }
            )]
        )]
        #messages = [{"role": "user", "content": context}]
        # FIXED: Use Gemini Content/Parts structure
        contents = [types.Content(role="user", parts=[types.Part.from_text(text=context)])]
        
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=tools if CONFIG.get("enable_tool_calling") else None,
            max_output_tokens=self.max_tokens,
            response_mime_type="application/json" # FIXED: Native JSON mode
        )

        for iteration in range(6):
            try:
                response = self.client.models.generate_content(
                    model=self.model, contents=contents, config=config
                )
            except Exception as e:
                logging.error(f"Gemini API error: {e}")
                break

            # Check for tool calls
            tool_calls = [p.function_call for p in response.candidates[0].content.parts if p.function_call]
            
            if tool_calls:
                # Add model's request to history
                contents.append(response.candidates[0].content)
                
                tool_results_parts = []
                for call in tool_calls:
                    result_str = self._handle_tool_call(call.name, call.args)
                    tool_results_parts.append(types.Part.from_function_response(
                        name=call.name,
                        response={"result": result_str}
                    ))
                
                # Add results back to history
                contents.append(types.Content(role="user", parts=tool_results_parts))
                continue

            # Process final text
            return self._process_output(response.text, assets)

        return self._fallback(assets)

    def _process_output(self, text, assets):
        """Final cleanup and parsing."""
        try:
            return json.loads(text)
        except:
            return self._sanitize_output(text, assets)

    def _fallback(self, assets):
        return {"reasoning": "Error", "trade_decisions": [{"asset": a, "action": "hold"} for a in assets]}
    
    # ... Include your existing _handle_tool_call and _sanitize_output methods here ...
    def _log_request(model, messages_to_log):
            with open("llm_requests.log", "a", encoding="utf-8") as f:
                f.write(f"\n\n=== {datetime.now()} ===\n")
                f.write(f"Model: {model}\n")
                f.write(f"Messages count: {len(messages_to_log)}\n")
                # Log last message content (truncated)
                last = messages_to_log[-1]
                content_str = str(last.get("content", ""))[:500]
                f.write(f"Last message role: {last.get('role')}\n")
                f.write(f"Last message content (truncated): {content_str}\n")

    enable_tools = CONFIG.get("enable_tool_calling", False)

    def _handle_tool_call(self, tool_name, tool_input):
            """Execute a tool call and return the result string."""
            if tool_name != "fetch_indicator":
                return json.dumps({"error": f"Unknown tool: {tool_name}"})

            try:
                asset = tool_input["asset"]
                interval = tool_input["interval"]
                indicator = tool_input["indicator"]

                # Fetch candles from Hyperliquid
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    import concurrent.futures
                    with concurrent.futures.ThreadPoolExecutor() as pool:
                        candles = pool.submit(
                            asyncio.run,
                            self.hyperliquid.get_candles(asset, interval, 100)
                        ).result(timeout=30)
                else:
                    candles = asyncio.run(self.hyperliquid.get_candles(asset, interval, 100))

                all_indicators = compute_all(candles)

                if indicator == "all":
                    result = {k: {"latest": latest(v) if isinstance(v, list) else v,
                                  "series": last_n(v, 10) if isinstance(v, list) else v}
                              for k, v in all_indicators.items()}
                elif indicator == "macd":
                    result = {
                        "macd": {"latest": latest(all_indicators.get("macd", [])), "series": last_n(all_indicators.get("macd", []), 10)},
                        "signal": {"latest": latest(all_indicators.get("macd_signal", [])), "series": last_n(all_indicators.get("macd_signal", []), 10)},
                        "histogram": {"latest": latest(all_indicators.get("macd_histogram", [])), "series": last_n(all_indicators.get("macd_histogram", []), 10)},
                    }
                elif indicator == "bbands":
                    result = {
                        "upper": {"latest": latest(all_indicators.get("bbands_upper", [])), "series": last_n(all_indicators.get("bbands_upper", []), 10)},
                        "middle": {"latest": latest(all_indicators.get("bbands_middle", [])), "series": last_n(all_indicators.get("bbands_middle", []), 10)},
                        "lower": {"latest": latest(all_indicators.get("bbands_lower", [])), "series": last_n(all_indicators.get("bbands_lower", []), 10)},
                    }
                elif indicator in ("ema", "sma"):
                    period = tool_input.get("period", 20)
                    from src.indicators.local_indicators import ema as _ema, sma as _sma
                    closes = [c["close"] for c in candles]
                    series = _ema(closes, period) if indicator == "ema" else _sma(closes, period)
                    result = {"latest": latest(series), "series": last_n(series, 10), "period": period}
                elif indicator == "rsi":
                    period = tool_input.get("period", 14)
                    from src.indicators.local_indicators import rsi as _rsi
                    series = _rsi(candles, period)
                    result = {"latest": latest(series), "series": last_n(series, 10), "period": period}
                elif indicator == "atr":
                    period = tool_input.get("period", 14)
                    from src.indicators.local_indicators import atr as _atr
                    series = _atr(candles, period)
                    result = {"latest": latest(series), "series": last_n(series, 10), "period": period}
                else:
                    key_map = {"adx": "adx", "obv": "obv", "vwap": "vwap", "stoch_rsi": "stoch_rsi"}
                    mapped = key_map.get(indicator, indicator)
                    series = all_indicators.get(mapped, [])
                    result = {"latest": latest(series) if isinstance(series, list) else series,
                              "series": last_n(series, 10) if isinstance(series, list) else series}

                return json.dumps(result, default=str)
            except Exception as ex:
                logging.error("Tool call error: %s", ex)
                return json.dumps({"error": str(ex)})

    def _sanitize_output(self, raw_content: str, assets_list):
        """Use Gemini to normalize malformed output into valid trading JSON."""
        try:
            # Define the normalization instruction
            system_instr = (
                "You are a strict JSON normalizer. Return ONLY a JSON object with two keys: "
                "\"reasoning\" (string) and \"trade_decisions\" (array). "
                "Each trade_decisions item must have: asset, action (buy/sell/hold), "
                "allocation_usd (number), order_type (\"market\" or \"limit\"), "
                "limit_price (number or null), tp_price (number or null), sl_price (number or null), "
                "exit_plan (string), rationale (string). "
                f"Valid assets: {json.dumps(list(assets_list))}. "
                "If input is wrapped in markdown or has prose, extract just the JSON. Do not add fields."
            )

            # Execute call using Gemini SDK
            response = self.client.models.generate_content(
                model=self.sanitize_model,
                contents=[types.Content(role="user", parts=[types.Part.from_text(text=raw_content)])],
                config=types.GenerateContentConfig(
                    system_instruction=system_instr,
                    max_output_tokens=2048,
                    response_mime_type="application/json" # Forces valid JSON output
                )
            )

            # Extract and parse the response text
            parsed = json.loads(response.text)
            if isinstance(parsed, dict) and "trade_decisions" in parsed:
                return parsed
            
            return {"reasoning": "Malformed sanitized output", "trade_decisions": []}

        except Exception as se:
            logging.error("Sanitize failed: %s", se)
            return {"reasoning": f"Sanitization error: {str(se)}", "trade_decisions": []}