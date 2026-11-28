"""Claude chat models (langchain-anthropic, which wraps the official `anthropic` SDK).

Two tiers: `chat_model()` (Sonnet 5.5) writes answers and runs the tool loop;
`chat_model(fast=True)` (Haiku 5.5) does routing, grading, rewriting, grounding
checks and summaries. Notes that shape this file:
- Thinking is adaptive; depth is set with `effort` (low by default). No
  temperature is sent: these models reject non-default sampling settings.
- Sonnet 5.5 doesn't support forced tool choice, so structured output uses the
  API's JSON schema output (`with_structured_output(X, method=JSON)`), not a forced tool call.
- Responses can contain thinking blocks, so read text with `message.text`, never
  `str(message.content)`.
"""

from __future__ import annotations

from typing import Literal

from langchain_anthropic import ChatAnthropic

from app.config import get_settings

Effort = Literal["low", "medium", "high"]


def chat_model(
    *,
    streaming: bool = False,
    fast: bool = False,
    model: str | None = None,
    effort: Effort | None = None,
) -> ChatAnthropic:
    s = get_settings()
    return ChatAnthropic(
        model=model or (s.fast_model if fast else s.chat_model),
        api_key=s.anthropic_api_key,
        max_tokens=s.max_output_tokens,
        effort=effort or s.answer_effort,
        timeout=s.llm_timeout_s,
        max_retries=1,  # two attempts in total, then the node's fallback answer
        streaming=streaming,
    )


# Pass to with_structured_output: JSON schema output, not a forced tool call.
JSON = "json_schema"
