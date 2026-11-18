"""Streaming OpenAI-compatible LLM client supporting inline_state and tool_calling modes."""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

from voice_kit import now_nanoseconds

from .config import AgentConfig
from .prompts import STATE_DELIMITER
from .tools import TOOL_SCHEMAS, ToolExecutor


@dataclass
class LLMResult:
    """Result of one LLM turn."""

    spoken_reply: str
    state_update: dict[str, Any] | None = None
    first_reasoning_token_ns: int | None = None


def _pending_delimiter_suffix(text: str, delimiter: str = STATE_DELIMITER) -> int:
    """Return length of trailing suffix of text that is a non-empty prefix of delimiter."""
    max_check = min(len(text), len(delimiter) - 1)
    for length in range(max_check, 0, -1):
        if delimiter.startswith(text[-length:]):
            return length
    return 0


class LLMClient:
    """Streams chat completions from a local vLLM OpenAI-compatible server."""

    def __init__(self, config: AgentConfig) -> None:
        self.config = config
        self.endpoint = config.llm_base_url.rstrip("/") + "/chat/completions"

    def _post_stream(self, payload: dict[str, Any]) -> urllib.request.addinfourl:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.llm_api_key}",
            },
            method="POST",
        )
        return urllib.request.urlopen(req, timeout=60)

    def warmup(self) -> None:
        """Send a tiny warm-up request to vLLM before the first timed turn."""
        payload: dict[str, Any] = {
            "model": self.config.llm_model,
            "messages": [{"role": "user", "content": "Say ready."}],
            "max_tokens": 4,
            "temperature": 0.0,
            "seed": self.config.seed,
            "stream": True,
        }
        with self._post_stream(payload) as resp:
            for _ in resp:
                pass

    def generate_reply(
        self,
        messages: list[dict[str, Any]],
        on_first_token: Callable[[int], None],
        on_spoken_delta: Callable[[str], None],
        on_complete: Callable[[int], None],
        tool_executor: ToolExecutor | None = None,
    ) -> LLMResult:
        """Stream a reply, supporting inline_state or tool_calling mode."""
        if self.config.agent_mode == "tool_calling":
            return self._generate_with_tools(
                messages,
                on_first_token=on_first_token,
                on_spoken_delta=on_spoken_delta,
                on_complete=on_complete,
                tool_executor=tool_executor,
            )
        return self._generate_inline_state(
            messages,
            on_first_token=on_first_token,
            on_spoken_delta=on_spoken_delta,
            on_complete=on_complete,
        )

    def _base_payload(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.config.llm_model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "seed": self.config.seed,
            "stream": True,
        }
        if self.config.reasoning_effort:
            payload["reasoning_effort"] = self.config.reasoning_effort
        return payload

    def _iter_sse_deltas(
        self, payload: dict[str, Any]
    ):
        """Yield parsed choice delta dicts from an SSE stream."""
        with self._post_stream(payload) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                yield choices[0]

    def _generate_inline_state(
        self,
        messages: list[dict[str, Any]],
        on_first_token: Callable[[int], None],
        on_spoken_delta: Callable[[str], None],
        on_complete: Callable[[int], None],
    ) -> LLMResult:
        payload = self._base_payload(messages)
        first_token_seen = False
        first_reasoning_ns: int | None = None

        spoken_parts: list[str] = []
        pending_spoken = ""
        in_state_block = False
        state_buffer = ""

        for choice in self._iter_sse_deltas(payload):
            delta = choice.get("delta") or {}
            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
            if reasoning and first_reasoning_ns is None and not first_token_seen:
                first_reasoning_ns = now_nanoseconds()

            content = delta.get("content")
            if not content:
                continue

            if not first_token_seen:
                first_token_seen = True
                on_first_token(now_nanoseconds())

            if in_state_block:
                state_buffer += content
                continue

            pending_spoken += content
            if STATE_DELIMITER in pending_spoken:
                before, after = pending_spoken.split(STATE_DELIMITER, 1)
                if before:
                    spoken_parts.append(before)
                    on_spoken_delta(before)
                pending_spoken = ""
                in_state_block = True
                state_buffer += after
            else:
                hold = _pending_delimiter_suffix(pending_spoken)
                if hold < len(pending_spoken):
                    emit = pending_spoken[: len(pending_spoken) - hold]
                    pending_spoken = pending_spoken[len(pending_spoken) - hold :]
                    spoken_parts.append(emit)
                    on_spoken_delta(emit)

        if not first_token_seen:
            on_first_token(now_nanoseconds())

        if pending_spoken and not in_state_block:
            spoken_parts.append(pending_spoken)
            on_spoken_delta(pending_spoken)

        on_complete(now_nanoseconds())

        spoken_reply = "".join(spoken_parts).strip()
        state_update: dict[str, Any] | None = None
        if state_buffer.strip():
            try:
                parsed = json.loads(state_buffer.strip())
                if isinstance(parsed, dict):
                    state_update = parsed
            except json.JSONDecodeError:
                state_update = None

        return LLMResult(
            spoken_reply=spoken_reply,
            state_update=state_update,
            first_reasoning_token_ns=first_reasoning_ns,
        )

    def _generate_with_tools(
        self,
        messages: list[dict[str, Any]],
        on_first_token: Callable[[int], None],
        on_spoken_delta: Callable[[str], None],
        on_complete: Callable[[int], None],
        tool_executor: ToolExecutor | None,
        max_rounds: int = 4,
    ) -> LLMResult:
        convo = list(messages)
        first_token_seen = False
        first_reasoning_ns: int | None = None
        spoken_parts: list[str] = []

        for _ in range(max_rounds):
            payload = self._base_payload(convo)
            if tool_executor is not None:
                payload["tools"] = TOOL_SCHEMAS
                payload["tool_choice"] = "auto"

            tool_calls_acc: dict[int, dict[str, Any]] = {}
            finish_reason: str | None = None
            round_parts: list[str] = []

            for choice in self._iter_sse_deltas(payload):
                finish_reason = choice.get("finish_reason") or finish_reason
                delta = choice.get("delta") or {}

                reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                if reasoning and first_reasoning_ns is None and not first_token_seen:
                    first_reasoning_ns = now_nanoseconds()

                for tc in delta.get("tool_calls") or []:
                    idx = int(tc.get("index", 0))
                    entry = tool_calls_acc.setdefault(
                        idx,
                        {
                            "id": tc.get("id") or f"call_{idx}",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        },
                    )
                    if tc.get("id"):
                        entry["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        entry["function"]["arguments"] += fn["arguments"]

                content = delta.get("content")
                if content:
                    if not first_token_seen:
                        first_token_seen = True
                        on_first_token(now_nanoseconds())
                    round_parts.append(content)
                    spoken_parts.append(content)
                    on_spoken_delta(content)

            if tool_calls_acc and tool_executor is not None and finish_reason == "tool_calls":
                ordered_calls = [tool_calls_acc[k] for k in sorted(tool_calls_acc)]
                convo.append(
                    {
                        "role": "assistant",
                        "content": "".join(round_parts) or None,
                        "tool_calls": ordered_calls,
                    }
                )
                for call in ordered_calls:
                    fn_name = call["function"]["name"]
                    raw_args = call["function"]["arguments"] or "{}"
                    try:
                        parsed_args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        parsed_args = {}
                    result_str = tool_executor.execute(fn_name, parsed_args)
                    convo.append(
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "content": result_str,
                        }
                    )
                continue

            break

        if not first_token_seen:
            on_first_token(now_nanoseconds())
        on_complete(now_nanoseconds())

        return LLMResult(
            spoken_reply="".join(spoken_parts).strip(),
            state_update=None,
            first_reasoning_token_ns=first_reasoning_ns,
        )
