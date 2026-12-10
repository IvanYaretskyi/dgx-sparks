"""Talking to the vLLM servers: streaming a chat completion into a Pane, and asking for JSON."""
import json
import re
import time
from typing import List, Optional, Tuple

from openai import APIStatusError, AsyncOpenAI

from config import SAMPLING_NON_THINKING, SAMPLING_THINKING, SwarmConfig

from .models import Pane


def _reasoning_delta(delta) -> str:
    # vLLM has used both field names for parsed reasoning across versions.
    for key in ("reasoning_content", "reasoning"):
        val = getattr(delta, key, None)
        if val is None and getattr(delta, "model_extra", None):
            val = delta.model_extra.get(key)
        if val:
            return val
    return ""


async def stream_chat(client: AsyncOpenAI, model: str, messages: List[dict], max_tokens: int,
                      thinking: bool, pane: Pane, schema: Optional[dict] = None) -> Tuple[str, bool]:
    """Stream one chat completion into `pane`. Returns (answer text, hit the token limit)."""
    sampling = dict(SAMPLING_THINKING if thinking else SAMPLING_NON_THINKING)
    extra = {"top_k": sampling.pop("top_k"), "chat_template_kwargs": {"enable_thinking": thinking}}
    kwargs = {}
    if schema is not None:
        kwargs["response_format"] = {"type": "json_schema",
                                     "json_schema": {"name": "reply", "schema": schema}}
    stream = await client.chat.completions.create(
        model=model, messages=messages, max_tokens=max_tokens * (3 if thinking else 1),
        stream=True, stream_options={"include_usage": True, "continuous_usage_stats": True},
        extra_body=extra, **sampling, **kwargs)
    chars, truncated = 0, False
    try:
        async for chunk in stream:
            if chunk.usage:
                pane.tokens = chunk.usage.completion_tokens
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            r = _reasoning_delta(choice.delta)
            if r:
                pane.reasoning += r
                chars += len(r)
            if choice.delta.content:
                pane.text += choice.delta.content
                chars += len(choice.delta.content)
            if choice.finish_reason == "length":
                truncated = True
            if not chunk.usage:  # server without per-chunk usage: estimate
                pane.tokens = chars // 4
    finally:
        await stream.close()  # on cancellation this makes vLLM abort the request
    pane.t1 = time.monotonic()
    return pane.text, truncated


def parse_json(text: str) -> Optional[dict]:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


async def orchestrator_json(client: AsyncOpenAI, cfg: SwarmConfig, messages: List[dict],
                            schema: dict, pane: Pane, label: str) -> Optional[dict]:
    """Ask the orchestrator for JSON. Uses structured output if the server supports it,
    otherwise extracts JSON from plain text, with one retry."""
    use_schema: Optional[dict] = schema
    for attempt in range(3):
        pane.start(label if attempt == 0 else label + " (retry)")
        try:
            text, _ = await stream_chat(client, cfg.orch_model, messages, cfg.orch_max_tokens,
                                        cfg.orch_thinking, pane, use_schema)
        except APIStatusError as e:
            if use_schema is not None and e.status_code in (400, 422, 500, 501):
                use_schema = None  # server rejected structured output; ask for plain JSON
                continue
            raise
        data = parse_json(text)
        if data is not None:
            pane.status = "done"
            return data
        messages = messages + [{"role": "assistant", "content": text},
                               {"role": "user", "content": "That was not valid JSON. Reply with the JSON object only."}]
    pane.status = "error"
    return None
