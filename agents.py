"""Agent personas and a thin streaming client for the shared vLLM server."""
import time
from dataclasses import dataclass, field
from typing import AsyncIterator, Dict, List, Tuple

from openai import AsyncOpenAI

from config import SAMPLING_NON_THINKING, SAMPLING_THINKING

Message = Dict[str, str]

SHARED_RULES = """\
You are one of two AI agents, {me} and {other}, working together to resolve the user's request.
How the collaboration works:
- First you each answer independently. Then you read each other's answers and discuss for a few rounds. Finally one of you writes the answer the user sees.
- Messages from your partner start with [{other}]. Messages from the user start with [User]. The user may interrupt at any time, and their instructions take priority.
- Be concise: aim for under 250 words per turn. Use short paragraphs or lists.
- When you critique, be specific: say which claim is wrong and why.
- Change your answer when your partner is right. Defend it with reasons when they are wrong. Never agree just to be polite.
"""


@dataclass
class Persona:
    name: str
    color: str          # ANSI colour code used by the terminal display
    strengths: str

    def system_prompt(self, other: "Persona") -> str:
        return (SHARED_RULES.format(me=self.name, other=other.name)
                + f"\nYour role, {self.name}: {self.strengths}")


DEFAULT_PERSONAS = (
    Persona("Ada", "\033[96m",
            "build the solution. Aim for a complete, well-structured answer that tackles the request head-on."),
    Persona("Boole", "\033[95m",
            "check the solution. Test claims and calculations, look for mistakes, missing cases, hidden "
            "assumptions and simpler alternatives."),
)


@dataclass
class TurnResult:
    text: str = ""
    reasoning: str = ""
    completion_tokens: int = 0
    seconds: float = 0.0
    truncated: bool = False


class LLM:
    """Streams chat completions from the vLLM OpenAI-compatible endpoint."""

    def __init__(self, base_url: str, model: str, context_len: int):
        self.client = AsyncOpenAI(base_url=base_url, api_key="not-needed", timeout=900, max_retries=0)
        self.model = model
        self.context_len = context_len

    @staticmethod
    def _reasoning_delta(delta) -> str:
        # vLLM has used both field names for parsed reasoning across versions.
        for key in ("reasoning_content", "reasoning"):
            val = getattr(delta, key, None)
            if val is None and getattr(delta, "model_extra", None):
                val = delta.model_extra.get(key)
            if val:
                return val
        return ""

    def fit_to_context(self, messages: List[Message], max_tokens: int) -> List[Message]:
        """Cheap guard: if the conversation is too long (approx. 3 chars/token), blank out the oldest
        middle turns. The structure stays valid, and the system prompt, request and latest turns survive."""
        budget_chars = (self.context_len - max_tokens - 256) * 3
        msgs = [dict(m) for m in messages]
        i = 2  # keep [0]=system, [1]=first user message (contains the request)
        while sum(len(m["content"]) for m in msgs) > budget_chars and i < len(msgs) - 2:
            msgs[i]["content"] = "[earlier turn omitted for length]"
            i += 1
        return msgs

    async def stream(self, messages: List[Message], max_tokens: int, thinking: bool
                     ) -> AsyncIterator[Tuple[str, object]]:
        """Yields ("think", str), ("text", str), and finally ("done", TurnResult)."""
        s = dict(SAMPLING_THINKING if thinking else SAMPLING_NON_THINKING)
        top_k = s.pop("top_k")
        if thinking:
            max_tokens *= 3  # reasoning tokens come out of the same budget
        result = TurnResult()
        t0 = time.monotonic()
        stream = await self.client.chat.completions.create(
            model=self.model,
            messages=self.fit_to_context(messages, max_tokens),
            max_tokens=max_tokens,
            stream=True,
            stream_options={"include_usage": True},
            extra_body={"top_k": top_k, "chat_template_kwargs": {"enable_thinking": thinking}},
            **s,
        )
        try:
            async for chunk in stream:
                if chunk.usage:
                    result.completion_tokens = chunk.usage.completion_tokens
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                r = self._reasoning_delta(choice.delta)
                if r:
                    result.reasoning += r
                    yield "think", r
                if choice.delta.content:
                    result.text += choice.delta.content
                    yield "text", choice.delta.content
                if choice.finish_reason == "length":
                    result.truncated = True
        finally:
            await stream.close()  # on cancellation this makes vLLM abort the request
        result.seconds = time.monotonic() - t0
        yield "done", result


@dataclass
class Agent:
    persona: Persona
    partner: Persona
    messages: List[Message] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.persona.name

    def reset(self) -> None:
        self.messages = [{"role": "system", "content": self.persona.system_prompt(self.partner)}]

    def add_user(self, content: str) -> None:
        # Merge consecutive user messages so roles keep alternating for the chat template.
        if self.messages and self.messages[-1]["role"] == "user":
            self.messages[-1]["content"] += "\n\n" + content
        else:
            self.messages.append({"role": "user", "content": content})

    def add_assistant(self, content: str) -> None:
        self.messages.append({"role": "assistant", "content": content})
