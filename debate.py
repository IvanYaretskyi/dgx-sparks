"""Peer-debate orchestration: independent answers -> cross-review rounds -> synthesis.

Both agents share one vLLM server. In each round both generate *concurrently*
(vLLM batches the two sequences, which costs little extra on a memory-bound GPU)
while the terminal shows them one after the other: the first agent streams live,
and the second agent's tokens are buffered and played back once the first finishes.
"""
import asyncio
import re
from typing import List, Optional, Sequence, Tuple

from openai import APIConnectionError, APIStatusError

from agents import LLM, Agent, Persona, TurnResult
from config import DebateConfig
from terminal import Display

OPENING = ("{history}[User] request:\n{request}\n\n"
           "Give your own answer. {other} is answering independently at the same time; "
           "you will compare answers next.")

ROUND = ("Round {r} of {n}. Compare {other}'s latest answer with yours. Briefly point out any "
         "errors or gaps in either answer, then give your current best answer.\n"
         "End with exactly one line: 'VERDICT: AGREE' if you and {other} now agree on the substance "
         "of the answer, otherwise 'VERDICT: DISAGREE'.")

SYNTHESIS = ("The discussion is over. Write the final answer to the user's original request. "
             "Combine the best parts of both answers, and use your own judgement on any remaining "
             "disagreement. Address the user directly. Don't describe the discussion and don't add a "
             "VERDICT line. If a real disagreement couldn't be resolved, mention it in one sentence "
             "at the end.")

VERDICT_RE = re.compile(r"VERDICT\s*:\s*\**\s*(AGREE|DISAGREE)", re.IGNORECASE)
VERDICT_LINE_RE = re.compile(r"^\W*VERDICT\s*:.*$", re.IGNORECASE | re.MULTILINE)


def parse_verdict(text: str) -> Optional[str]:
    found = VERDICT_RE.findall(text)
    return found[-1].upper() if found else None


def strip_verdict(text: str) -> str:
    return VERDICT_LINE_RE.sub("", text).strip()


def clip(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


class Debate:
    def __init__(self, llm: LLM, personas: Sequence[Persona], cfg: DebateConfig, display: Display):
        self.llm = llm
        self.cfg = cfg
        self.display = display
        a, b = personas
        self.agents = [Agent(a, b), Agent(b, a)]
        self.history: List[Tuple[str, str]] = []
        self.pending: List[str] = []
        self.finish_early = False
        self.task: Optional[asyncio.Task] = None

    # ------------------------------------------------------------ control API
    @property
    def busy(self) -> bool:
        return self.task is not None and not self.task.done()

    def submit(self, request: str) -> None:
        self.task = asyncio.create_task(self.handle(request))

    def interject(self, text: str) -> None:
        self.pending.append(text)
        self.display.info("   (queued: both agents will see this at the start of their next turn)")

    def request_final(self) -> None:
        self.finish_early = True
        self.display.info("   (will move to the final answer after the current turn)")

    async def stop(self) -> None:
        if self.busy:
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass

    def reset_history(self) -> None:
        self.history.clear()

    # ------------------------------------------------------------- main flow
    async def handle(self, request: str) -> None:
        """Run a request, report errors, then treat late interjections as a follow-up request."""
        while True:
            try:
                await self.run(request)
            except asyncio.CancelledError:
                self.pending.clear()
                self.display.warn("\n■ Discussion stopped.")
                return
            except APIConnectionError:
                self.display.error("Lost connection to the vLLM server. It may have crashed or run out "
                                   "of memory; check vllm_server.log.")
                return
            except APIStatusError as e:
                self.display.error(f"vLLM returned HTTP {e.status_code}: {clip(str(e.message), 400)}")
                return
            if not self.pending:
                return
            request = "\n".join(self.pending)
            self.pending.clear()
            self.display.info("Your message arrived after the discussion ended, so it's being treated "
                              "as a follow-up request.")

    async def run(self, request: str) -> str:
        cfg = self.cfg
        self.finish_early = False
        history = self._history_block()
        for ag in self.agents:
            ag.reset()
            ag.add_user(OPENING.format(history=history, request=request, other=ag.partner.name))

        last = await self._parallel_turn("opening answer")

        for r in range(1, cfg.max_rounds + 1):
            if self.finish_early:
                break
            notes = self._drain_interjections()
            for i, ag in enumerate(self.agents):
                ag.add_user(f"[{ag.partner.name}]:\n{last[1 - i]}{notes}\n\n"
                            + ROUND.format(r=r, n=cfg.max_rounds, other=ag.partner.name))
            last = await self._parallel_turn(f"round {r}/{cfg.max_rounds}")
            verdicts = [parse_verdict(t) for t in last]
            self.display.verdicts([(ag.persona, v) for ag, v in zip(self.agents, verdicts)])
            if all(v == "AGREE" for v in verdicts):
                self.display.info("   Both agents agree; writing the final answer.")
                break

        s = cfg.synthesizer
        writer = self.agents[s]
        notes = self._drain_interjections()
        writer.add_user(f"[{writer.partner.name}]:\n{last[1 - s]}{notes}\n\n{SYNTHESIS}")
        final = strip_verdict(await self._final_turn(writer))

        self.history.append((request, final))
        del self.history[: -max(cfg.history_exchanges, 0) or None]
        return final

    # --------------------------------------------------------------- helpers
    def _history_block(self) -> str:
        if not self.history or self.cfg.history_exchanges <= 0:
            return ""
        lines = ["Earlier in this session (context only):"]
        for q, a in self.history[-self.cfg.history_exchanges:]:
            lines.append(f"- User asked: {clip(q, 300)}\n  Final answer given: {clip(a, 600)}")
        return "\n".join(lines) + "\n\n"

    def _drain_interjections(self) -> str:
        if not self.pending:
            return ""
        msgs, self.pending = self.pending, []
        for m in msgs:
            self.display.user_note(m)
        return "".join(f"\n\n[User] (interjection): {m}" for m in msgs)

    async def _produce(self, agent: Agent, queue: asyncio.Queue, max_tokens: int) -> TurnResult:
        result = TurnResult()
        try:
            async for kind, payload in self.llm.stream(list(agent.messages), max_tokens, self.cfg.thinking):
                if kind == "done":
                    result = payload
                else:
                    await queue.put((kind, payload))
        except Exception as e:  # surfaced to the display coroutine
            await queue.put(("error", e))
            raise
        await queue.put(("end", None))
        return result

    async def _show(self, persona: Persona, queue: asyncio.Queue) -> None:
        text_w = self.display.agent_writer(persona)
        think_w = self.display.think_writer(persona)
        said_thinking = False
        while True:
            kind, payload = await queue.get()
            if kind == "end":
                break
            if kind == "error":
                raise payload
            if kind == "think":
                if self.cfg.show_thinking:
                    think_w.write(payload)
                elif not said_thinking:
                    said_thinking = True
                    self.display.info("  (thinking…)")
            elif kind == "text":
                think_w.close()
                text_w.write(payload)
        think_w.close()
        text_w.close()

    async def _parallel_turn(self, label: str) -> List[str]:
        queues = [asyncio.Queue() for _ in self.agents]
        tasks = [asyncio.create_task(self._produce(ag, q, self.cfg.max_tokens_per_turn))
                 for ag, q in zip(self.agents, queues)]
        try:
            for ag, q, t in zip(self.agents, queues, tasks):
                self.display.turn_header(ag.persona, label)
                await self._show(ag.persona, q)
                self.display.turn_stats(ag.persona, await t)
            texts = []
            for ag, t in zip(self.agents, tasks):
                text = t.result().text.strip() or "(no answer)"
                ag.add_assistant(text)
                texts.append(text)
            return texts
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _final_turn(self, agent: Agent) -> str:
        queue: asyncio.Queue = asyncio.Queue()
        task = asyncio.create_task(self._produce(agent, queue, self.cfg.max_tokens_final))
        try:
            self.display.final_header(agent.persona)
            w = self.display.final_writer()
            while True:
                kind, payload = await queue.get()
                if kind == "end":
                    break
                if kind == "error":
                    raise payload
                if kind == "text":
                    w.write(payload)
            w.close()
            result = await task
            self.display.final_footer()
            return result.text
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
