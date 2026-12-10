"""Running one agent: call the worker server, check the result, report to the queue."""
import asyncio
import time

from openai import APIConnectionError, APIStatusError, AsyncOpenAI

from config import SwarmConfig

from . import prompts
from .checks import check_work
from .llm import stream_chat
from .models import Assignment, Event, Work
from .parsing import same_output
from .scheduler import Scheduler
from .workspace import Workspace


class AgentRunner:
    def __init__(self, cfg: SwarmConfig, ws: Workspace, client: AsyncOpenAI, sched: Scheduler):
        self.cfg, self.ws, self.client, self.sched = cfg, ws, client, sched

    def start(self, a: Assignment, remember: bool = True) -> None:
        """Run the agent in the background. `remember` makes `a` the agent's current assignment."""
        if remember:
            self.ws.assign[a.agent] = a
        self.sched.spawn(self.run(a))

    async def run(self, a: Assignment) -> None:
        ws, i = self.ws, a.agent
        pane = ws.state.agents[i - 1]
        user = ws.worker_prompt(a)
        messages = [{"role": "system", "content": prompts.WORKER_SYSTEM}, {"role": "user", "content": user}]
        ws.status[i] = "running"
        run_no = ws.next_run_no(i)
        pane.start(a.title)
        truncated = failed = False
        try:
            text, truncated = await stream_chat(self.client, self.cfg.worker_model, messages,
                                                self.cfg.worker_max_tokens, self.cfg.worker_thinking, pane)
            pane.status = "cut off" if truncated else "done"
        except (APIStatusError, APIConnectionError) as e:
            failed = True
            pane.status, pane.t1 = "error", time.monotonic()
            text = f"(agent failed: {e})"
            pane.text += "\n" + text
        except asyncio.CancelledError:  # deadline: keep what was written so far
            if i not in ws.latest and pane.text.strip():
                ws.latest[i] = Work(a.title, a.files, pane.text, truncated=True)
            pane.status, pane.t1 = "cut off", time.monotonic()
            raise
        prev = ws.latest.get(i)
        unchanged = prev is not None and same_output(prev.text, text)
        if unchanged:
            pane.status = "unchanged"
        work = Work(a.title, a.files, text, truncated, unchanged, failed)
        work.issues = check_work(work)
        ws.record_work(i, work)
        ws.save(f"agent{i}_run{run_no}.md",
                f"# Agent {i}: {a.title}\n\n## Prompt\n{user}\n\n## Output"
                f"{' (cut off)' if truncated else ''}{' (unchanged)' if unchanged else ''}\n{text}\n")
        self.sched.push(Event(i, "error" if failed else "done"))
