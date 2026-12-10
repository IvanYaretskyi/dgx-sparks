"""One run, start to finish: plan, let agents work and be reviewed as they finish, final answer."""
import json
import time
from pathlib import Path

from openai import AsyncOpenAI

from config import SwarmConfig

from . import prompts
from .agent_runner import AgentRunner
from .checks import extract_files, syntax_problems
from .llm import orchestrator_json, stream_chat
from .models import Assignment, SwarmState
from .parsing import to_assignments
from .reviewer import Reviewer
from .scheduler import Scheduler
from .workspace import Workspace


class Swarm:
    def __init__(self, cfg: SwarmConfig, state: SwarmState, run_dir: Path):
        self.cfg = cfg
        self.state = state
        self.run_dir = run_dir
        self.ws = Workspace(cfg, state, run_dir)
        self.orch = AsyncOpenAI(base_url=cfg.orch_url, api_key="not-needed", timeout=1800, max_retries=0)
        self.workers = AsyncOpenAI(base_url=cfg.worker_url, api_key="not-needed", timeout=1800, max_retries=0)

    def save(self, name: str, content: str) -> None:
        self.ws.save(name, content)

    async def run(self) -> str:
        # The scheduler's queue must be created inside the running event loop.
        self.sched = Scheduler()
        self.runner = AgentRunner(self.cfg, self.ws, self.workers, self.sched)
        self.reviewer = Reviewer(self.cfg, self.ws, self.orch, self.sched, self.runner)
        self.save("task.md", self.state.task + "\n")

        assignments = await self._plan()
        self.t0 = time.monotonic()  # the deadline covers working and reviewing, not planning
        for a in assignments:
            self.runner.start(a)
        try:
            await self._work_until_quiet()
        finally:
            await self.sched.cancel_all()
        if self.sched.fatal is not None:  # a task failed just before everything went quiet
            raise self.sched.fatal
        self.ws.collect_unresolved()
        return await self._final_answer()

    async def _plan(self) -> list:
        """Contract plus non-overlapping assignments. If planning fails, one agent does everything."""
        s = self.state
        s.phase = "planning"
        plan = await orchestrator_json(self.orch, self.cfg,
                                       self.ws.orch_messages(prompts.PLAN.format(task=s.task, n=s.n)),
                                       prompts.PLAN_SCHEMA, s.orch, "plan")
        self.save("plan.json", json.dumps(plan, indent=2))
        self.ws.set_contract(str((plan or {}).get("contract") or "").strip())
        return to_assignments(plan, s.n) or [Assignment(1, "Whole task", s.task)]

    async def _work_until_quiet(self) -> None:
        """Turn finished-agent events into reviews until everything is idle or the deadline hits."""
        while True:
            if self.sched.fatal is not None:
                raise self.sched.fatal
            self._update_phase()
            if time.monotonic() - self.t0 > self.cfg.deadline_s:
                self.ws.freeze(f"the {self.cfg.deadline_s}s deadline was reached; unfinished agents were stopped")
                return
            if self.sched.idle():
                return
            batch = await self.sched.next_batch(wait=0.5, debounce=self.cfg.debounce_s)
            if batch:
                self.reviewer.handle(batch)

    def _update_phase(self) -> None:
        s = self.state
        running = sum(1 for p in s.agents if p.status == "running")
        if self.reviewer.in_flight:
            s.phase = f"reviewing · {running} agents running" if running else "reviewing"
        else:
            s.phase = "agents working" if running else "waiting"

    async def _final_answer(self) -> str:
        """No thinking: the answer is long and the decisions are already made."""
        s, cfg = self.state, self.cfg
        s.phase = "final answer"
        s.orch.start("final answer")
        final, truncated = await stream_chat(self.orch, cfg.orch_model,
                                             self.ws.orch_messages(self.ws.final_prompt()),
                                             cfg.final_max_tokens, False, s.orch)
        s.orch.status = "cut off" if truncated else "done"
        s.phase = "done"
        self.save("final.md", final + ("\n\n[final answer cut off at the token limit]\n" if truncated else "\n"))
        files = extract_files(final)
        for path, body in files.items():
            target = self.run_dir / "final" / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(body)
        problems = self.ws.caveats + syntax_problems(files)
        if problems:
            self.save("issues.txt", "\n".join(problems) + "\n")
        return final
