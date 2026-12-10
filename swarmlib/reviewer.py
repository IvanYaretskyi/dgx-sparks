"""Deciding what happens to a finished agent: skip, auto-fix, or review by the orchestrator,
and applying the orchestrator's decisions."""
import asyncio
import json
from dataclasses import replace
from typing import Dict, List, Optional

from openai import APIConnectionError, APIStatusError, AsyncOpenAI

from config import SwarmConfig

from . import prompts
from .agent_runner import AgentRunner
from .llm import orchestrator_json
from .models import Assignment, Decision, Event, Pane
from .parsing import parse_decisions
from .scheduler import Scheduler
from .workspace import Workspace

NO_REVIEW = "was accepted without review because a review limit was reached"


def group_related(events: List[Event], assign: Dict[int, Assignment]) -> List[List[Event]]:
    """Group events whose agents depend on each other (see_agents); unrelated ones stay apart.
    Groups keep the order of their first event, so queue priority is preserved."""
    parent = {e.agent: e.agent for e in events}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for e in events:
        for j in assign[e.agent].see_agents:
            if j in parent:
                parent[find(e.agent)] = find(j)
    groups: Dict[int, List[Event]] = {}
    for e in events:
        groups.setdefault(find(e.agent), []).append(e)
    return list(groups.values())


class Reviewer:
    def __init__(self, cfg: SwarmConfig, ws: Workspace, client: AsyncOpenAI, sched: Scheduler,
                 runner: AgentRunner):
        self.cfg, self.ws, self.client, self.sched, self.runner = cfg, ws, client, sched, runner
        self.in_flight = 0  # orchestrator reviews running now
        self._slots = asyncio.Semaphore(cfg.orch_parallel)
        self._tile_busy = False  # the orchestrator tile is already streaming a review

    # ------------------------------------------------------------------ entry point
    def handle(self, batch: List[Event]) -> None:
        """Route a batch of finished agents; reviews run in the background."""
        for group in group_related(self._triage(batch), self.ws.assign):
            self.sched.spawn(self._review(group))

    def _triage(self, batch: List[Event]) -> List[Event]:
        """Settle what needs no orchestrator call; return the events that do need one."""
        ws = self.ws
        needs_review = []
        for ev in batch:
            a, w = ev.agent, ws.latest[ev.agent]
            if ws.frozen or ws.reviews_of.get(a, 0) >= self.cfg.max_agent_reviews:
                ws.accept(a, NO_REVIEW if ws.frozen or w.issues else "")
            elif w.issues and ws.autofix.get(a, 0) < self.cfg.max_autofix:
                ws.autofix[a] = ws.autofix.get(a, 0) + 1
                self.runner.start(self._fix_assignment(a, w.issues), remember=False)
            else:
                needs_review.append(ev)
        return needs_review

    def _fix_assignment(self, agent: int, issues: List[str]) -> Assignment:
        base = self.ws.assign[agent]
        prompt = prompts.AUTOFIX.format(problems="\n".join(f"- {p}" for p in issues), prompt=base.prompt)
        return replace(base, prompt=prompt)

    # ----------------------------------------------------------------------- review
    async def _review(self, events: List[Event]) -> None:
        ws, s, cfg = self.ws, self.ws.state, self.cfg
        async with self._slots:
            if ws.frozen:
                return self._accept_all(events)
            if s.reviews >= cfg.max_reviews:
                ws.freeze(f"review limit reached ({cfg.max_reviews})")
                return self._accept_all(events)
            s.reviews += 1
            k = s.reviews
            agents = sorted(e.agent for e in events)
            names = ", ".join(map(str, agents))
            for a in agents:
                ws.reviews_of[a] = ws.reviews_of.get(a, 0) + 1
            version = ws.contract_version
            prompt = prompts.REVIEW.format(
                task=s.task, contract=ws.contract, agents=names,
                work=ws.work_block(cfg.review_chars_per_agent, agents),
                others=ws.others_block(agents), dependencies=ws.dependencies_block(agents))
            for a in agents:
                ws.pending_notes.pop(a, None)  # they are in the prompt now
            review = await self._ask(prompt, f"review {k}: agents {names}")
            ws.save(f"review{k}.json", json.dumps(review, indent=2))
            self._commit(events, review, version)

    def _accept_all(self, events: List[Event]) -> None:
        for e in events:
            self.ws.accept(e.agent, NO_REVIEW)

    async def _ask(self, prompt: str, label: str) -> Optional[dict]:
        """Run the review call. Only one review at a time streams into the orchestrator tile."""
        s = self.ws.state
        pane = s.orch if not self._tile_busy else Pane("Orchestrator", "white")
        self._tile_busy = self._tile_busy or pane is s.orch
        self.in_flight += 1
        try:
            return await orchestrator_json(self.client, self.cfg, self.ws.orch_messages(prompt),
                                           prompts.REVIEW_SCHEMA, pane, label)
        except (APIStatusError, APIConnectionError) as e:
            pane.status = "error"
            self.ws.caveats.append(f"{label} failed: {e}")
            return None
        finally:
            self.in_flight -= 1
            if pane is s.orch:
                self._tile_busy = False

    # ----------------------------------------------------------------------- commit
    def _commit(self, events: List[Event], review: Optional[dict], version: int) -> None:
        """Apply a review. Every event needs a decision; one without it goes back to the queue."""
        ws = self.ws
        ws.state.notes = str((review or {}).get("notes", ""))
        update = str((review or {}).get("contract_update") or "").strip()
        if update:
            if version != ws.contract_version and any(e.requeues < 2 for e in events):
                # another review changed the contract meanwhile: decide again with the new one
                for e in events:
                    e.requeues += 1
                    ws.reviews_of[e.agent] -= 1
                    self.sched.push(e)
                return
            ws.set_contract(update)
        decisions = parse_decisions(review, ws.state.n)
        mine = {e.agent for e in events}
        for e in events:
            d = decisions.get(e.agent)
            if d is None and e.requeues < 2:  # not acknowledged: ask again with higher priority
                e.requeues += 1
                self.sched.push(e)
            elif d is None or d.verdict == "accept":
                ws.accept(e.agent, "was accepted without a decision from the orchestrator" if d is None else "")
            else:
                self._revise(d, own=True)
        for a, d in decisions.items():
            if a not in mine and d.verdict == "revise":
                self._revise(d, own=False)

    def _revise(self, d: Decision, own: bool) -> None:
        """Send an agent back to work. `own` means the decision was about this agent's own event."""
        ws, a = self.ws, d.agent
        if ws.frozen:
            if own:
                ws.accept(a, "needs a fix the orchestrator asked for, but a limit was reached before it could be applied")
            return
        base, new = ws.assign.get(a), d.assignment
        merged = Assignment(
            agent=a, title=new.title or (base.title if base else f"Part {a}"), prompt=new.prompt,
            files=new.files or (base.files if base else []),
            scope=new.scope or (base.scope if base else ""),
            out_of_scope=new.out_of_scope or (base.out_of_scope if base else ""),
            see_agents=new.see_agents or (base.see_agents if base else []))
        if not own and ws.status.get(a) in ("running", "awaiting"):
            # busy or waiting for its own review: the fix is shown to the orchestrator with that review
            ws.pending_notes.setdefault(a, []).append(merged.prompt)
            return
        self.runner.start(merged)
