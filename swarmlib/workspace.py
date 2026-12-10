"""The shared state of one run (who owns what, latest work, budgets) and the prompt context
built from it. It makes no model calls and starts no tasks."""
from pathlib import Path
from typing import Dict, List, Optional

from config import SwarmConfig

from . import prompts
from .checks import extract_files
from .models import Assignment, SwarmState, Work
from .parsing import clip_middle


class Workspace:
    def __init__(self, cfg: SwarmConfig, state: SwarmState, run_dir: Path):
        self.cfg = cfg
        self.state = state
        self.run_dir = run_dir
        self.contract = ""
        self.contract_version = 0
        self.latest: Dict[int, Work] = {}  # agent -> latest output
        self.assign: Dict[int, Assignment] = {}  # agent -> current assignment
        self.status: Dict[int, str] = {}  # agent -> running | awaiting (review) | accepted
        self.run_counts: Dict[int, int] = {}  # agent -> runs so far
        self.reviews_of: Dict[int, int] = {}  # agent -> orchestrator reviews so far
        self.autofix: Dict[int, int] = {}  # agent -> re-runs caused by a failed automatic check
        self.pending_notes: Dict[int, List[str]] = {}  # fixes for an agent that was busy when decided
        self.caveats: List[str] = []  # unresolved issues, reported in the final answer
        self.frozen = False  # no more reviews or revisions (a stopping limit was reached)
        self.stall = 0  # consecutive agent runs with unchanged output

    # ------------------------------------------------------------------ bookkeeping
    def save(self, name: str, content: str) -> None:
        (self.run_dir / name).write_text(content)

    def set_contract(self, text: str) -> None:
        self.contract = text
        self.contract_version += 1
        self.save("contract.md" if self.contract_version == 1 else f"contract_v{self.contract_version}.md",
                  text + "\n")

    def next_run_no(self, agent: int) -> int:
        self.run_counts[agent] = self.run_counts.get(agent, 0) + 1
        return self.run_counts[agent]

    def record_work(self, agent: int, work: Work) -> None:
        """Store a finished run. Repeated unchanged output counts towards the stall limit."""
        self.latest[agent] = work
        self.status[agent] = "awaiting"
        self.stall = self.stall + 1 if work.unchanged else 0
        if self.stall >= self.cfg.stall_limit:
            self.freeze(f"no progress: {self.stall} agent runs in a row returned unchanged output")

    def accept(self, agent: int, why: str = "") -> None:
        self.status[agent] = "accepted"
        if why:
            self.caveats.append(f"Agent {agent} ({self.latest[agent].title}) {why}.")

    def freeze(self, reason: str) -> None:
        """Stop all further reviews and revisions; the run only winds down from here."""
        if not self.frozen:
            self.frozen = True
            self.caveats.append(reason)

    def collect_unresolved(self) -> None:
        """Add the problems still present in the agents' latest work to the caveats."""
        owners: Dict[str, List[int]] = {}
        for i, w in sorted(self.latest.items()):
            for p in w.issues:
                self.caveats.append(f"Agent {i} ({w.title}): {p}")
            for path in extract_files(w.text):
                owners.setdefault(path, []).append(i)
        for path, agents in owners.items():
            if len(agents) > 1:
                self.caveats.append(f"{path} was written by agents {', '.join(map(str, agents))}")

    # ----------------------------------------------------------------- prompt context
    def orch_messages(self, user: str) -> List[dict]:
        return [{"role": "system", "content": prompts.ORCH_SYSTEM.format(n=self.state.n)},
                {"role": "user", "content": user}]

    def work_block(self, limit: int, ids: Optional[List[int]] = None) -> str:
        """The latest work of `ids` (default: all agents), with system notes about problems."""
        parts = []
        for i in sorted(self.latest if ids is None else ids):
            w = self.latest.get(i)
            if w is None:
                continue
            flags = []
            if w.truncated:
                flags.append("OUTPUT CUT OFF at the token limit: the end is missing")
            if w.unchanged:
                flags.append("UNCHANGED: the agent repeated its previous version")
            flags += [f"AUTOMATIC CHECK FAILED: {p}" for p in w.issues]
            flags += [f"PENDING FIX from an earlier review: {n}" for n in self.pending_notes.get(i, [])]
            head = f'<agent id="{i}" title="{w.title}" files="{", ".join(w.files)}">'
            note = f"[system note: {'; '.join(flags)}]\n" if flags else ""
            parts.append(f"{head}\n{note}{clip_middle(w.text, limit) or '(no output)'}\n</agent>")
        return "\n\n".join(parts)

    def others_block(self, agents: List[int]) -> str:
        """One line per agent outside this review."""
        lines = []
        for j in sorted(self.assign):
            if j not in agents:
                a = self.assign[j]
                lines.append(f'- agent {j} "{a.title}" ({", ".join(a.files) or "no files"}): '
                             f"{self.status.get(j, 'not started')}")
        return "\n".join(lines) or "(none)"

    def dependencies_block(self, agents: List[int]) -> str:
        """Current code of agents outside this review that the reviewed agents depend on."""
        need = sorted({j for a in agents for j in self.assign[a].see_agents
                       if j not in agents and j in self.latest})
        return "".join(f'\nCode of agent {j}, which the finished agents depend on:\n<agent_{j}_code>\n'
                       f"{clip_middle(self.latest[j].text, self.cfg.reference_chars)}\n</agent_{j}_code>\n"
                       for j in need)

    def worker_prompt(self, a: Assignment) -> str:
        refs = "".join(
            prompts.REFERENCE.format(j=j, title=self.latest[j].title,
                                     code=clip_middle(self.latest[j].text, self.cfg.reference_chars))
            for j in a.see_agents if j in self.latest)
        previous = ""
        if a.agent in self.latest:
            previous = prompts.WORKER_PREVIOUS.format(
                previous=clip_middle(self.latest[a.agent].text, self.cfg.review_chars_per_agent))
        return prompts.WORKER.format(
            task=self.state.task, contract=self.contract or "(none)", references=refs, i=a.agent,
            title=a.title, files=", ".join(a.files) or "(see instructions)",
            scope=a.scope or "(see instructions)",
            out_of_scope=a.out_of_scope or "(anything not in scope)", previous=previous, prompt=a.prompt)

    def final_prompt(self) -> str:
        caveats = prompts.CAVEATS.format(items="\n".join(f"- {c}" for c in self.caveats)) if self.caveats else ""
        return prompts.FINAL.format(task=self.state.task, contract=self.contract, caveats=caveats,
                                    work=self.work_block(self.cfg.review_chars_per_agent * 2))
