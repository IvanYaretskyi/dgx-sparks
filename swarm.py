"""Agent swarm: one orchestrator model splits a task across N parallel agents, reviews
their work, sends improvements back to the agents that need them, and writes the
final answer. The agents all share one vLLM server, which batches their requests.

    python swarm.py "Build a small Flask todo API with tests"
    python swarm.py --agents 8 --rounds 3 --preset spark

How duplication is avoided: the orchestrator first writes a shared contract (files,
signatures, data formats) that every agent receives, and gives each agent the files it
owns plus an explicit scope and out-of-scope. In later rounds the script hands each
agent the latest code of the agents it depends on, so it can integrate with that code
instead of guessing it.

The screen shows the orchestrator on top and one tile per agent below, all streaming
live. Every run is saved to runs/<timestamp>/, with the final files in final/.
"""
import argparse
import asyncio
import json
import math
import re
import sys
import textwrap
import time
import traceback
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from openai import APIConnectionError, APIStatusError, AsyncOpenAI
from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from config import SAMPLING_NON_THINKING, SAMPLING_THINKING, SWARM_PRESETS, SwarmConfig

console = Console()
COLORS = ["cyan", "magenta", "green", "yellow", "blue", "red", "bright_cyan", "bright_magenta",
          "bright_green", "bright_yellow", "bright_blue", "bright_red"]

# ----------------------------------------------------------------------------- prompts
ORCH_SYSTEM = (
    "You are the orchestrator of a team of up to {n} AI agents that work in parallel. You do "
    "not write the solution yourself. You design it, split it into non-overlapping parts, "
    "review the agents' results, send targeted follow-up work, and finally assemble one "
    "answer. Agents cannot talk to each other: an agent only knows the task, the shared "
    "contract, its own assignment, and any other agents' code you explicitly give it.")

PLAN = """Task from the user:
<task>
{task}
</task>

Plan the work for at most {n} agents running at the same time. Work in this order:

1. Write the CONTRACT: the shared design every agent receives. It must contain
   - the complete list of files (or document sections) and what each one is for;
   - for code: every class and function that crosses a file boundary, with its exact signature, argument and return types, and which file defines it;
   - shared data formats, constant names, error handling, and how the program is started.
   Be concrete. Agents will follow the contract literally and will not see each other's code.

2. Split the work into assignments. Rules:
   - Each file (or section) is owned by exactly ONE agent. Never give the same file to two agents.
   - An agent writes only its own files. It imports everything else from the files named in the contract and must not re-implement it.
   - "scope": exactly what this agent must produce, naming the functions/classes it implements.
   - "out_of_scope": what this agent must NOT do because another agent owns it (name that agent and file).
   - "prompt": the detailed instructions: behaviour, edge cases, which contract items to use.
   - Do not create an "integrate/combine everything" agent: you assemble the final answer yourself.
   - Do not invent filler work (optimisation, extra features, documentation) the user did not ask for. If the task only needs 3 agents, use 3. Small tasks need few agents.
   - If tests are requested, one agent owns the test file and tests against the contract.
   - Titles have at most 5 words.

Reply with JSON only, in this form:
{{"contract": "...", "assignments": [{{"agent": 1, "title": "...", "files": ["..."], "scope": "...", "out_of_scope": "...", "prompt": "..."}}]}}"""

REVIEW = """Task from the user:
<task>
{task}
</task>

The shared contract:
<contract>
{contract}
</contract>

This is the review after round {r} of {rounds}. The latest work of each agent:

{work}

Check the work against the task and the contract: missing parts, bugs, parts that do not fit together (wrong names, signatures or data formats), duplicated code, and work outside an agent's scope. Then decide what happens next.
- If the work together fully and correctly solves the task, set "done" to true and give no assignments.
- Otherwise give follow-up assignments ONLY to agents whose files must change. Agents you leave out keep their current work. Usually only a few agents need another round.
- Keep each agent on the files it owns. Do not move work between agents unless a part is missing.
- In "prompt", list each concrete fix: what is wrong, where, and what it must be instead.
- In "see_agents", list the agents whose current code this agent must read to integrate correctly. The system attaches their code; do not copy code into the prompt.
- If the contract itself was wrong, put the corrected full contract in "contract_update"; otherwise leave it empty.
- "notes": one to three sentences on the overall state.

Reply with JSON only, in this form:
{{"done": false, "notes": "...", "contract_update": "", "assignments": [{{"agent": 2, "title": "...", "files": ["..."], "scope": "...", "out_of_scope": "...", "prompt": "...", "see_agents": [1]}}]}}"""

FINAL = """Task from the user:
<task>
{task}
</task>

The shared contract:
<contract>
{contract}
</contract>

The agents' final work:

{work}

Assemble the final answer from the agents' work.
- For code: output every file exactly once, complete, each in its own fenced code block with the file path on the line directly above the block, like `### path/to/file.py`. Fix integration bugs (names, imports, signatures) and remove duplicated definitions so each thing is defined in one file only. End with one short line saying how to run it.
- For other tasks: combine the parts into one coherent answer without repetition.
Address the user directly and do not describe how the team worked."""

WORKER_SYSTEM = (
    "You are one agent in a team of AI agents building one solution in parallel. You own only "
    "the files in your assignment. Other agents own the other files; use their code through "
    "the names in the contract and never re-implement it. Write complete, working code for "
    "your files. Put each file in its own fenced code block with its path on the line directly "
    "above it, like `### path/to/file.py`. No preamble and no summary.")

# Shared parts first so the worker server's prefix cache covers them for all agents.
WORKER = """Overall task (for context only):
<task>
{task}
</task>

Shared contract that all agents follow:
<contract>
{contract}
</contract>
{references}
You are agent {i}. Your assignment: "{title}"
Files you own: {files}
In scope: {scope}
Out of scope (owned by other agents, do not write this): {out_of_scope}
{previous}
Instructions:
{prompt}"""

REFERENCE = """
Current code of agent {j} ("{title}"), for reference only. Do not rewrite it; use it through its names:
<agent_{j}_code>
{code}
</agent_{j}_code>
"""

WORKER_PREVIOUS = """
Your previous version, which the orchestrator reviewed:
<previous_version>
{previous}
</previous_version>
Apply every fix in the instructions below and output your files again, complete. Returning the previous version unchanged is a failure.
"""

ASSIGNMENT_ITEM = {
    "type": "object",
    "properties": {"agent": {"type": "integer"}, "title": {"type": "string"},
                   "files": {"type": "array", "items": {"type": "string"}},
                   "scope": {"type": "string"}, "out_of_scope": {"type": "string"},
                   "prompt": {"type": "string"},
                   "see_agents": {"type": "array", "items": {"type": "integer"}}},
    "required": ["agent", "title", "files", "scope", "out_of_scope", "prompt"]}
PLAN_SCHEMA = {
    "type": "object",
    "properties": {"contract": {"type": "string"},
                   "assignments": {"type": "array", "items": ASSIGNMENT_ITEM}},
    "required": ["contract", "assignments"]}
REVIEW_SCHEMA = {
    "type": "object",
    "properties": {"done": {"type": "boolean"}, "notes": {"type": "string"},
                   "contract_update": {"type": "string"},
                   "assignments": {"type": "array", "items": ASSIGNMENT_ITEM}},
    "required": ["done", "notes", "assignments"]}


# ------------------------------------------------------------------------------ state
@dataclass
class Pane:
    """What one tile (an agent, or the orchestrator) shows."""
    name: str
    color: str
    title: str = ""
    status: str = "idle"       # idle | running | done | cut off | unchanged | error
    text: str = ""
    reasoning: str = ""
    tokens: int = 0
    t0: float = 0.0
    t1: float = 0.0

    def start(self, title: str) -> None:
        self.title, self.status, self.text, self.reasoning = title, "running", "", ""
        self.tokens, self.t0, self.t1 = 0, time.monotonic(), 0.0

    def rate(self) -> float:
        end = self.t1 or time.monotonic()
        return self.tokens / (end - self.t0) if self.t0 and end > self.t0 else 0.0


@dataclass
class Assignment:
    agent: int
    title: str
    prompt: str
    files: List[str] = field(default_factory=list)
    scope: str = ""
    out_of_scope: str = ""
    see_agents: List[int] = field(default_factory=list)


@dataclass
class Work:
    """An agent's latest output."""
    title: str
    files: List[str]
    text: str
    truncated: bool = False
    unchanged: bool = False


@dataclass
class SwarmState:
    task: str
    n: int
    rounds: int
    round: int = 0
    phase: str = "starting"
    notes: str = ""
    orch: Pane = field(default_factory=lambda: Pane("Orchestrator", "white"))
    agents: List[Pane] = field(default_factory=list)


# --------------------------------------------------------------------------- LLM calls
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


def _str_list(value) -> List[str]:
    if isinstance(value, str):
        value = [value]
    return [str(v).strip() for v in (value or []) if str(v).strip()]


def to_assignments(data: Optional[dict], n: int) -> List[Assignment]:
    out: Dict[int, Assignment] = {}
    for item in (data or {}).get("assignments") or []:
        if not isinstance(item, dict) or not str(item.get("prompt", "")).strip():
            continue
        try:
            agent = int(item.get("agent"))
        except (TypeError, ValueError):
            agent = 0
        if not 1 <= agent <= n or agent in out:  # invalid or duplicate id: use a free slot
            agent = next((a for a in range(1, n + 1) if a not in out), 0)
            if not agent:
                break
        see = []
        for j in item.get("see_agents") or []:
            try:
                if 1 <= int(j) <= n and int(j) != agent:
                    see.append(int(j))
            except (TypeError, ValueError):
                pass
        out[agent] = Assignment(
            agent=agent, title=str(item.get("title") or f"Part {agent}")[:40],
            prompt=str(item["prompt"]).strip(), files=_str_list(item.get("files")),
            scope=str(item.get("scope") or "").strip(),
            out_of_scope=str(item.get("out_of_scope") or "").strip(), see_agents=see)
    return [out[k] for k in sorted(out)]


def clip_middle(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    half = limit // 2
    return (text[:half] + "\n[... middle omitted by the system to save space; this is not a "
            "defect in the code ...]\n" + text[-half:])


def same_output(a: str, b: str) -> bool:
    norm = lambda s: re.sub(r"\s+", " ", s).strip()  # noqa: E731
    return norm(a) == norm(b)


# ----------------------------------------------------------------------------- display
STATUS_STYLE = {"idle": "dim", "running": "bold green", "done": "cyan", "cut off": "bold yellow",
                "unchanged": "yellow", "error": "bold red"}


def tail_lines(pane: Pane, width: int, height: int) -> Text:
    """The last `height` wrapped lines of a pane: reasoning dimmed, then the answer."""
    lines: List[Tuple[str, str]] = []
    for body, style in ((pane.reasoning[-6000:], "dim italic"), (pane.text[-6000:], "")):
        for para in body.splitlines() or ([""] if body else []):
            for line in textwrap.wrap(para, max(width, 10), replace_whitespace=False) or [""]:
                lines.append((line, style))
    out = Text()
    for k, (line, style) in enumerate(lines[-height:] if height > 0 else []):
        if k:
            out.append("\n")
        out.append(line, style=style)
    return out


def pane_panel(pane: Pane, width: int, height: int) -> Panel:
    sub = f"[{STATUS_STYLE.get(pane.status, '')}]{pane.status}[/]"
    if pane.tokens:
        sub += f" · {pane.tokens} tok · {pane.rate():.1f} tok/s"
    title = f"[bold {pane.color}]{pane.name}[/]" + (f" · {pane.title}" if pane.title else "")
    body = tail_lines(pane, width - 4, height - 2)
    return Panel(body, title=title, subtitle=sub, title_align="left", subtitle_align="right",
                 border_style=pane.color if pane.status == "running" else "grey37",
                 height=height, width=width)


def render(state: SwarmState) -> Group:
    w, h = console.size
    n = len(state.agents)
    cols = min(4, n)
    rows = math.ceil(n / cols)
    orch_h = max(6, h // 4)
    tile_h = max(5, (h - orch_h - 1) // rows)
    tile_w = w // cols

    running = [p for p in state.agents if p.status == "running"]
    total = sum(p.rate() for p in running)
    header = Text.assemble(
        (" SWARM ", "bold black on bright_white"), " ",
        (textwrap.shorten(state.task, max(20, w // 2)), "bold"),
        f"  ·  round {state.round}/{state.rounds}  ·  ", (state.phase, "bold yellow"),
        f"  ·  {len(running)} running  ·  {total:.0f} tok/s total")

    grid = Table.grid(padding=0)
    for _ in range(cols):
        grid.add_column(width=tile_w)
    for r in range(rows):
        cells = [pane_panel(p, tile_w, tile_h) for p in state.agents[r * cols:(r + 1) * cols]]
        grid.add_row(*cells)
    return Group(header, pane_panel(state.orch, w, orch_h), grid)


# --------------------------------------------------------------------------- main loop
FILE_BLOCK_RE = re.compile(
    r"^#{1,6}\s*`?([\w./\-]+\.[\w]+)`?\s*\n+```[\w+\-]*\n(.*?)\n```", re.MULTILINE | re.DOTALL)


def extract_files(markdown: str) -> Dict[str, str]:
    """Files written as '### path/file.ext' followed by a fenced code block."""
    files = {}
    for path, body in FILE_BLOCK_RE.findall(markdown):
        path = path.strip().lstrip("/")
        if ".." not in Path(path).parts:
            files[path] = body + "\n"
    return files


class Swarm:
    def __init__(self, cfg: SwarmConfig, state: SwarmState, run_dir: Path):
        self.cfg = cfg
        self.state = state
        self.run_dir = run_dir
        self.orch = AsyncOpenAI(base_url=cfg.orch_url, api_key="not-needed", timeout=1800, max_retries=0)
        self.workers = AsyncOpenAI(base_url=cfg.worker_url, api_key="not-needed", timeout=1800, max_retries=0)
        self.contract = ""
        self.latest: Dict[int, Work] = {}  # agent -> latest output

    def save(self, name: str, content: str) -> None:
        (self.run_dir / name).write_text(content)

    def orch_messages(self, user: str) -> List[dict]:
        return [{"role": "system", "content": ORCH_SYSTEM.format(n=self.state.n)},
                {"role": "user", "content": user}]

    def work_block(self, limit: int) -> str:
        parts = []
        for i in sorted(self.latest):
            w = self.latest[i]
            flags = []
            if w.truncated:
                flags.append("OUTPUT CUT OFF at the token limit: the end is missing")
            if w.unchanged:
                flags.append("UNCHANGED: the agent repeated its previous version")
            head = f'<agent id="{i}" title="{w.title}" files="{", ".join(w.files)}">'
            note = f"[system note: {'; '.join(flags)}]\n" if flags else ""
            parts.append(f"{head}\n{note}{clip_middle(w.text, limit) or '(no output)'}\n</agent>")
        return "\n\n".join(parts)

    def worker_prompt(self, a: Assignment) -> str:
        refs = ""
        for j in a.see_agents:
            if j in self.latest:
                refs += REFERENCE.format(j=j, title=self.latest[j].title,
                                         code=clip_middle(self.latest[j].text, self.cfg.reference_chars))
        previous = ""
        if a.agent in self.latest:
            previous = WORKER_PREVIOUS.format(
                previous=clip_middle(self.latest[a.agent].text, self.cfg.review_chars_per_agent))
        return WORKER.format(task=self.state.task, contract=self.contract or "(none)",
                             references=refs, i=a.agent, title=a.title,
                             files=", ".join(a.files) or "(see instructions)",
                             scope=a.scope or "(see instructions)",
                             out_of_scope=a.out_of_scope or "(anything not in scope)",
                             previous=previous, prompt=a.prompt)

    async def run_agent(self, a: Assignment) -> None:
        pane = self.state.agents[a.agent - 1]
        user = self.worker_prompt(a)
        messages = [{"role": "system", "content": WORKER_SYSTEM}, {"role": "user", "content": user}]
        pane.start(a.title)
        truncated = False
        try:
            text, truncated = await stream_chat(self.workers, self.cfg.worker_model, messages,
                                                self.cfg.worker_max_tokens, self.cfg.worker_thinking, pane)
            pane.status = "cut off" if truncated else "done"
        except (APIStatusError, APIConnectionError) as e:
            pane.status, pane.t1 = "error", time.monotonic()
            text = f"(agent failed: {e})"
            pane.text += "\n" + text
        prev = self.latest.get(a.agent)
        unchanged = prev is not None and same_output(prev.text, text)
        if unchanged:
            pane.status = "unchanged"
        self.latest[a.agent] = Work(a.title, a.files, text, truncated, unchanged)
        self.save(f"round{self.state.round}_agent{a.agent}.md",
                  f"# Agent {a.agent}: {a.title}\n\n## Prompt\n{user}\n\n## Output"
                  f"{' (cut off)' if truncated else ''}{' (unchanged)' if unchanged else ''}\n{text}\n")

    async def run_round(self, assignments: List[Assignment]) -> None:
        s = self.state
        s.round += 1
        s.phase = "agents working"
        active = {a.agent for a in assignments}
        for i, pane in enumerate(s.agents, 1):
            if i not in active and pane.status == "running":
                pane.status = "idle"
            elif i not in active and i in self.latest:
                pane.title = self.latest[i].title  # keep showing its last work
        await asyncio.gather(*(self.run_agent(a) for a in assignments))

    async def run(self) -> str:
        s, cfg = self.state, self.cfg
        self.save("task.md", s.task + "\n")

        # 1. plan: contract + non-overlapping assignments
        s.phase = "planning"
        plan = await orchestrator_json(self.orch, cfg, self.orch_messages(PLAN.format(task=s.task, n=s.n)),
                                       PLAN_SCHEMA, s.orch, "plan")
        self.save("round1_plan.json", json.dumps(plan, indent=2))
        self.contract = str((plan or {}).get("contract") or "").strip()
        self.save("contract.md", self.contract + "\n")
        assignments = to_assignments(plan, s.n)
        if not assignments:  # planning failed: one agent does the whole task
            assignments = [Assignment(1, "Whole task", s.task)]

        # 2-4. work, review, redistribute
        while True:
            await self.run_round(assignments)
            if s.round >= s.rounds:
                break
            s.phase = "reviewing"
            review = await orchestrator_json(
                self.orch, cfg,
                self.orch_messages(REVIEW.format(task=s.task, contract=self.contract, r=s.round,
                                                 rounds=s.rounds,
                                                 work=self.work_block(cfg.review_chars_per_agent))),
                REVIEW_SCHEMA, s.orch, f"review of round {s.round}")
            self.save(f"round{s.round + 1}_plan.json", json.dumps(review, indent=2))
            s.notes = str((review or {}).get("notes", ""))
            update = str((review or {}).get("contract_update") or "").strip()
            if update:
                self.contract = update
                self.save(f"contract_round{s.round + 1}.md", update + "\n")
            assignments = to_assignments(review, s.n)
            if not review or review.get("done") or not assignments:
                break

        # 5. final answer (no thinking: it is long and the decisions are already made)
        s.phase = "final answer"
        s.orch.start("final answer")
        final, truncated = await stream_chat(
            self.orch, cfg.orch_model,
            self.orch_messages(FINAL.format(task=s.task, contract=self.contract,
                                            work=self.work_block(cfg.review_chars_per_agent * 2))),
            cfg.final_max_tokens, False, s.orch)
        s.orch.status = "cut off" if truncated else "done"
        s.phase = "done"
        self.save("final.md", final + ("\n\n[final answer cut off at the token limit]\n" if truncated else "\n"))
        for path, body in extract_files(final).items():
            target = self.run_dir / "final" / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(body)
        return final


# --------------------------------------------------------------------------------- CLI
async def resolve_model(base_url: str, wanted: str) -> str:
    """Check the server is up; fall back to its first model if `wanted` isn't served."""
    client = AsyncOpenAI(base_url=base_url, api_key="not-needed", timeout=5, max_retries=0)
    try:
        ids = [m.id async for m in client.models.list()]
    except APIConnectionError:
        raise SystemExit(f"No vLLM server at {base_url}. Start it first (see serve_mac.sh / serve_spark.sh).")
    if wanted in ids:
        return wanted
    if not ids:
        raise SystemExit(f"{base_url} serves no models.")
    console.print(f"[yellow]{base_url} does not serve '{wanted}'; using '{ids[0]}'.[/]")
    return ids[0]


async def new_swarm(cfg: SwarmConfig, task: str) -> "Swarm":
    """Check both servers, then create the run directory and the swarm (shared by both UIs)."""
    cfg.orch_model = await resolve_model(cfg.orch_url, cfg.orch_model)
    cfg.worker_model = await resolve_model(cfg.worker_url, cfg.worker_model)
    state = SwarmState(task=task, n=cfg.n_agents, rounds=cfg.max_rounds,
                       agents=[Pane(f"Agent {i}", COLORS[(i - 1) % len(COLORS)]) for i in range(1, cfg.n_agents + 1)])
    run_dir = Path(cfg.runs_dir) / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    return Swarm(cfg, state, run_dir)


async def run_recorded(swarm: "Swarm") -> str:
    """Run the swarm; if it ends early (error, Ctrl-C, quit), write runs/<ts>/error.txt."""
    try:
        return await swarm.run()
    except BaseException as e:
        swarm.save("error.txt", f"stopped in phase '{swarm.state.phase}', round {swarm.state.round}\n\n"
                                + "".join(traceback.format_exception(e)))
        raise


def print_result(swarm: "Swarm", final: str, seconds: float) -> None:
    run_dir = swarm.run_dir
    console.rule(f"[bold]Final answer[/] · {swarm.state.round} round(s) · {seconds:.0f}s")
    console.print(Markdown(final))
    files = sorted(p.relative_to(run_dir / "final") for p in (run_dir / "final").rglob("*") if p.is_file()) \
        if (run_dir / "final").exists() else []
    console.rule(f"[dim]saved to {run_dir}" + (f" · {len(files)} file(s) in final/" if files else "") + "[/]")


async def main_async(cfg: SwarmConfig, task: str) -> None:
    swarm = await new_swarm(cfg, task)
    t0 = time.monotonic()
    with Live(get_renderable=lambda: render(swarm.state), console=console, screen=True,
              refresh_per_second=12, redirect_stdout=False):
        final = await run_recorded(swarm)
        await asyncio.sleep(1.5)  # leave the finished grid on screen for a moment
    print_result(swarm, final, time.monotonic() - t0)


def parse_cli(description: str) -> Tuple[SwarmConfig, str]:
    """Command-line options shared by swarm.py and swarm_tui.py."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("task", nargs="*", help="the task (asked interactively if omitted)")
    p.add_argument("--preset", choices=sorted(SWARM_PRESETS), default="mac")
    p.add_argument("--agents", type=int, help="maximum number of parallel agents (default 8)")
    p.add_argument("--rounds", type=int, help="maximum work/review rounds (default 3)")
    p.add_argument("--orch-url")
    p.add_argument("--orch-model")
    p.add_argument("--worker-url")
    p.add_argument("--worker-model")
    p.add_argument("--no-think", action="store_true", help="disable orchestrator reasoning (faster)")
    p.add_argument("--think-agents", action="store_true", help="enable reasoning for the agents")
    args = p.parse_args()

    cfg = replace(SWARM_PRESETS[args.preset])
    for key, attr in (("agents", "n_agents"), ("rounds", "max_rounds"), ("orch_url", "orch_url"),
                      ("orch_model", "orch_model"), ("worker_url", "worker_url"),
                      ("worker_model", "worker_model")):
        if getattr(args, key) is not None:
            setattr(cfg, attr, getattr(args, key))
    if args.no_think:
        cfg.orch_thinking = False
    cfg.worker_thinking = cfg.worker_thinking or args.think_agents
    if cfg.n_agents < 1 or cfg.max_rounds < 1:
        p.error("--agents and --rounds must be at least 1")

    task = " ".join(args.task).strip() or console.input("[bold]Task for the swarm:[/] ").strip()
    if not task:
        sys.exit("No task given.")
    return cfg, task


def main() -> None:
    cfg, task = parse_cli("Orchestrator + N parallel agents on two vLLM servers (Rich display).")
    try:
        asyncio.run(main_async(cfg, task))
    except KeyboardInterrupt:
        console.print("[yellow]Stopped.[/]")
    except (APIConnectionError, APIStatusError) as e:
        console.print(f"[red]Server error: {e}[/]")
        sys.exit(1)


if __name__ == "__main__":
    main()
