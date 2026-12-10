"""Plain data types shared by every other module. No behaviour beyond tiny helpers."""
import time
from dataclasses import dataclass, field
from typing import List, Optional

COLORS = ["cyan", "magenta", "green", "yellow", "blue", "red", "bright_cyan", "bright_magenta",
          "bright_green", "bright_yellow", "bright_blue", "bright_red"]

STATUS_STYLE = {"idle": "dim", "running": "bold green", "done": "cyan", "cut off": "bold yellow",
                "unchanged": "yellow", "error": "bold red"}


@dataclass
class Pane:
    """What one tile (an agent, or the orchestrator) shows. Written by the LLM layer, read by the UIs."""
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
    """What one agent must do: the files it owns and the instructions for it."""
    agent: int
    title: str
    prompt: str
    files: List[str] = field(default_factory=list)
    scope: str = ""
    out_of_scope: str = ""
    see_agents: List[int] = field(default_factory=list)  # agents whose code this one depends on


@dataclass
class Work:
    """An agent's latest output."""
    title: str
    files: List[str]
    text: str
    truncated: bool = False
    unchanged: bool = False
    failed: bool = False
    issues: List[str] = field(default_factory=list)  # problems found by the automatic check


@dataclass
class Event:
    """An agent finished a run and awaits a decision."""
    agent: int
    kind: str = "done"         # done | error
    requeues: int = 0


@dataclass
class Decision:
    """The orchestrator's verdict on one agent."""
    agent: int
    verdict: str               # accept | revise
    assignment: Optional[Assignment] = None


@dataclass
class SwarmState:
    """What the UIs display."""
    task: str
    n: int
    max_reviews: int
    reviews: int = 0
    phase: str = "starting"
    notes: str = ""
    orch: Pane = field(default_factory=lambda: Pane("Orchestrator", "white"))
    agents: List[Pane] = field(default_factory=list)
