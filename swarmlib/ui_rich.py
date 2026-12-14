"""Full-screen Rich display of a run: the orchestrator on top, one tile per agent below."""
import math
import textwrap
from typing import List, Tuple

from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .models import STATUS_STYLE, Pane, SwarmState

console = Console()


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
        f"  ·  review {state.reviews}/{state.max_reviews}  ·  ", (state.phase, "bold yellow"),
        f"  ·  {len(running)} running  ·  {total:.0f} tok/s total")

    grid = Table.grid(padding=0)
    for _ in range(cols):
        grid.add_column(width=tile_w)
    for r in range(rows):
        cells = [pane_panel(p, tile_w, tile_h) for p in state.agents[r * cols:(r + 1) * cols]]
        grid.add_row(*cells)
    return Group(header, pane_panel(state.orch, w, orch_h), grid)
