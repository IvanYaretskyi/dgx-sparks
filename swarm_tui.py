"""Textual front end for the agent swarm: same loop as swarm.py, different display.

    python swarm_tui.py "Write a small Python CLI todo app with pytest tests"
    python swarm_tui.py --preset spark --agents 8 --max-reviews 15 "..."

Keys: 1-8 zoom into an agent, 0 zooms into the orchestrator, Esc returns to the grid,
q quits (an unfinished run is aborted and logged to runs/<ts>/error.txt). Scroll any tile
with the mouse wheel; it stops following the live text until you scroll back to the bottom.
"""
import asyncio
import textwrap
import time
from typing import List, Optional

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Grid, VerticalScroll
from textual.widgets import Footer, Static

from swarmlib.cli import new_swarm, parse_cli, print_result, run_recorded
from swarmlib.engine import Swarm
from swarmlib.models import STATUS_STYLE, Pane

TAIL_CHARS = 12000  # how much of each pane's text a tile keeps (scroll-back)


class Tile(VerticalScroll):
    """One bordered, scrollable tile that mirrors a Pane (an agent or the orchestrator)."""

    ALLOW_MAXIMIZE = True

    def __init__(self, pane: Pane, **kwargs) -> None:
        super().__init__(**kwargs)
        self.pane = pane
        self.body = Static()
        self._last = None

    def compose(self) -> ComposeResult:
        yield self.body

    def sync(self) -> None:
        p = self.pane
        sig = (p.status, p.title, len(p.reasoning), len(p.text), p.tokens)
        if sig == self._last:
            return
        self._last = sig
        follow = self.is_vertical_scroll_end or self.max_scroll_y == 0

        text = Text()
        if p.reasoning:
            text.append(p.reasoning[-TAIL_CHARS:], style="dim italic")
            if p.text:
                text.append("\n\n")
        text.append(p.text[-TAIL_CHARS:])
        self.body.update(text)

        self.border_title = f"[bold {p.color}]{p.name}[/]" + (f" · {p.title}" if p.title else "")
        sub = f"[{STATUS_STYLE.get(p.status, '')}]{p.status}[/]"
        if p.tokens:
            sub += f" · {p.tokens} tok · {p.rate():.1f} tok/s"
        self.border_subtitle = sub
        self.styles.border = ("round", p.color if p.status == "running" else "#5f5f5f")
        if follow:
            self.call_after_refresh(self.scroll_end, animate=False)


class SwarmApp(App):
    CSS = """
    #header { height: 1; padding: 0 1; background: $boost; }
    #orch { height: 1fr; }
    #grid { height: 3fr; grid-gutter: 0; }
    Tile { border: round #5f5f5f; padding: 0 1; border-title-align: left; border-subtitle-align: right; }
    """
    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("escape", "unzoom", "Grid"),
        Binding("0", "zoom(0)", "Orchestrator"),
        *[Binding(str(i), f"zoom({i})", f"Agent {i}", show=(i == 1)) for i in range(1, 10)],
    ]

    def __init__(self, swarm: Swarm) -> None:
        super().__init__()
        self.swarm = swarm
        self.final: Optional[str] = None
        self.t0 = time.monotonic()
        self.tiles: List[Tile] = []

    def compose(self) -> ComposeResult:
        s = self.swarm.state
        self.header = Static(id="header")
        yield self.header
        self.orch_tile = Tile(s.orch, id="orch")
        yield self.orch_tile
        self.tiles = [Tile(p) for p in s.agents]
        with Grid(id="grid"):
            yield from self.tiles
        yield Footer()

    def on_mount(self) -> None:
        n = len(self.tiles)
        cols = min(4, n)
        grid = self.query_one("#grid", Grid)
        grid.styles.grid_size_columns = cols
        grid.styles.grid_size_rows = -(-n // cols)
        self.set_interval(1 / 12, self.refresh_view)
        self.run_worker(self.run_swarm(), exclusive=True)

    async def run_swarm(self) -> None:
        try:
            self.final = await run_recorded(self.swarm)
            self.notify(f"Done in {time.monotonic() - self.t0:.0f}s. Press q to see the final answer.",
                        timeout=30)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # server errors etc.: keep the screen, show what happened
            self.swarm.state.phase = "error"
            self.notify(f"{type(e).__name__}: {e}", severity="error", timeout=60)

    def refresh_view(self) -> None:
        s = self.swarm.state
        running = [p for p in s.agents if p.status == "running"]
        total = sum(p.rate() for p in running)
        self.header.update(Text.assemble(
            (" SWARM ", "bold black on bright_white"), " ",
            (textwrap.shorten(s.task, max(20, self.size.width // 2)), "bold"),
            f"  ·  review {s.reviews}/{s.max_reviews}  ·  ", (s.phase, "bold yellow"),
            f"  ·  {len(running)} running  ·  {total:.0f} tok/s total"))
        self.orch_tile.sync()
        for t in self.tiles:
            t.sync()

    def action_zoom(self, i: int) -> None:
        target = self.orch_tile if i == 0 else (self.tiles[i - 1] if i <= len(self.tiles) else None)
        if target is not None:
            self.screen.maximize(target, container=False)

    def action_unzoom(self) -> None:
        self.screen.minimize()


def main() -> None:
    cfg, task = parse_cli("Orchestrator + N parallel agents on two vLLM servers (Textual display).")
    swarm = asyncio.run(new_swarm(cfg, task))
    app = SwarmApp(swarm)
    app.run()
    if app.final is not None:
        print_result(swarm, app.final, time.monotonic() - app.t0)
    else:
        print(f"Run not finished; partial results in {swarm.run_dir}")


if __name__ == "__main__":
    main()
