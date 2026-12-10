"""Agent swarm, Rich display. One orchestrator model splits a task across N parallel agents,
reviews each agent as it finishes, and writes the final answer. See README.md and swarmlib/.

    python swarm.py "Build a small Flask todo API with tests"
    python swarm.py --agents 8 --max-reviews 15 --preset spark "..."

The screen shows the orchestrator on top and one tile per agent below, all streaming
live. Every run is saved to runs/<timestamp>/, with the final files in final/.
"""
import asyncio
import sys
import time

from openai import APIConnectionError, APIStatusError
from rich.live import Live

from config import SwarmConfig
from swarmlib.cli import new_swarm, parse_cli, print_result, run_recorded
from swarmlib.ui_rich import console, render


async def main_async(cfg: SwarmConfig, task: str) -> None:
    swarm = await new_swarm(cfg, task)
    t0 = time.monotonic()
    with Live(get_renderable=lambda: render(swarm.state), console=console, screen=True,
              refresh_per_second=12, redirect_stdout=False):
        final = await run_recorded(swarm)
        await asyncio.sleep(1.5)  # leave the finished grid on screen for a moment
    print_result(swarm, final, time.monotonic() - t0)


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
