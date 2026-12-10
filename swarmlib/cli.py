"""Command line shared by both front ends: options, server checks, run setup and result output."""
import argparse
import sys
import traceback
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Tuple

from openai import APIConnectionError, AsyncOpenAI
from rich.markdown import Markdown

from config import SWARM_PRESETS, SwarmConfig

from .engine import Swarm
from .models import COLORS, Pane, SwarmState
from .ui_rich import console

# command-line option -> SwarmConfig field
OPTION_FIELDS = {
    "agents": "n_agents", "agent_reviews": "max_agent_reviews", "max_reviews": "max_reviews",
    "deadline": "deadline_s", "stall_limit": "stall_limit", "orch_parallel": "orch_parallel",
    "orch_url": "orch_url", "orch_model": "orch_model",
    "worker_url": "worker_url", "worker_model": "worker_model",
}
MIN_ONE = ("n_agents", "max_agent_reviews", "max_reviews", "deadline_s", "stall_limit", "orch_parallel")


def parse_cli(description: str) -> Tuple[SwarmConfig, str]:
    """Command-line options shared by swarm.py and swarm_tui.py."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("task", nargs="*", help="the task (asked interactively if omitted)")
    p.add_argument("--preset", choices=sorted(SWARM_PRESETS), default="mac")
    p.add_argument("--agents", type=int, help="maximum number of parallel agents (default 8)")
    p.add_argument("--agent-reviews", type=int, help="max orchestrator reviews per agent (default 3)")
    p.add_argument("--max-reviews", type=int, help="max orchestrator reviews in total (default 15)")
    p.add_argument("--deadline", type=int, help="seconds before unfinished agents are stopped (default 900)")
    p.add_argument("--stall-limit", type=int, help="stop reviewing after this many unchanged agent runs in a row (default 3)")
    p.add_argument("--orch-parallel", type=int, help="concurrent reviews of unrelated agents (default 1; needs orchestrator --max-num-seqs >= this)")
    p.add_argument("--orch-url")
    p.add_argument("--orch-model")
    p.add_argument("--worker-url")
    p.add_argument("--worker-model")
    p.add_argument("--no-think", action="store_true", help="disable orchestrator reasoning (faster)")
    p.add_argument("--think-agents", action="store_true", help="enable reasoning for the agents")
    args = p.parse_args()

    cfg = replace(SWARM_PRESETS[args.preset])
    for option, attr in OPTION_FIELDS.items():
        if getattr(args, option) is not None:
            setattr(cfg, attr, getattr(args, option))
    if args.no_think:
        cfg.orch_thinking = False
    cfg.worker_thinking = cfg.worker_thinking or args.think_agents
    if min(getattr(cfg, attr) for attr in MIN_ONE) < 1:
        p.error("--agents, --agent-reviews, --max-reviews, --deadline, --stall-limit and --orch-parallel must be at least 1")

    task = " ".join(args.task).strip() or console.input("[bold]Task for the swarm:[/] ").strip()
    if not task:
        sys.exit("No task given.")
    return cfg, task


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


async def new_swarm(cfg: SwarmConfig, task: str) -> Swarm:
    """Check both servers, then create the run directory and the swarm (shared by both UIs)."""
    cfg.orch_model = await resolve_model(cfg.orch_url, cfg.orch_model)
    cfg.worker_model = await resolve_model(cfg.worker_url, cfg.worker_model)
    state = SwarmState(task=task, n=cfg.n_agents, max_reviews=cfg.max_reviews,
                       agents=[Pane(f"Agent {i}", COLORS[(i - 1) % len(COLORS)]) for i in range(1, cfg.n_agents + 1)])
    run_dir = Path(cfg.runs_dir) / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    return Swarm(cfg, state, run_dir)


async def run_recorded(swarm: Swarm) -> str:
    """Run the swarm; if it ends early (error, Ctrl-C, quit), write runs/<ts>/error.txt."""
    try:
        return await swarm.run()
    except BaseException as e:
        swarm.save("error.txt", f"stopped in phase '{swarm.state.phase}', after {swarm.state.reviews} review(s)\n\n"
                                + "".join(traceback.format_exception(e)))
        raise


def print_result(swarm: Swarm, final: str, seconds: float) -> None:
    run_dir = swarm.run_dir
    console.rule(f"[bold]Final answer[/] · {swarm.state.reviews} review(s) · {seconds:.0f}s")
    console.print(Markdown(final))
    files = sorted(p.relative_to(run_dir / "final") for p in (run_dir / "final").rglob("*") if p.is_file()) \
        if (run_dir / "final").exists() else []
    console.rule(f"[dim]saved to {run_dir}" + (f" · {len(files)} file(s) in final/" if files else "") + "[/]")
