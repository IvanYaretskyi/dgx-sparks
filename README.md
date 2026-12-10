# sparks: agent swarm on vLLM

One **orchestrator** model splits a task across up to N **agents** (default 8). The agents run
in parallel on a second vLLM server, which batches their requests into one GPU batch. There are
no rounds: each agent is reviewed as soon as it finishes, and the others keep working.

```
task -> orchestrator: contract + assignments (files, scope, out of scope)
     -> agents 1..N in parallel (worker server), each finishing on its own
     -> automatic check (syntax, expected files); a failure goes back to the agent directly
     -> event queue -> orchestrator reviews finished agents (related ones together)
        and must accept or revise each one; a revise re-runs that agent
     -> everything idle, or a limit reached -> orchestrator: final answer (runs/<ts>/final/)
```

The run ends when all agents are idle and nothing waits for review. These limits make sure it
always ends; after one, the swarm finishes with the best work so far and the final answer lists
the unresolved issues:

| Limit | Option | Default |
| --- | --- | --- |
| Reviews per agent | `--agent-reviews` | 3 |
| Reviews in total | `--max-reviews` | 15 |
| Stalled progress (unchanged agent runs in a row) | `--stall-limit` | 3 |
| Wall-clock deadline (seconds, after planning) | `--deadline` | 900 |

## Files

| File | Purpose |
| --- | --- |
| `swarm.py` | Entry point with the Rich full-screen display |
| `swarm_tui.py` | Entry point with a Textual display: scrollable tiles, zoom with keys `1`-`8`/`0`, `Esc` back, `q` quit |
| `config.py` | `SwarmConfig` and the `mac` / `spark` presets |
| `swarmlib/` | The swarm itself, one concern per module (see below) |
| `serve_mac.sh` | Two vllm-metal servers on an Apple Silicon Mac (Qwen3-14B orchestrator, Qwen3.5-9B workers) |
| `serve_spark.sh` | Two vLLM containers on one DGX Spark (Qwen3.8-27B orchestrator, Nemotron 3.5 Lightning workers). Untested starting values |

Modules in `swarmlib/`, in reading order:

| Module | Concern |
| --- | --- |
| `models.py` | Plain data types (`Assignment`, `Work`, `Event`, `Pane`, ...) |
| `prompts.py` | Prompt templates and JSON schemas |
| `parsing.py` | Model replies to typed objects; text helpers |
| `checks.py` | Automatic syntax and file checks of agent output |
| `llm.py` | Streaming chat calls and JSON requests to vLLM |
| `workspace.py` | Shared run state (ownership, latest work, budgets) and prompt context built from it |
| `scheduler.py` | Priority event queue and background tasks |
| `agent_runner.py` | One agent run |
| `reviewer.py` | Triage, orchestrator reviews, applying decisions |
| `engine.py` | The run: plan, work until quiet, final answer |
| `ui_rich.py`, `cli.py` | Rich display; options, server checks, run setup |

## Run

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

./serve_mac.sh start          # once; leave running. Also: status | stop. Logs in logs/
.venv/bin/python swarm_tui.py "Write a small Python CLI todo app with pytest tests"
.venv/bin/python swarm.py     --max-reviews 10 "..."    # Rich version
.venv/bin/python swarm_tui.py --preset spark "..."      # against the Spark servers
```

Options: `--agents N`, the limits above, `--orch-parallel K` (concurrent reviews of unrelated
agents; set the orchestrator's `--max-num-seqs` to at least K), `--no-think` (faster orchestrator),
`--think-agents`, `--orch-url/--worker-url/--orch-model/--worker-model`. Use a terminal of at least
~150x40.

Each run is saved to `runs/<timestamp>/`: `task.md`, `contract.md`, `plan.json`, each review as
`review<k>.json`, each agent run as `agent<i>_run<n>.md` (prompt and output), `final.md`, the
extracted files in `final/`, `issues.txt` if problems remain, and `error.txt` if the run stopped early.

## Memory notes (Mac)

vLLM checks free memory at startup. With two servers on a 32 GB Mac, quit large apps first.
If a server fails with "To serve at least one request with the model's max seq len", lower
`ORCH_LEN` / `WORKER_LEN` or raise `ORCH_MEM` / `WORKER_MEM` (env vars of `serve_mac.sh`).
