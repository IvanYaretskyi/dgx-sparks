# sparks: agent swarm on vLLM

One **orchestrator** model splits a task across up to N **agents** (default 8). The agents run
in parallel on a second vLLM server, which batches their requests into one GPU batch. The
orchestrator reviews the results, sends follow-up work only to the agents that need it, and
assembles the final answer.

```
task -> orchestrator: contract + assignments (files, scope, out of scope)
     -> agents 1..N in parallel (worker server)
     -> orchestrator review -> follow-ups to some agents (with the code they depend on)
     -> ... up to --rounds ...
     -> orchestrator: final answer (files written to runs/<ts>/final/)
```

## Files

| File | Purpose |
| --- | --- |
| `swarm.py` | The loop, the prompts, and a Rich full-screen display |
| `swarm_tui.py` | Same loop with a Textual display: scrollable tiles, zoom with keys `1`-`8`/`0`, `Esc` back, `q` quit |
| `config.py` | `SwarmConfig` and the `mac` / `spark` presets |
| `serve_mac.sh` | Two vllm-metal servers on an Apple Silicon Mac (Qwen3-14B orchestrator, Qwen3.5-9B workers) |
| `serve_spark.sh` | Two vLLM containers on one DGX Spark (Qwen3.8-27B orchestrator, Nemotron 3.5 Lightning workers). Untested starting values |

## Run

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

./serve_mac.sh start          # once; leave running. Also: status | stop. Logs in logs/
.venv/bin/python swarm_tui.py "Write a small Python CLI todo app with pytest tests"
.venv/bin/python swarm.py     --rounds 2 "..."          # Rich version
.venv/bin/python swarm_tui.py --preset spark "..."      # against the Spark servers
```

Options: `--agents N`, `--rounds R`, `--no-think` (faster orchestrator), `--think-agents`,
`--orch-url/--worker-url/--orch-model/--worker-model`. Use a terminal of at least ~150x40.

Each run is saved to `runs/<timestamp>/`: `task.md`, `contract.md`, each plan/review as JSON,
each agent's prompt and output per round, `final.md`, the extracted files in `final/`, and
`error.txt` if the run stopped early.

## Memory notes (Mac)

vLLM checks free memory at startup. With two servers on a 32 GB Mac, quit large apps first.
If a server fails with "To serve at least one request with the model's max seq len", lower
`ORCH_LEN` / `WORKER_LEN` or raise `ORCH_MEM` / `WORKER_MEM` (env vars of `serve_mac.sh`).
