"""Configuration for the agent swarm (swarm.py / swarm_tui.py).

One orchestrator model plans, reviews and writes the final answer. The swarm agents all
share a second vLLM server, which batches their N parallel requests.
"""
from dataclasses import dataclass


@dataclass
class SwarmConfig:
    orch_url: str = "http://127.0.0.1:8001/v1"
    orch_model: str = "orchestrator"     # --served-model-name of the orchestrator server
    worker_url: str = "http://127.0.0.1:8002/v1"
    worker_model: str = "worker"         # --served-model-name of the worker server

    n_agents: int = 8                    # parallel agents (worker server needs --max-num-seqs >= this)
    # Stopping rules. The run normally ends when every agent is idle and nothing awaits review.
    # The limits below stop it from running forever; after a limit the swarm finishes with the
    # best work so far and lists the unresolved issues in the final answer.
    max_agent_reviews: int = 3           # orchestrator reviews per agent; later runs are accepted unreviewed
    max_reviews: int = 15                # orchestrator reviews in total
    deadline_s: int = 900                # wall-clock limit for working + reviewing (seconds)
    stall_limit: int = 3                 # consecutive agent runs with unchanged output before stopping reviews
    max_autofix: int = 1                 # per agent: re-runs triggered by a failed automatic check (no orchestrator)
    orch_parallel: int = 1               # concurrent orchestrator reviews of unrelated agents (server --max-num-seqs)
    debounce_s: float = 1.0              # wait this long after an agent finishes so simultaneous finishes share a review
    orch_max_tokens: int = 3072          # plan / review JSON (x3 when thinking)
    worker_max_tokens: int = 2048        # per agent, per run
    final_max_tokens: int = 6144         # final synthesis
    orch_thinking: bool = True           # reasoning for plan and review (the final answer never thinks)
    worker_thinking: bool = False        # reasoning mode for the agents
    review_chars_per_agent: int = 8000   # how much of each agent's output the orchestrator reads
    reference_chars: int = 6000          # how much of another agent's work an agent gets as reference
    runs_dir: str = "runs"


SWARM_PRESETS = {
    # Two vllm-metal servers on a 32 GB Apple Silicon Mac (see serve_mac.sh): Qwen3-14B
    # orchestrator with a 16K context, Qwen3.5-9B workers. 8 agents x 3000 chars is ~6K
    # tokens of review input, which leaves room for the prompt and the reply.
    "mac": SwarmConfig(
        review_chars_per_agent=3000,
        reference_chars=3000,
        worker_max_tokens=2048,
        final_max_tokens=4096,
    ),
    # Two vLLM containers on one DGX Spark (see serve_spark.sh). Replace the host with the
    # Spark's IP, or use an SSH tunnel and keep 127.0.0.1.
    "spark": SwarmConfig(
        orch_max_tokens=4096,
        worker_max_tokens=4096,
        final_max_tokens=12288,
        review_chars_per_agent=16000,
        reference_chars=12000,
    ),
}

# Qwen-recommended sampling settings (top_k is passed via extra_body for vLLM).
SAMPLING_NON_THINKING = dict(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.0)
SAMPLING_THINKING = dict(temperature=0.6, top_p=0.95, top_k=20, presence_penalty=0.0)
