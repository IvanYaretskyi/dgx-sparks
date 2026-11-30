"""Configuration defaults for jetson_duo.

Defaults are tuned for a Jetson Orin Nano 8GB (JetPack 6.x): one vLLM server,
small context window, at most two concurrent sequences (one per agent).
"""
from dataclasses import dataclass, field
from typing import List


@dataclass
class ServerConfig:
    # 4-bit (AWQ / W4A16) Qwen3.5-4B checkpoint used in NVIDIA's Jetson vLLM recipes.
    model: str = "cyankiwi/Qwen3.5-4B-AWQ-4bit"
    # Name the client uses to address the model (decoupled from the HF repo id).
    served_name: str = "duo-qwen"
    # NVIDIA's prebuilt vLLM image for Jetson Orin (sm_87, includes CUDA/PyTorch).
    image: str = "ghcr.io/nvidia-ai-iot/vllm:latest-jetson-orin"
    container_name: str = "jetson-duo-vllm"
    host: str = "127.0.0.1"
    port: int = 8000

    # Orin Nano has 8GB *unified* memory shared by OS + CPU + GPU, and vLLM refuses to start
    # unless this fraction of 7.43GiB is free at launch. The weights alone take ~3.2GiB, so
    # below ~0.7 there's no room left for the KV cache. Free memory first (see README).
    gpu_memory_utilization: float = 0.75
    max_model_len: int = 4096
    max_num_seqs: int = 2               # two agents -> at most two live sequences
    max_num_batched_tokens: int = 1024  # smaller prefill chunks -> lower peak memory
    enforce_eager: bool = False         # True disables CUDA graphs: less memory, slower
    text_only: bool = True              # don't reserve memory for the vision encoder

    use_sudo: bool = False              # prefix docker commands with sudo
    hf_cache: str = "~/.cache/huggingface"
    startup_timeout: float = 1800.0     # first run pulls the image and downloads ~4GB
    keep_running: bool = False          # leave the container up when the program exits
    extra_args: List[str] = field(default_factory=list)
    log_path: str = "vllm_server.log"

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"


@dataclass
class DebateConfig:
    max_rounds: int = 2            # debate rounds after the independent opening answers
    max_tokens_per_turn: int = 512
    max_tokens_final: int = 768
    thinking: bool = False         # Qwen3.5 thinking mode (much slower on an Orin Nano)
    show_thinking: bool = False    # print reasoning tokens when thinking is on
    history_exchanges: int = 3     # earlier request/answer pairs the agents can see
    synthesizer: int = 0           # index of the agent that writes the final answer


# Qwen-recommended sampling settings (top_k is passed via extra_body for vLLM).
SAMPLING_NON_THINKING = dict(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.0)
SAMPLING_THINKING = dict(temperature=0.6, top_p=0.95, top_k=20, presence_penalty=0.0)
