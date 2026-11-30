"""Start, monitor and stop a vLLM OpenAI-compatible server in NVIDIA's Jetson container."""
import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from collections import deque
from typing import Callable, List, Optional

from config import ServerConfig


class ServerError(RuntimeError):
    pass


def server_ready(base_url: str, served_name: Optional[str] = None, timeout: float = 2.0) -> bool:
    """True if an OpenAI-compatible server answers /models (optionally serving `served_name`)."""
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/models", timeout=timeout) as r:
            if r.status != 200:
                return False
            data = json.loads(r.read().decode())
    except (urllib.error.URLError, ConnectionError, OSError, ValueError):
        return False
    if served_name is None:
        return True
    return any(m.get("id") == served_name for m in data.get("data", []))


def served_root(base_url: str, served_name: str) -> Optional[str]:
    """The underlying model path vLLM reports for `served_name` (its 'root' field), if any."""
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/models", timeout=3) as r:
            for m in json.loads(r.read().decode()).get("data", []):
                if m.get("id") == served_name:
                    return m.get("root")
    except Exception:
        pass
    return None


def served_models(base_url: str) -> List[str]:
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/models", timeout=3) as r:
            return [m["id"] for m in json.loads(r.read().decode()).get("data", [])]
    except Exception:
        return []


class VLLMServer:
    def __init__(self, cfg: ServerConfig, status: Callable[[str], None] = print):
        self.cfg = cfg
        self.status = status
        self.owned = False  # True only if *we* started the container
        self._log_proc: Optional[subprocess.Popen] = None
        self._log_file = None

    # ---------------------------------------------------------------- helpers
    def _docker(self) -> List[str]:
        return (["sudo"] if self.cfg.use_sudo else []) + ["docker"]

    def _run(self, *args: str, check: bool = False, capture: bool = True) -> subprocess.CompletedProcess:
        return subprocess.run(self._docker() + list(args), check=check,
                              capture_output=capture, text=True)

    def run_command(self) -> List[str]:
        """The full `docker run ... vllm serve ...` command."""
        c = self.cfg
        hf_cache = os.path.expanduser(c.hf_cache)
        # Persist vLLM's torch.compile cache and Triton's kernel cache on the host, so
        # restarts skip most of the multi-minute compile/autotune step.
        vllm_cache = os.path.expanduser("~/.cache/vllm")
        triton_cache = os.path.expanduser("~/.triton")
        for d in (hf_cache, vllm_cache, triton_cache):
            os.makedirs(d, exist_ok=True)
        cmd = self._docker() + [
            "run", "-d", "--rm",
            "--name", c.container_name,
            "--runtime=nvidia",
            "--network", "host",
            "--ipc=host",
            "-v", f"{hf_cache}:/root/.cache/huggingface",
            "-v", f"{vllm_cache}:/root/.cache/vllm",
            "-v", f"{triton_cache}:/root/.triton",
        ]
        if os.environ.get("HF_TOKEN"):
            cmd += ["-e", "HF_TOKEN"]
        cmd += [
            c.image,
            "vllm", "serve", c.model,
            "--served-model-name", c.served_name,
            "--host", c.host,
            "--port", str(c.port),
            "--gpu-memory-utilization", str(c.gpu_memory_utilization),
            "--max-model-len", str(c.max_model_len),
            "--max-num-seqs", str(c.max_num_seqs),
            "--max-num-batched-tokens", str(c.max_num_batched_tokens),
            "--enable-prefix-caching",      # agents re-send a growing shared prefix every turn
            "--reasoning-parser", "qwen3",  # split <think> output into reasoning_content
        ]
        if c.enforce_eager:
            cmd.append("--enforce-eager")
        if c.text_only:
            cmd += ["--limit-mm-per-prompt", json.dumps({"image": 0, "video": 0})]
        cmd += c.extra_args
        return cmd

    def _container_running(self) -> bool:
        r = self._run("inspect", "-f", "{{.State.Running}}", self.cfg.container_name)
        return r.returncode == 0 and r.stdout.strip() == "true"

    def _log_tail(self, n: int = 40) -> str:
        try:
            with open(self.cfg.log_path, "r", errors="replace") as f:
                return "".join(deque(f, maxlen=n))
        except OSError:
            return "(no log captured)"

    # -------------------------------------------------------------- lifecycle
    def start(self) -> None:
        c = self.cfg
        if server_ready(c.base_url, c.served_name):
            if served_root(c.base_url, c.served_name) in (c.model, None):
                self.status(f"Reusing vLLM server already running at {c.base_url}")
                return
            # A kept-alive server is running a different model (e.g. after --model changed).
            self.status("Running server has a different model; restarting it ...")
            self._run("stop", "-t", "10", c.container_name)
            time.sleep(2)
        other = served_models(c.base_url)
        if other:
            raise ServerError(
                f"Port {c.port} is already serving {other}, not '{c.served_name}'. "
                f"Stop that server or use --port.")

        if shutil.which("docker") is None:
            raise ServerError("docker not found. JetPack ships it; install with: sudo apt install docker.io")
        info = self._run("info")
        if info.returncode != 0:
            hint = ("Permission denied talking to Docker. Either run with --sudo, or add yourself "
                    "to the docker group once:  sudo usermod -aG docker $USER  (then log out/in)")
            raise ServerError(hint if "permission denied" in info.stderr.lower() else info.stderr.strip())
        if "nvidia" not in info.stdout.lower():
            self.status("Warning: Docker doesn't list an 'nvidia' runtime; the GPU may not be visible.")

        # Pull the image up front with visible progress; otherwise `docker run -d` pulls silently.
        if self._run("image", "inspect", c.image).returncode != 0:
            self.status(f"Pulling {c.image} (first run only, several GB) ...")
            if subprocess.run(self._docker() + ["pull", c.image]).returncode != 0:
                raise ServerError("docker pull failed; see the output above.")

        # Remove a stale container with our name (e.g. left by a crash).
        self._run("rm", "-f", c.container_name)

        self.status(f"Starting vLLM container ({c.image}) serving {c.model} ...")
        r = subprocess.run(self.run_command(), capture_output=True, text=True)
        if r.returncode != 0:
            raise ServerError(f"docker run failed:\n{r.stderr.strip()}")
        self.owned = True

        # Mirror container logs to a file for debugging (and for progress lines).
        self._log_file = open(c.log_path, "w")
        self._log_proc = subprocess.Popen(
            self._docker() + ["logs", "-f", c.container_name],
            stdout=self._log_file, stderr=subprocess.STDOUT)

    def wait_until_ready(self) -> None:
        c = self.cfg
        t0 = time.monotonic()
        last_line = ""
        while True:
            if server_ready(c.base_url, c.served_name):
                self.status(f"vLLM ready after {time.monotonic() - t0:.0f}s  (log: {c.log_path})")
                return
            if self.owned and not self._container_running():
                self.owned = False  # it's gone (--rm), so nothing to stop or keep
                raise ServerError(
                    "vLLM container exited during startup. Last log lines:\n"
                    + self._log_tail()
                    + "\nIf this is out-of-memory: try --gpu-mem 0.6, --max-model-len 4096 or --eager.")
            if time.monotonic() - t0 > c.startup_timeout:
                raise ServerError(f"vLLM not ready after {c.startup_timeout:.0f}s; see {c.log_path}")
            tail = self._log_tail(1).strip()
            if tail and tail != last_line:
                last_line = tail
                self.status(f"  [vllm] {tail[:150]}")
            time.sleep(3)

    def stop(self) -> None:
        if self.owned and not self.cfg.keep_running:
            self.status("Stopping vLLM container ...")
            self._run("stop", "-t", "10", self.cfg.container_name)
            self.owned = False
        elif self.owned:
            self.status(f"Leaving vLLM running (container '{self.cfg.container_name}'); "
                        "next start will reuse it.")
        if self._log_proc and self._log_proc.poll() is None:
            self._log_proc.terminate()
        if self._log_file:
            self._log_file.close()
            self._log_file = None
