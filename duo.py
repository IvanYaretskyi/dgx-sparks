#!/usr/bin/env python3
"""jetson-duo: two collaborating AI agents on one vLLM server (Qwen3.5-4B, 4-bit) on a Jetson Orin Nano.

    python3 duo.py                      # start vLLM in Docker, then chat
    python3 duo.py --keep-server        # leave vLLM running on exit (fast restarts)
    python3 duo.py --once "question"    # single request, no interactive prompt
    python3 duo.py --server-url http://127.0.0.1:8000/v1   # use an already-running server
"""
import argparse
import asyncio
import shlex
import signal
import sys

from agents import DEFAULT_PERSONAS, LLM
from config import DebateConfig, ServerConfig
from debate import Debate
from terminal import BOLD, RESET, Display
from vllm_server import ServerError, VLLMServer, server_ready, served_models

HELP = """\
Commands
  /stop           stop the current discussion (Ctrl-C does the same)
  /final          skip the remaining rounds and write the final answer now
  /rounds N       debate rounds after the opening answers
  /tokens N       max tokens per agent turn
  /think on|off   Qwen thinking mode (better reasoning, much slower on the Nano)
  /show-thinking on|off
  /reset          forget earlier requests in this session
  /quit           exit (Ctrl-D also works)
Anything else you type is a new request when the agents are idle. While they're working,
it's an interjection that both agents see at the start of their next turn."""


def parse_args() -> argparse.Namespace:
    s, d = ServerConfig(), DebateConfig()
    p = argparse.ArgumentParser(description="Two collaborating agents served by one vLLM server.")
    g = p.add_argument_group("vLLM server")
    g.add_argument("--model", default=s.model, help="HF repo of the 4-bit checkpoint (default: %(default)s)")
    g.add_argument("--image", default=s.image, help="vLLM Docker image (default: %(default)s)")
    g.add_argument("--port", type=int, default=s.port)
    g.add_argument("--gpu-mem", type=float, default=s.gpu_memory_utilization,
                   help="fraction of unified memory vLLM may use (default: %(default)s)")
    g.add_argument("--max-model-len", type=int, default=s.max_model_len)
    g.add_argument("--eager", action="store_true", help="disable CUDA graphs (saves memory, slower)")
    g.add_argument("--allow-images", action="store_true",
                   help="keep the vision encoder's memory reservation (off by default)")
    g.add_argument("--vllm-arg", action="append", default=[], metavar="ARG",
                   help="extra argument for 'vllm serve' (repeatable), e.g. --vllm-arg=--swap-space=2")
    g.add_argument("--sudo", action="store_true", help="run docker via sudo")
    g.add_argument("--keep-server", action="store_true", help="don't stop the container on exit")
    g.add_argument("--server-url", help="use an existing OpenAI-compatible server instead of launching one")
    g.add_argument("--print-docker-cmd", action="store_true", help="print the docker command and exit")

    g = p.add_argument_group("debate")
    g.add_argument("--rounds", type=int, default=d.max_rounds, help="debate rounds (default: %(default)s)")
    g.add_argument("--max-tokens", type=int, default=d.max_tokens_per_turn,
                   help="max tokens per agent turn (default: %(default)s)")
    g.add_argument("--final-tokens", type=int, default=d.max_tokens_final)
    g.add_argument("--think", action="store_true", help="enable Qwen thinking mode")
    g.add_argument("--show-thinking", action="store_true", help="print reasoning tokens (implies --think)")
    g.add_argument("--once", metavar="TEXT", help="resolve one request and exit")
    g.add_argument("--no-color", action="store_true")
    return p.parse_args()


def build_configs(a: argparse.Namespace):
    scfg = ServerConfig(
        model=a.model, image=a.image, port=a.port, gpu_memory_utilization=a.gpu_mem,
        max_model_len=a.max_model_len, enforce_eager=a.eager, text_only=not a.allow_images,
        use_sudo=a.sudo, keep_running=a.keep_server, extra_args=a.vllm_arg)
    dcfg = DebateConfig(
        max_rounds=a.rounds, max_tokens_per_turn=a.max_tokens, max_tokens_final=a.final_tokens,
        thinking=a.think or a.show_thinking, show_thinking=a.show_thinking)
    return scfg, dcfg


def on_off(arg: str):
    return {"on": True, "off": False}.get(arg.strip().lower())


def handle_command(line: str, debate: Debate, display: Display) -> bool:
    """Process a /command. Returns False when the program should exit."""
    cmd, _, arg = line.partition(" ")
    cfg = debate.cfg
    if cmd in ("/quit", "/exit"):
        return False
    if cmd == "/help":
        display.out(HELP)
    elif cmd == "/final":
        debate.request_final() if debate.busy else display.info("Nothing running.")
    elif cmd in ("/rounds", "/tokens") and arg.strip().isdigit():
        if cmd == "/rounds":
            cfg.max_rounds = int(arg)
        else:
            cfg.max_tokens_per_turn = int(arg)
        display.info(f"{cmd[1:]} = {int(arg)} (applies from the next request)")
    elif cmd in ("/think", "/show-thinking") and on_off(arg) is not None:
        if cmd == "/think":
            cfg.thinking = on_off(arg)
        else:
            cfg.show_thinking = on_off(arg)
            cfg.thinking = cfg.thinking or cfg.show_thinking
        display.info(f"thinking={'on' if cfg.thinking else 'off'}, "
                     f"show-thinking={'on' if cfg.show_thinking else 'off'}")
    elif cmd == "/reset":
        debate.reset_history()
        display.info("Session history cleared.")
    else:
        display.warn(f"Unknown or malformed command: {line}   (try /help)")
    return True


async def interactive(debate: Debate, display: Display) -> None:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.formatted_text import ANSI
    from prompt_toolkit.patch_stdout import patch_stdout

    def prompt():
        label = "interject ›" if debate.busy else "you ›"
        return ANSI(f"{display.c(BOLD)}{label}{display.c(RESET)} ")

    session = PromptSession()
    with patch_stdout(raw=True):
        while True:
            try:
                line = (await session.prompt_async(prompt, refresh_interval=0.5)).strip()
            except KeyboardInterrupt:
                if debate.busy:
                    await debate.stop()
                    continue
                break
            except EOFError:
                break
            if not line:
                continue
            if line == "/stop":
                await debate.stop()
            elif line.startswith("/"):
                if not handle_command(line, debate, display):
                    break
            elif debate.busy:
                debate.interject(line)
            else:
                debate.submit(line)
        await debate.stop()


async def batch(debate: Debate, requests) -> None:
    for req in requests:
        req = req.strip()
        if req:
            await debate.handle(req)


def main() -> int:
    args = parse_args()
    scfg, dcfg = build_configs(args)
    display = Display(color=sys.stdout.isatty() and not args.no_color)

    if args.print_docker_cmd:
        print(shlex.join(VLLMServer(scfg).run_command()))
        return 0

    # Make `kill`/systemd stops run the cleanup in `finally` below.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

    server = None
    try:
        if args.server_url:
            base_url = args.server_url.rstrip("/")
            if not server_ready(base_url):
                raise ServerError(f"No OpenAI-compatible server answering at {base_url}")
            models = served_models(base_url)
            model = scfg.served_name if scfg.served_name in models else models[0]
        else:
            server = VLLMServer(scfg, status=display.info)
            server.start()
            server.wait_until_ready()
            base_url, model = scfg.base_url, scfg.served_name

        llm = LLM(base_url, model, scfg.max_model_len)
        debate = Debate(llm, DEFAULT_PERSONAS, dcfg, display)
        a, b = DEFAULT_PERSONAS
        display.banner([
            f"server: {base_url}   model: {model}",
            f"agents: {a.name} (builds) + {b.name} (checks)   rounds: {dcfg.max_rounds}   "
            f"thinking: {'on' if dcfg.thinking else 'off'}",
            "type a request, or /help",
        ])

        if args.once:
            asyncio.run(batch(debate, [args.once]))
        elif not sys.stdin.isatty():
            asyncio.run(batch(debate, sys.stdin.read().splitlines()))  # one request per line
        else:
            asyncio.run(interactive(debate, display))
        return 0
    except ServerError as e:
        display.error(str(e))
        return 1
    except KeyboardInterrupt:
        return 130
    finally:
        if server:
            server.stop()


if __name__ == "__main__":
    sys.exit(main())
