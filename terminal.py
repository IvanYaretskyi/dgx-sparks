"""Terminal output: coloured, word-wrapped streaming that coexists with a live input prompt.

Tokens are emitted as complete lines (wrapped to the terminal width) rather than
character by character, so streamed text never collides with the input line
prompt_toolkit keeps at the bottom of the screen.
"""
import shutil

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
WHITE = "\033[97m"


class LineWriter:
    def __init__(self, display: "Display", prefix: str, style: str = ""):
        self.display = display
        self.prefix = prefix
        self.style = style
        self.buf = ""

    def _emit(self, line: str) -> None:
        self.display.out(f"{self.prefix}{self.display.c(self.style)}{line}{self.display.c(RESET)}")

    def write(self, text: str) -> None:
        self.buf += text
        width = self.display.width
        while True:
            nl = self.buf.find("\n")
            if 0 <= nl <= width:
                self._emit(self.buf[:nl])
                self.buf = self.buf[nl + 1:]
            elif len(self.buf) > width:
                cut = self.buf.rfind(" ", 0, width + 1)
                if cut <= 0:
                    cut = width
                self._emit(self.buf[:cut])
                self.buf = self.buf[cut:].lstrip(" ")
            else:
                break

    def close(self) -> None:
        if self.buf:
            self._emit(self.buf)
            self.buf = ""


class Display:
    def __init__(self, color: bool = True):
        self.color = color

    def c(self, code: str) -> str:
        return code if self.color else ""

    @property
    def width(self) -> int:
        return max(40, shutil.get_terminal_size((100, 24)).columns - 4)

    def out(self, s: str = "") -> None:
        print(s, flush=True)

    # ----------------------------------------------------------------- status
    def info(self, msg: str) -> None:
        self.out(f"{self.c(DIM)}{msg}{self.c(RESET)}")

    def warn(self, msg: str) -> None:
        self.out(f"{self.c(YELLOW)}{msg}{self.c(RESET)}")

    def error(self, msg: str) -> None:
        self.out(f"{self.c(RED)}{msg}{self.c(RESET)}")

    def banner(self, lines) -> None:
        self.out(f"{self.c(BOLD)}jetson-duo{self.c(RESET)}  two agents, one vLLM server")
        for line in lines:
            self.info("  " + line)
        self.out()

    # ----------------------------------------------------------------- agents
    def turn_header(self, persona, label: str) -> None:
        title = f"── {persona.name} · {label} "
        self.out()
        self.out(f"{self.c(persona.color + BOLD)}{title}{'─' * max(0, self.width - len(title))}{self.c(RESET)}")

    def agent_writer(self, persona) -> LineWriter:
        return LineWriter(self, f"{self.c(persona.color)}│{self.c(RESET)} ")

    def think_writer(self, persona) -> LineWriter:
        return LineWriter(self, f"{self.c(persona.color)}┆{self.c(RESET)} ", style=DIM)

    def turn_stats(self, persona, result) -> None:
        rate = result.completion_tokens / result.seconds if result.seconds else 0.0
        extra = "  · hit max tokens" if result.truncated else ""
        self.out(f"{self.c(persona.color)}╰{self.c(RESET)}{self.c(DIM)} "
                 f"{result.completion_tokens} tok · {result.seconds:.1f}s · {rate:.1f} tok/s{extra}{self.c(RESET)}")

    def verdicts(self, pairs) -> None:
        parts = []
        for persona, v in pairs:
            col = GREEN if v == "AGREE" else YELLOW
            parts.append(f"{persona.name}: {self.c(col)}{v or 'no verdict'}{self.c(RESET)}")
        self.out("   " + "  ·  ".join(parts))

    def user_note(self, text: str) -> None:
        self.out(f"{self.c(WHITE + BOLD)}[you → agents]{self.c(RESET)} {text}")

    def final_header(self, persona) -> None:
        title = f"══ Final answer (written by {persona.name}) "
        self.out()
        self.out(f"{self.c(WHITE + BOLD)}{title}{'═' * max(0, self.width - len(title))}{self.c(RESET)}")

    def final_writer(self) -> LineWriter:
        return LineWriter(self, "  ", style=WHITE)

    def final_footer(self) -> None:
        self.out(f"{self.c(WHITE + BOLD)}{'═' * self.width}{self.c(RESET)}")
        self.out()
