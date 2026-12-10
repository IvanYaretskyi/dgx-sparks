"""Automatic, model-free checks of agent output: file extraction and syntax."""
import re
from pathlib import Path
from typing import Dict, List

from .models import Work

FILE_BLOCK_RE = re.compile(
    r"^#{1,6}\s*`?([\w./\-]+\.[\w]+)`?\s*\n+```[\w+\-]*\n(.*?)\n```", re.MULTILINE | re.DOTALL)


def extract_files(markdown: str) -> Dict[str, str]:
    """Files written as '### path/file.ext' followed by a fenced code block."""
    files = {}
    for path, body in FILE_BLOCK_RE.findall(markdown):
        path = path.strip().lstrip("/")
        if ".." not in Path(path).parts:
            files[path] = body + "\n"
    return files


def syntax_problems(files: Dict[str, str]) -> List[str]:
    """Python files that do not compile. Cheap and objective, so no model is needed for it."""
    problems = []
    for path, body in sorted(files.items()):
        if path.endswith(".py"):
            try:
                compile(body, path, "exec")
            except SyntaxError as e:
                problems.append(f"{path}: syntax error on line {e.lineno}: {e.msg}")
    return problems


def check_work(w: Work) -> List[str]:
    """Automatic check of one agent's output. An empty list means it passed."""
    if w.failed:
        return ["the request to the worker server failed"]
    problems = []
    if w.truncated:
        problems.append("the output was cut off at the token limit; write shorter code or fewer files")
    if not w.text.strip():
        return problems + ["the output is empty"]
    files = extract_files(w.text)
    for f in w.files:
        if f.strip().lstrip("/") not in files:
            problems.append(f"file {f} is missing; each file must be a '### path' line followed by a fenced code block")
    return problems + syntax_problems(files)
