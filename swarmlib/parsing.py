"""Turning model replies (loosely structured JSON) into typed objects, and small text helpers."""
import re
from typing import Dict, List, Optional

from .models import Assignment, Decision


def _str_list(value) -> List[str]:
    if isinstance(value, str):
        value = [value]
    return [str(v).strip() for v in (value or []) if str(v).strip()]


def _agent_ids(values, n: int, exclude: int) -> List[int]:
    """Valid agent ids (1..n) from a model-written list, without `exclude` and without junk."""
    ids = []
    for j in values or []:
        try:
            if 1 <= int(j) <= n and int(j) != exclude:
                ids.append(int(j))
        except (TypeError, ValueError):
            pass
    return ids


def to_assignments(data: Optional[dict], n: int) -> List[Assignment]:
    """The plan's assignments, one per agent id. An invalid or duplicate id gets a free slot."""
    out: Dict[int, Assignment] = {}
    for item in (data or {}).get("assignments") or []:
        if not isinstance(item, dict) or not str(item.get("prompt", "")).strip():
            continue
        try:
            agent = int(item.get("agent"))
        except (TypeError, ValueError):
            agent = 0
        if not 1 <= agent <= n or agent in out:
            agent = next((a for a in range(1, n + 1) if a not in out), 0)
            if not agent:
                break
        out[agent] = Assignment(
            agent=agent, title=str(item.get("title") or f"Part {agent}")[:40],
            prompt=str(item["prompt"]).strip(), files=_str_list(item.get("files")),
            scope=str(item.get("scope") or "").strip(),
            out_of_scope=str(item.get("out_of_scope") or "").strip(),
            see_agents=_agent_ids(item.get("see_agents"), n, agent))
    return [out[k] for k in sorted(out)]


def parse_decisions(data: Optional[dict], n: int) -> Dict[int, Decision]:
    """One Decision per valid agent id. A 'revise' without a prompt counts as 'accept'."""
    out: Dict[int, Decision] = {}
    for item in (data or {}).get("decisions") or []:
        if not isinstance(item, dict):
            continue
        try:
            agent = int(item.get("agent"))
        except (TypeError, ValueError):
            continue
        if not 1 <= agent <= n or agent in out:
            continue
        prompt = str(item.get("prompt") or "").strip()
        if str(item.get("verdict", "")).lower() != "revise" or not prompt:
            out[agent] = Decision(agent, "accept")
            continue
        out[agent] = Decision(agent, "revise", Assignment(
            agent=agent, title=str(item.get("title") or "")[:40], prompt=prompt,
            files=_str_list(item.get("files")), scope=str(item.get("scope") or "").strip(),
            out_of_scope=str(item.get("out_of_scope") or "").strip(),
            see_agents=_agent_ids(item.get("see_agents"), n, agent)))
    return out


def clip_middle(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    half = limit // 2
    return (text[:half] + "\n[... middle omitted by the system to save space; this is not a "
            "defect in the code ...]\n" + text[-half:])


def same_output(a: str, b: str) -> bool:
    norm = lambda s: re.sub(r"\s+", " ", s).strip()  # noqa: E731
    return norm(a) == norm(b)
