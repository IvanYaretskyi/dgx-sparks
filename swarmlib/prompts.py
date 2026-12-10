"""Every prompt template and JSON schema the swarm sends to a model. Text only, no logic."""

ORCH_SYSTEM = (
    "You are the orchestrator of a team of up to {n} AI agents that work in parallel. You do "
    "not write the solution yourself. You design it, split it into non-overlapping parts, "
    "review the agents' results, send targeted follow-up work, and finally assemble one "
    "answer. Agents cannot talk to each other: an agent only knows the task, the shared "
    "contract, its own assignment, and any other agents' code you explicitly give it.")

PLAN = """Task from the user:
<task>
{task}
</task>

Plan the work for at most {n} agents running at the same time. Work in this order:

1. Write the CONTRACT: the shared design every agent receives. It must contain
   - the complete list of files (or document sections) and what each one is for;
   - for code: every class and function that crosses a file boundary, with its exact signature, argument and return types, and which file defines it;
   - shared data formats, constant names, error handling, and how the program is started.
   Be concrete. Agents will follow the contract literally and will not see each other's code.

2. Split the work into assignments. Rules:
   - Each file (or section) is owned by exactly ONE agent. Never give the same file to two agents.
   - An agent writes only its own files. It imports everything else from the files named in the contract and must not re-implement it.
   - "scope": exactly what this agent must produce, naming the functions/classes it implements.
   - "out_of_scope": what this agent must NOT do because another agent owns it (name that agent and file).
   - "prompt": the detailed instructions: behaviour, edge cases, which contract items to use.
   - "see_agents": the agents whose files this agent's files import or call (empty if none).
   - Do not create an "integrate/combine everything" agent: you assemble the final answer yourself.
   - Do not invent filler work (optimisation, extra features, documentation) the user did not ask for. If the task only needs 3 agents, use 3. Small tasks need few agents.
   - If tests are requested, one agent owns the test file and tests against the contract.
   - Titles have at most 5 words.

Reply with JSON only, in this form:
{{"contract": "...", "assignments": [{{"agent": 1, "title": "...", "files": ["..."], "scope": "...", "out_of_scope": "...", "prompt": "...", "see_agents": []}}]}}"""

REVIEW = """Task from the user:
<task>
{task}
</task>

The shared contract:
<contract>
{contract}
</contract>

Agents {agents} just finished and need your decision. Their latest work:

{work}

The other agents (they may still be working; you cannot review them now):
{others}
{dependencies}
Check the finished agents' work against the task and the contract: missing parts, bugs, parts that do not fit together (wrong names, signatures or data formats), duplicated code, and work outside an agent's scope.
- You MUST give exactly one decision for each finished agent ({agents}).
- "accept": the work is correct enough as it is. Do not ask for polish or extras.
- "revise": the work must change. In "prompt", list each concrete fix: what is wrong, where, and what it must be instead. Keep each agent on the files it owns.
- You may also give a "revise" decision to another agent, only if its files must change because of what you found.
- In "see_agents", list the agents whose current code this agent must read to integrate correctly. The system attaches their code; do not copy code into the prompt.
- If the contract itself was wrong, put the corrected full contract in "contract_update"; otherwise leave it empty.
- "notes": one to three sentences on the state of these agents.

Reply with JSON only, in this form:
{{"notes": "...", "contract_update": "", "decisions": [{{"agent": 1, "verdict": "accept", "reason": "..."}}, {{"agent": 2, "verdict": "revise", "reason": "...", "title": "...", "files": ["..."], "scope": "...", "out_of_scope": "...", "prompt": "...", "see_agents": [1]}}]}}"""

FINAL = """Task from the user:
<task>
{task}
</task>

The shared contract:
<contract>
{contract}
</contract>

The agents' final work:

{work}

{caveats}Assemble the final answer from the agents' work.
- For code: output every file exactly once, complete, each in its own fenced code block with the file path on the line directly above the block, like `### path/to/file.py`. Fix integration bugs (names, imports, signatures) and remove duplicated definitions so each thing is defined in one file only. End with one short line saying how to run it.
- For other tasks: combine the parts into one coherent answer without repetition.
Address the user directly and do not describe how the team worked."""

CAVEATS = ("Problems the system found that were not resolved (fix them if you can; otherwise "
           "mention them briefly at the end):\n{items}\n\n")

WORKER_SYSTEM = (
    "You are one agent in a team of AI agents building one solution in parallel. You own only "
    "the files in your assignment. Other agents own the other files; use their code through "
    "the names in the contract and never re-implement it. Write complete, working code for "
    "your files. Put each file in its own fenced code block with its path on the line directly "
    "above it, like `### path/to/file.py`. No preamble and no summary.")

# Shared parts first so the worker server's prefix cache covers them for all agents.
WORKER = """Overall task (for context only):
<task>
{task}
</task>

Shared contract that all agents follow:
<contract>
{contract}
</contract>
{references}
You are agent {i}. Your assignment: "{title}"
Files you own: {files}
In scope: {scope}
Out of scope (owned by other agents, do not write this): {out_of_scope}
{previous}
Instructions:
{prompt}"""

REFERENCE = """
Current code of agent {j} ("{title}"), for reference only. Do not rewrite it; use it through its names:
<agent_{j}_code>
{code}
</agent_{j}_code>
"""

WORKER_PREVIOUS = """
Your previous version, which the orchestrator reviewed:
<previous_version>
{previous}
</previous_version>
Apply every fix in the instructions below and output your files again, complete. Returning the previous version unchanged is a failure.
"""

AUTOFIX = ("Automatic checks found these problems in your previous version:\n{problems}\n"
           "Fix every one and output all your files again, complete.\n\nOriginal instructions:\n{prompt}")

_STR_LIST = {"type": "array", "items": {"type": "string"}}
_INT_LIST = {"type": "array", "items": {"type": "integer"}}

ASSIGNMENT_ITEM = {
    "type": "object",
    "properties": {"agent": {"type": "integer"}, "title": {"type": "string"}, "files": _STR_LIST,
                   "scope": {"type": "string"}, "out_of_scope": {"type": "string"},
                   "prompt": {"type": "string"}, "see_agents": _INT_LIST},
    "required": ["agent", "title", "files", "scope", "out_of_scope", "prompt"]}
PLAN_SCHEMA = {
    "type": "object",
    "properties": {"contract": {"type": "string"},
                   "assignments": {"type": "array", "items": ASSIGNMENT_ITEM}},
    "required": ["contract", "assignments"]}
DECISION_ITEM = {
    "type": "object",
    "properties": {"agent": {"type": "integer"}, "verdict": {"type": "string", "enum": ["accept", "revise"]},
                   "reason": {"type": "string"}, "title": {"type": "string"}, "files": _STR_LIST,
                   "scope": {"type": "string"}, "out_of_scope": {"type": "string"},
                   "prompt": {"type": "string"}, "see_agents": _INT_LIST},
    "required": ["agent", "verdict"]}
REVIEW_SCHEMA = {
    "type": "object",
    "properties": {"notes": {"type": "string"}, "contract_update": {"type": "string"},
                   "decisions": {"type": "array", "items": DECISION_ITEM}},
    "required": ["notes", "decisions"]}
