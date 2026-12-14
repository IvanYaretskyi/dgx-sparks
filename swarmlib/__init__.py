"""The swarm: an orchestrator model plus N parallel agents on two vLLM servers.

Module map (read in this order):
  models.py        plain data types
  prompts.py       prompt templates and JSON schemas
  parsing.py       model replies -> typed objects
  checks.py        automatic syntax / file checks
  llm.py           streaming chat calls and JSON requests
  workspace.py     shared run state and prompt context
  scheduler.py     event queue and background tasks
  agent_runner.py  one agent run
  reviewer.py      triage, orchestrator review, applying decisions
  engine.py        plan -> work -> final answer
  ui_rich.py       Rich display;  cli.py  options and run setup
"""
