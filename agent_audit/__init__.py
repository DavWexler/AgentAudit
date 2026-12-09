"""AgentAudit: a hierarchical auditor of single LLM agents that runs on a local model.

The Decomposer reads samples of one agent episode and specifies checks; the
Tool Builder writes a Python tool for each, tested and run in Docker over
every record of the episode; two Executors answer the operator's yes/no
question from the tools' outputs, debating when they disagree. Every prompt
is in ``prompts.py`` and, verbatim, in PROMPTS.md.
"""

__version__ = "1.0.0"
