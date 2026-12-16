"""A general-purpose auditor of single LLM agents, built on Analysis-LLM.

A standalone copy of Analysis-LLM 0.2 (itself a generalization of the Audit-LLM
reconstruction, arXiv:2408.08902v1): it imports nothing from either. The
Decomposer and Tool Builder measure every agent episode without seeing the
question; the Executors then answer one yes/no question per episode. The suite
(``suite.py``) puts that to the test on labelled agent-trace datasets, each
with its own question. Every prompt is in ``prompts.py`` and, verbatim, in
PROMPTS.md.
"""

__version__ = "0.1.0"
