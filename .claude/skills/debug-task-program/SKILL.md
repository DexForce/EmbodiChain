---
name: debug-task-program
description: Guide operators through Task Program diagnosis or a handoff to the native Codex runner.
---

# Debug a Task Program - Claude Adapter

Canonical source: `.agents/skills/debug-task-program/`

This is an operator handoff, not a simulator tool in this session. Start with
`embodichain/gen_sim/task_program_agent/README.md` and identify the deployment.
Use `python -m embodichain.gen_sim.task_program_agent diagnose --help` for
diagnosis without a model. Diagnosis still requires simulation resources.

For autonomous tuning, explain the prerequisites and obtain approval before
launching a separate native Codex job with `run` and a fresh output directory.
Only that job follows `.agents/skills/debug-task-program/SKILL.md`: do not
expect `/job/TASK_BRIEF.md` or `sim_python` here. Review the resulting
`report.json` rather than treating a diagnostic run as a verified repair.
