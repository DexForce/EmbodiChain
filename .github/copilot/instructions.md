# EmbodiChain Agent Instructions for GitHub Copilot

EmbodiChain keeps canonical agent skills under `.agents/skills/`.

## Project Context Routing

Use `.github/copilot/project-dev-context.md` as the local entry adapter, then
follow the canonical routing rules in `.agents/skills/project-dev-context/`.

## Common Skills

- Add task environments: `.github/copilot/add-task-env.md`
- Add Task Programs: `.github/copilot/add-task-program.md`
- Diagnose Task Programs or hand off to native Codex: `.github/copilot/debug-task-program.md`
- Add embodiment components: `.github/copilot/add-embodiment-component.md`
- Add Semantic Calls: `.github/copilot/add-semantic-call.md`
- Add functors: `.github/copilot/add-functor.md`
- Add atomic skills: `.github/copilot/add-atomic-skill.md`
- Tune DexUni physics: `.github/copilot/tune-dexuni.md`
- Add solvers: `.github/copilot/add-solver.md`
- Add robots: `.github/copilot/add-robot.md`
- Add tests: `.github/copilot/add-test.md`
- Update public API docs: `.github/copilot/update-api-docs.md`
- Run pre-commit checks: `.github/copilot/pre-commit-check.md`
- Review pull requests and diffs: `.github/copilot/review-pr.md`
- Draft or create pull requests: `.github/copilot/pr.md`
- Write benchmarks: `.github/copilot/benchmark.md`
- Implement performance-sensitive computation: `.github/copilot/implement-performance.md`
