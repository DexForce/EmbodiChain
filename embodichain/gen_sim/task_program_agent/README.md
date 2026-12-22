# Task Program Agent (`embodichain.gen_sim.task_program_agent`)

Minimal, isolated harness under `embodichain/gen_sim/` (alongside `task_engine` and `task_spec`) for autonomous EmbodiChain Task Program debugging with **native local Codex + `$debug-task-program` Skill + offline GPU `sim_python` + independent multi-seed evaluator**.

No custom agent loop, no hardcoded candidate generators, and no narrow parameter-field whitelists during investigation: Codex reads `/src`, writes diagnostic probes in `/job/scratch/`, edits `/job/editable/{integration,execution_policy}.yaml`, and verifies via `sim_python`. The external host enforces isolation, memory/GPU safety, pre-simulation contract review, candidate snapshots, submission integrity, and clean multi-seed re-evaluation.

The preflight and final audit use the same frozen contract. Rejected inputs return the violation without launching simulation or consuming a call. Each admitted call runs against its captured YAML in `runs/sim-NN/candidate/`; the budget receipt points to the best stock result, never a probe. The agent owns rollback. Only the submitted YAML is evaluated, never a silent host substitution. Verification requires a successful matching stock run, an intact submission, and independent passes.

Use a fresh source tree and output directory. The host hides its outputs, Git directory, and `embodichain/gen_sim/task_program_agent`, and `--blind-mask` additionally hides the original deployment directory. Supply prepared labels via `--grasp-cache-seed` when required. The development label store is read-only; even with `--cache-dir`, simulation and evaluation caches are separate. Confirmation seeds are sampled privately unless explicitly supplied; the host manifest records them. Compare `independent_eval.diversity` with the recorded count: identical physical tensors show repetition, not generalization.

## Architecture

| Module | Responsibility |
|---|---|
| `_isolate.py` | Linux `bwrap` mount/network/GPU isolation, `/src:/src/extensions/src` SDK + extensions `PYTHONPATH` wiring, blind-test `/src` masking (`--tmpfs --remount-ro`), `MemAvailable` guard (> 2 GiB hard floor), serial GPU lock, process-group teardown |
| `_codex.py` | Local `codex app-server --stdio` client (auto-discovers native binary, Fast mode `serviceTier="priority"`, unlimited local quota by default, optional advisory `stop_usd`, dynamic `sim_python` tool) |
| `_workspace.py` | Resolves any Task Program deployment (including `{component, overrides}` selectors and relative scene resources), stages `/job/{frozen,editable,scratch}`, applies optional blind faults, runs preflight/final integrity audits, and builds a clean `eval_bundle` |
| `_evaluator.py` | `SimBridge` (`sim_python` offline GPU execution + candidate snapshot + trajectory summary) and `evaluate_independent()` (pristine repo + `eval_bundle` across dev + held-out seeds + `_replay_final_acceptance` when final rules exist + physical trajectory fingerprints) |
| `__main__.py` | Unified CLI (`run`, `audit`, `smoke`) |

## Usage

Run a single deployment with local Codex in Fast mode:

```bash
python -m embodichain.gen_sim.task_program_agent run \
  --deployment extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/drawer_storage/task.franka.yaml \
  --output outputs/codex_eval/drawer_01 \
  --model gpt-6.3-astra --effort medium --fast \
  --seed 0 --blind-mask
```

Run a lightweight infrastructure smoke test (no GPU required):

```bash
python -m embodichain.gen_sim.task_program_agent smoke \
  --output outputs/codex_eval/smoke_01 --model gpt-6.3-astra --effort low --fast
```

Re-audit a completed workspace offline:

```bash
python -m embodichain.gen_sim.task_program_agent audit --job-dir outputs/codex_eval/drawer_01
```
