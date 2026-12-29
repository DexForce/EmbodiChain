# Task Program Agent (`embodichain.gen_sim.task_program_agent`)

Minimal, isolated harness under `embodichain/gen_sim/` (alongside `task_engine` and `task_spec`) for autonomous EmbodiChain Task Program debugging with **native local Codex + `$debug-task-program` Skill + offline GPU `sim_python` + independent multi-seed evaluator**.

No custom agent loop, no hardcoded candidate generators, and no narrow parameter-field whitelists during investigation: Codex reads `/src`, writes diagnostic probes in `/job/scratch/`, edits `/job/editable/{integration,execution_policy}.yaml`, and verifies via `sim_python`. The external host enforces isolation, memory/GPU safety, pre-simulation contract review, candidate snapshots, submission integrity, and clean multi-seed re-evaluation.

The preflight and final audit use the same frozen contract. Rejected inputs return the violation without launching simulation or consuming a call. Before starting Codex, the host automatically resolves a `.glb`-safe renderer (`hybrid` for standard Y-up `.glb` collision meshes, `no-render` for pre-baked `*-zup.glb` or non-GLB headless scenes) and runs a fast reset physics sanity probe (`run_reset_sanity_probe`) to fail fast on broken/collapsing frozen scenes without burning tokens. Each admitted call runs against its captured YAML in `runs/sim-NN/candidate/`; the budget receipt points to the best stock and multi-seed dev-gate results, never a probe. The agent owns rollback. Only the submitted YAML is evaluated, never a silent host substitution. Verification requires a passing multi-seed development gate (`--dev-verify-seeds`, default `101,202`, strictly disjoint from private held-out `--confirm-seeds`), an intact submission, and independent passes.

Use a fresh source tree and output directory. The host hides its outputs, Git directory, and `embodichain/gen_sim/task_program_agent`, and `--blind-mask` additionally hides the original deployment directory. Supply prepared labels via `--grasp-cache-seed` when required. The development label store is read-only; even with `--cache-dir`, simulation and evaluation caches are separate. Confirmation seeds are sampled privately unless explicitly supplied; the host manifest records them. Compare `independent_eval.diversity` with the recorded count: identical physical tensors show repetition, not generalization.

Staging freezes a standalone `scene.component` or the selected environment for both the agent and independent evaluator. For direct or nested environment variants, the agent follows Gym's default selection. To stage a non-default variant, name its file explicitly with `environment.component`.

The selector and component directories share a staged `./assets/` tree to preserve mesh and texture references. Identical files can share a path. Conflicting contents or incompatible file, directory or symlink entries stop staging instead of letting the last component overwrite an earlier one.

## Architecture

| Module | Responsibility |
|---|---|
| `_isolate.py` | Linux `bwrap` mount/network/GPU isolation, `/src:/src/extensions/src` SDK + extensions `PYTHONPATH` wiring, blind-test `/src` masking (`--tmpfs --remount-ro`), `MemAvailable` guard (> 2 GiB hard floor), serial GPU lock, process-group teardown |
| `_codex.py` | Local `codex app-server --stdio` client (auto-discovers native binary, Fast mode `serviceTier="priority"`, cached-input-discounted advisory telemetry, staged debugging budget checkpoints, optional `--stop-usd` / `--stop-tokens` cutoffs, dynamic `sim_python` tool) |
| `_workspace.py` | Resolves any Task Program deployment (including `{component, overrides}` selectors and relative scene resources), emits zero-sim `/job/frozen/preflight_contract.json`, resolves `.glb`-safe DexSim renderer (`resolve_sim_renderer`), stages `/job/{frozen,editable,scratch}` with disjoint dev/confirm seeds, locks optional preflight diagnosis artifacts, applies optional blind faults, runs preflight/final integrity audits, and builds a clean `eval_bundle` |
| `_diagnose.py` | Universal read-only physical diagnosis engine: one-pass structured report covering first-failure layer (5 canonical layers), PR #1379 grasp cache key/revision & multi-direction approach-cone coverage, `scene_geometry` bounds/limits, failing-segment TCP/object/gripper trace keyframes, per-segment IK/joint continuity jumps & limit margins, inter-segment object displacements/unintended disturbances, and `evaluation.yaml` final acceptance rule margins |
| `_resident.py` | Persistent offline GPU `bwrap` simulation worker (`ResidentSimWorker`, FD-isolated JSON-RPC over stdio, fused preflight `sanity_probe` + baseline `diagnose` + hot adapter rebind without re-running `gym.make()`) + bounded LRU `SegmentCheckpointCache` (`SceneState` + `TaskState`) enabling diagnostic-only `--resume-from-segment` late-segment iteration |
| `_evaluator.py` | Pre-agent sanity probe (fused on resident worker or cold fallback), `SimBridge` (`sim_python` offline GPU execution supporting `--diagnose`, `--resume-from-segment`, primary dev seed, `--stock-seed`, `--verify-dev-seeds` multi-seed gate, concise noise-filtered log tails, resident worker routing with cold fallback, candidate snapshots, and trajectory summaries), and `evaluate_independent()` (pristine repo + `eval_bundle` using default `per-seed` cold read-only sandboxes for official certification or optional experimental `single-boot` mode, with `_replay_final_acceptance` and physical trajectory fingerprints) |
| `__main__.py` | Unified CLI (`run`, `diagnose`, `audit`, `smoke`) |

## Usage

Run a one-command read-only physical diagnosis on any deployment (no Codex session needed):

```bash
python -m embodichain.gen_sim.task_program_agent diagnose \
  --deployment extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/drawer_storage/task.franka.yaml \
  --seed 0 --output outputs/diag_drawer.json
```

Run a single deployment with local Codex in Fast mode (resident worker enabled by default; pass `--no-resident-worker` to force cold subprocesses):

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
