# Differentiable locomotion benchmark

This package runs velocity tracking on seven implicit-PD tasks and five explicit-actuator tasks.
**Spec v2.0** (the current default comparison, `v2_native` / `v2_local8` / `v2_local6`) runs purely on
EmbodiChain-native algorithms consolidated in PR `#1493` and PR `#1492`:
`ppo` (model-free baseline), `cg_shac` (`APGActorCritic` with shared `muon` actor optimizer via `torch.optim.Muon` on input+hidden weights, native annealed adaptive-KL trust region, EMA target critic, `0.01` orthogonal output init, and `preserve_rng_keys`),
`shac_bng` (bounded damped natural-gradient SHAC via `_observe_action` hook + EMA target critic),
and `hybrid_apg` (`HybridAPGActorCritic` update-level FO+PPO).
Historical Spec v1.0 / v1.1 archival studies (including the legacy external `cg_nablapo` arm)
remain reproducible under `studies.yaml` without entering the default Spec v2.0 matrix.
The [experiment index](configs/experiments/README.md) maps each comparison to its configurations,
and [contracts_export.py](evaluation/contracts_export.py) + [report_v2.py](evaluation/report_v2.py)
export results directly into `embodichain.extensions.benchmarks.model_based_rl.contracts` (`SCHEMA_VERSION = "1.0"`)
and synchronized HTML + Markdown v2.0 reports.

## Policy updates

| Method | Family / Runtime | EmbodiChain implementation | Benchmark code |
| --- | --- | --- | --- |
| `ppo` | `model_free` / `eager` | Actor-critic policy, collector, rollout buffer and PPO update | [Training budget and evaluation schedule](runners/ppo.py) |
| `cg_shac` | `analytic` / `cuda_graph` | PR `#1500`/`#1493` `APGActorCritic` (shared `muon` with `include_input_layer=True`, `fo_desired_kl`/`fo_desired_kl_final`/`fo_kl_hard_limit`, `target_critic_alpha`) + `TruncatedBPTTStrategy` (`preserve_rng_keys`) | [Baseline selection](runners/controls.py) |
| `shac_bng` | `analytic` / `cuda_graph` | Upstream `_TruncatedBPTTCUDAGraphRunner` via `_observe_action` + `_on_replay_gradients_ready` + EMA target critic | [One bounded policy update](algorithms/shac.py), [strategy](runners/shac.py) |
| `hybrid_apg` | `hybrid` / `cuda_graph` | PR `#1493` `HybridAPGActorCritic` (`ppo_before_fo=True`) + shared CUDA Graph rollout | [Differentiable runner](runners/differentiable.py) |
| `cg_nablapo` *(legacy)* | `analytic` / `cuda_graph` | Archival external baseline only (excluded from Spec v2.0) | [Action targets](algorithms/targets.py), [fitting](algorithms/fitting.py) |

Production `cg_shac`, `shac_bng`, and `hybrid_apg` runs all execute directly on
EmbodiChain's upstream `_TruncatedBPTTCUDAGraphRunner` without duplicating the rollout graph.
Only legacy diagnostic controls (`WindowTrace`, `stop_value`, `step_median`) and archival
`cg_nablapo` use the separate [diagnostic rollout](runners/rollout.py).
The [parity and contract tests](../../../../tests/benchmark/test_locomotion_v2_contracts.py)
verify native hook execution, `model_based_rl` contracts export, and Spec v2.0 report hygiene.

## Reproduce one comparison

Run from the EmbodiChain repository root. Planning, scoring, contracts export, and report
generation only need Python 3.11+ and PyYAML.

```bash
pkg=scripts.benchmark.rl.diff_locomotion
root=outputs/diff_locomotion/v2
export PYTHONPATH="$PWD/extensions/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -m "$pkg.experiments.plan" v2_native --root "$root"
# Run across multiple GPUs with automatic resume of completed runs:
python -m "$pkg.experiments.plan" v2_native --root "$root" --gpus 0,1,4,5 --reuse --execute
# Export model_based_rl contracts JSON and build synchronized HTML + Markdown v2.0 report:
python -m "$pkg.evaluation.contracts_export" v2_native --root "$root" --out-dir "$root/report"
python -m "$pkg.evaluation.report_v2" --report-dir "$root/report"
```

For training, use a CUDA-enabled environment with EmbodiChain's learning dependencies
(`python -m pip install -e '.[learning]'`), MuJoCo and a matching DexSim build.
Use the velocity task extension from the same checkout. Run this command from
the repository root before executing a DexSim run or a saved policy.

```bash
export PYTHONPATH="$PWD/extensions/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

The reference runtime used Python 3.12, PyTorch 2.11.0 with CUDA 12.8, MuJoCo 3.17.0
and a development build of DexSim 0.7.0 (`d612c727`). The package version alone is
insufficient. The adjoint configuration must honor both `deterministic` and
`hfield_contact_mode`. Check the installed build before scheduling a study.

Point `DIFF_LOCO_ASSET_DIR` at the local robot and actuator assets. The lookup also
checks `EMBODICHAIN_DATA_DIR`, `EMBODICHAIN_DATA_ROOT` and `~/.cache/embodichain_data`.
Each root can contain an `extract/` directory. The [task registry](envs/robots.py)
specifies the relative paths. Set `DIFF_LOCO_TERRAIN_DIR` to a writable mesh cache
if the default `outputs/diff_locomotion/terrains` is unavailable.

```bash
python -m "$pkg.evaluation.preflight" --check-only
python -m "$pkg.evaluation.preflight"
python -m "$pkg.experiments.plan" main --task h1_rough --seed 11 --root "$root" --execute
python -m "$pkg.experiments.compare" main --task h1_rough --seed 11 --root "$root" \
    --reference cg_shac --seconds 120 --runs --windows
```

[`--windows`](configs/experiments/README.md#window-diagnostics) also checks
the modified SHAC updates on fixed inputs. The three baseline methods in
`main` skip these probes. Omit the option for scores alone.

`--check-only` checks the solver and asset files. The full preflight exercises the
GPU. The four training jobs run serially. Remove the task and seed filters on both
commands for the full matrix. Select fewer methods with `--arms cg_shac robust`.
Use a fresh root for independent reruns. `--reuse` checks existing configurations
and curves before skipping complete jobs. Incomplete directories require a new
destination. Each DexSim job writes the following under
`<root>/<suite>/<task>/<arm>_seed<seed>/`.

| File | Contents |
| --- | --- |
| `effective.json` | Resolved flags, experiment settings, device and runtime versions |
| `curve.jsonl`, `summary.json` | Evaluation points, runtime, stop reason and update counts |
| `latest.pt`, `best.pt` | Final available policy and policy selected by success, then return |
| `windows.jsonl` or `fit.jsonl` | Per-window diagnostics for SHAC controls or instrumented actor fitting |

Use `latest.pt` for endpoint comparisons. For example, record one evaluation batch
on the separate scenario seed used in the endpoint recheck.

```bash
run="$root/spec_v1_1/h1_rough/robust_seed11"
python -m "$pkg.evaluation.eval_policy" --checkpoints "$run/latest.pt" \
    --precision fp32 --eval-seed 65731 --trace "$run/recheck.npz" --out "$run/recheck.json"
```

The regular evaluation seed is 9999. `--normalizer-from "$run/best.pt"` substitutes
observation statistics from a second snapshot of the same training run for a
diagnostic replay. For older files without reward metadata, pass the original
`--reward-mode` explicitly. A replay under a different reward must be labeled.

Standard evaluation uses `fp32` with deterministic contact ordering disabled.
Repeats can disagree on individual scenes even when the initial observations
and actions match. Run the same snapshot twice before attributing a difference
to the normalizer. Check that the two snapshots have different statistics and
give each trace a new path. Use `--deterministic` as a separate diagnostic and
report the setting. Each replay records the precision and contact-order setting.

Training and replay have separate contact-order settings. If a deterministic
training check exceeds device memory, reduce `--num-envs` for both sides and
keep the check separate from the standard comparison. `peak_vram_mb` measures
only PyTorch allocations. A Warp CUDA allocation can fail at a much lower
reported peak. Both runners count device allocation failures under `oom`.

## Check short-horizon physics derivatives

Run the same two-step scalar objective at several action perturbations. This probe
excludes the policy, observation normalization, critic and training reward.

```bash
for eps in 0.0001 0.0005 0.002; do
    python -m "$pkg.evaluation.gradient_audit" --precisions fp32_refined \
        --tasks go2_rough_implicit h1_flat h1_rough g1_37dof_flat g1_37dof_rough \
        --num-samples 3 --horizon 2 --eps "$eps" --out "$root/gradient/$eps.json"
done
```

The original pass test uses the requested contact regime. Check `regime_mismatches`
before interpreting it. For each sample, `ncon_trace` counts normal forces above
0.0001 after each substep. `coordinates` lists the analytic derivative, central
difference, objectives and counts in time-major action order. `same_counts` requires
both perturbations to match the nominal counts. Equal counts can still hide a
change of contact pair. Compare estimates across perturbations before drawing
conclusions about the adjoint. Use a separate output for each setting. `--resume`
checks the stored settings and sample sizes before skipping finished tasks.

### Replay a physics event without backpropagation

Use a separate diagnostic run. The two commands below share the same task, model,
physics step and joint order. The capture option adds detached buffers to the
training graph and excludes the run from timed studies.

```bash
debug="$root/forward"
python -m "$pkg.runners.train" --task h1_rough --seed 37 --variant startup \
    --trace-substeps --max-updates 30 --out-dir "$debug"
run="$debug/h1_rough/startup_seed37"
python -m "$pkg.evaluation.step_replay" --task h1_rough \
    --inputs "$run"/*.npz --out "$debug/replay"
```

[Capture](experiments/substeps.py) saves the first window through its peak joint
speed (`first.npz`) and the earliest later speed above 10,000 rad/s or nonfinite
speed (`extreme.npz`). If the first window triggers, it saves only the event.
The threshold selects a diagnostic event, not a physical safety bound. A reset or
external push starts a new segment. Only implicit-PD diagnostic variants with the
default physics settings and `fp32_refined` support this trace.

[Replay](evaluation/step_replay.py) accepts one uninterrupted segment per file.
Supply scalar `task` and `dt` and matrices `state` and `action`, with one row per
physics substep. Use MuJoCo positions followed by velocities and the clipped action
before conversion to a joint target. Captured files also include `joints` and
`recorded` for order and continuity checks. Use at least one environment per row.

- Compare `original_dex_state` and `original_native_state` with `recorded`.
  Each row starts independently from the same saved input. Native MuJoCo resets
  solver history on each independent step.
- `original_dex_peak[i]` and `original_dex_length[i]` describe the open-loop replay
  starting at row `i`. Inspect `original_dex_nonfinite` and native warning counts
  before interpreting a small peak. Sequence replays stop at the speed threshold
  or a numerical failure. Native results use the `*_sequence_*` keys.
- Repeat with half, one fifth and zero action. Zero selects the default pose,
  with PD still active. The `limited` control clamps position targets to the
  model's enabled joint ranges. Native controls also test two or four shorter
  steps over the same duration and the implicit integrator. No replay evaluates
  the policy, differentiates the solver or measures closed-loop training quality.

### Compare actor gradients within one rollout

```bash
for arm in direct n6; do
    python -m "$pkg.runners.train" --task h1_rough --seed 11 --variant "$arm" \
        --suite-config spec_v1_1 --max-updates 150 --split-gradient \
        --out-dir "outputs/diff_locomotion/split/$arm"
done
```

Each window splits environments into two groups, keeping all time steps of
each environment together. Both groups use the same network and normalization.
`direct` measures the SHAC mean-network gradient after action-level clipping.
`n6` measures the first full-batch regression gradient with fixed targets.
`windows.jsonl` includes the cosine between groups and the relative error of
their sum against the recorded gradient before global clipping. A zero group
norm gives a null cosine. Agreement cannot rule out a shared bias or establish
that the simulator derivatives are correct. Exclude these runs from timing.

### Replay a learned policy under a first-action perturbation

Use an implicit-PD v1.1 SHAC or NablaPO* checkpoint. Each entry starts from
the same 128 scenarios, runs the policy for 100 control steps, and snapshots
that policy's own state. The next two or sixteen steps use the frozen policy
with no exploration. Only the first action is perturbed. The remaining actions
respond to the state reached on each replay.

```bash
python -m "$pkg.evaluation.return_probe" --task h1_rough \
    --checkpoints "$root/spec_v1_1/h1_rough/robust_seed11/latest.pt" \
    --out "$root/first_action"
```

Choose a fresh output directory. Older checkpoints without reward metadata
require `--reward-mode diff_smooth_v2`. The output contains one NumPy archive per
checkpoint and horizon. Each row of `trials` gives the direction index and signed
RMS offset. Rows 0 and 1 repeat the unmodified rollout. Direction indices 0, 1
and 2 select the reward gradient, the gradient including terminal value, and
independent random signs. The two channels of `objective` are discounted reward
and reward plus terminal value. Its axes are replay, channel and scene.
`gradient` and `directions` store vectors in scene and action order.

The accompanying JSON compares both signs on a common set of scenes. It excludes
terminated, invalid, nonfinite or zero-gradient cases and requires both baseline
objectives to agree within 0.00001. A positive difference tests local sensitivity of the controller and
environment together. It cannot predict the effect of a network update.

## Run a single training configuration

```bash
# One short prefix of the modified SHAC schedule. Keep smoke runs outside the shared root.
python -m "$pkg.runners.train" --task go2_flat_implicit --variant robust \
    --seed 11 --max-updates 3 --out-dir outputs/diff_locomotion/smoke

# A full original baseline with the suite's optimizer and reward overrides.
python -m "$pkg.runners.train" --task h1_flat --suite-config spec_v1_0 \
    --algo-config cg_nablapo --seed 11 --out-dir outputs/diff_locomotion/baselines

# One historical reward control with its own budget and stopping rule.
python -m "$pkg.runners.train" --case a_raw_go2_cg_shac \
    --out-dir outputs/diff_locomotion/reward
```

Use `--variant` for an experimental arm. It defaults to Spec v1.1. Explicit flags
override algorithm, suite and variant defaults. Change the output directory or
`--run-name` when changing settings. `--max-updates` stops the CG runner early
while preserving the original learning-rate and action schedules.

For Isaac Lab, pass `--isaac-python /path/to/python` to the `ref` or `explicit` plan
and select `--arms isaac_lab`. Use a separate Isaac Lab 3.0.0 GA installation with PyYAML,
the Newton backend, RSL-RL and the task packages. The
[standalone runner](runners/isaac_ppo.py) trains first and evaluates saved snapshots
in a new process. The planner reuses a single reference per official task and seed.

## Reuse the components

| Change | Entry point |
| --- | --- |
| Register a robot | [task settings](envs/spec.py), [registry](envs/robots.py), [batch selections](configs/tasks/) |
| Change an explicit actuator | [controller selection](envs/actuators.py), [motors](envs/motors.py), [learned actuators](envs/actuator_nets.py) |
| Adapt a reward | [joint, gait and Spot terms](envs/reward_terms.py), [smooth shaping](envs/rewards.py), [assembly](envs/env.py) |
| Modify the SuperMimic control | [dynamics and replay](algorithms/world_model.py), [learning loop](runners/supermimic.py) |
| Try an actor update on another task | [SHAC](algorithms/shac.py), [action metric](algorithms/action_metric.py), [targets](algorithms/targets.py), [regression](algorithms/fitting.py) |
| Integrate a new rollout or trainer | [rollout adapter](runners/rollout.py), [strategy selection](runners/controls.py), [training](runners/train.py) |
| Compare a new control with existing runs | [variants](configs/experiments/variants.yaml), [studies](configs/experiments/studies.yaml), [scoring](experiments/compare.py) |
| Recheck gradients, speed, transfer or deployment | [gradient audit](evaluation/gradient_audit.py), [throughput](evaluation/throughput_vram.py), [perturbations](evaluation/robustness.py), [transfer](evaluation/isaac_fidelity.py), [video](evaluation/record_videos.py) |

G1 uses the [official 37-joint profile](../../../../extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/velocity/g1_rough/task.json)
for its reference pose, gains, armature, torque limits and action scale. The
registry keeps policy joint order, commands and observations compatible with
the reported checkpoints. The official flat Go2 task has 47 inputs and different
joint offsets. The benchmark keeps its original 48 inputs.

Training, gradient checks and throughput tests advance the same physics substeps.
An implicit drive holds its target for the whole control interval. An explicit
drive recomputes torque at each physics step. At standstill, clipping a saturated
motor with `clamp` preserves the historical speed derivative at equal bounds.

The [foot timers](envs/gait.py) advance on physical steps. A touchdown ends the
previous swing, and the boundary step counts towards stance. Replaying a stored
transition for reward evaluation leaves the timers unchanged.

The [shared velocity functions](../../../../extensions/src/embodichain/extensions/tasks/locomotion/velocity/terms.py)
return unweighted terms. The benchmark retains its scan order, noise, contact
history and smoothing. The [DexSim evaluator](evaluation/episodes.py) selects
one episode per row with EmbodiChain's balanced allocation. The [scene scorer](evaluation/metrics.py)
applies the same thresholds to DexSim and Isaac Lab after each backend resolves
its own resets.

Batch files list task IDs.
Use `load_task_configs("batch1_implicit_pd")["tasks"]` from the benchmark
package to inspect the expanded records without importing a simulator.

The [actor update example](algorithms/README.md) runs both updates on CPU using
PyTorch and a synthetic objective. The action metric currently requires
a sequential Linear/ELU mean network. A different network needs matching Jacobian
products. The CUDA Graph adapter uses private EmbodiChain runner hooks. Review
those hooks when changing SDK versions. No changes to global trainer defaults are
required. The historical SuperMimic control has a timeout limitation described in
the [protocol](SPEC.md).

For the focused CPU tests, install the repository dependencies and Matplotlib
and pytest. They exercise EmbodiChain's RL hooks without running physics.

```bash
python -m pytest -q --noconftest tests/benchmark/test_diff_locomotion.py \
    tests/benchmark/test_locomotion_{algorithms,evaluation,runners,studies}.py
```

Generated data, weights and figures belong in output directories.
[The optional figure renderer](evaluation/plot_report.py) accepts an external
legacy aggregate via `--summary`. The study comparison command reads run files
directly.
