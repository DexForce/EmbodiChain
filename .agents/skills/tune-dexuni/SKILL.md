---
name: tune-dexuni
description: >
  Diagnose and tune rigid DexUni physics for EmbodiChain manipulation tasks,
  recorded joint trajectories and verified Task Programs. Use for DexUni 调参、
  关节抖动、接触稳定性、中空碰撞模型、质心与凸包检查、qpos 回放、抓取滑落、
  固定抓姿调参、多抓姿复验, drive gains and solver substeps.
---

# Tune DexUni physics

```text
$tune-dexuni <task file, deployment ID or launch command>
```

Tune **one rigid DexUni environment per trial**. The supplied adapters cover
specific manipulation examples, open-loop joint replays and verified expert
Task Programs with one final world-frame `object_near_target` goal. The Task
Program adapter currently tunes only `num_substeps`. CHA, MJMPM, fluid or
deformable coupling and multi-environment batch tuning are out of scope.

## Prepare the scene

1. [Locate the physics settings](references/trials.md#locate-the-physics-settings).
   Infer the inputs and physical success criterion from the task. Use the
   requested interpreter throughout. Choose an explicit `--adapter` for
   [examples and recordings](references/examples.md) or
   [Task Programs](references/task-program.md). Honor the deployment's
   file-owned backend. For another rigid scene, follow the
   [adapter contract](references/trials.md#adapting-a-new-scene).
2. Verify the [solver path and parameter validity](references/physics.md).
   Record the engine version. Confirm the prepared scene uses Newton,
   composed DexUni and a known rigid solver path. Stop on unknown or
   unsupported solvers.
3. Run [collision preflight](references/collision.md) on every scene,
   including holdouts. Check each physical link and dynamic object's local
   center of mass against the individual solids and their combined convex
   hull. Warn for gaps and exterior offsets below 10% of the local collision
   bounding box diagonal. Stop at 10% or above or on incomplete checks.
   Report affected bodies, offsets, source files and repair guidance. For
   EmbodiChain assets, identify the verified repository and upload path.
   Resolve blocking findings and repeat preflight before measuring a baseline,
   tuning or writing settings.

## Compare and validate settings

Keep geometry, goals, initial conditions, timing and acceptance checks fixed.
For open-loop replay preserve the supplied commands. For explicit poses use
the authored targets. If the task samples grasps, follow the
[additional checks](#when-the-task-samples-grasps) from the baseline onward.

Run [isolated trials](references/trials.md). Preserve failure logs and diagnose
setup, planning or capacity errors before ranking candidates. Trace the first
failing phase and check measured physical evidence alongside the host verdict.
Test subdivision or convergence first, then relevant drives, contact or
coupling settings. Combine changes only after single-factor evidence. Treat
mass, inertia, center of mass and material properties as calibration inputs
with measured uncertainty. Never alter geometry, attach the object, inject
states or relax verification to obtain a pass.

Verify the selected settings on independent inputs. For fixed inputs use a
separate recording, object or deployment as available. Reject incomplete
checks and regressions. Never tune on holdouts. Report effective values,
differences, spread, failures, runtime cost and evidence paths. If nothing
qualifies, keep the baseline and give a minimal reproduction and next diagnostic.

### When the task samples grasps

Apply these checks only to calls that select a grasp through sampling.
Skip them for fixed targets and recorded commands.

- **Before the baseline**, check the resolved generator, affordance validator,
  object, mounted hand, physical labels, pose frame, IK and closure command.
  Inspect the actual selection. Stop on missing evidence, failed selection or
  reuse of an earlier sample.
- **During search**, freeze the label, side, object-relative pose and closing
  targets. In a closed-loop program check each selection in sequence and
  reject drift or replanning to a different grasp.
- **After selection**, lock the settings and request at least two new poses
  under the same sampling policy. Exclude all previously evaluated poses.
  A different seed, label or row alone cannot establish a new pose. Pair
  baseline and candidate runs on each fresh input with matched repeats.

## Apply and verify the result

Skip writeback for analysis-only requests, trials-only requests and unverified
candidates. [Apply validated changes](references/trials.md#task-specific-writeback)
to the task's code or a configuration it loads automatically. Preserve the
user's edits and leave shared presets unchanged unless explicitly requested.

Start a fresh process through the normal entry point with the same inputs
**without `--config` or trial overrides**. Confirm the prepared values and
physical success. If either check fails or cannot be verified, undo only your
writeback and its wiring. Report the files, keys, old and new values, command
and outcome, or explain why no changes were retained.
