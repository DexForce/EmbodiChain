---
name: tune-dexuni
description: >
  Diagnose and tune DexUni rigid-body simulation parameters for EmbodiChain
  examples and Task Programs. Use for DexUni 调参、抓取滑落、关节抖动、接触稳定性,
  中空碰撞模型、质心与凸包检查、Revo1 灵巧手搬运、qpos 回放, drive gains,
  substeps and physical regression checks.
---

# Tune DexUni physics

Give the skill a task file to tune it with its normal inputs.

```text
$tune-dexuni examples/sim/atomic_skill/revo1_qpos.py
```

1. Start from the supplied file, task ID or command. [Locate the task's
   physics settings](references/trials.md#locate-the-physics-settings) yourself.
   Infer the entry point, inputs and success criterion from the task. A file
   alone is sufficient when it identifies one runnable DexUni task. Use the
   requested interpreter for every process. Record the engine version.
   - For the Atomic `pick_up` invocation, the example selector is `pickup`.
     Follow [PickUp and other examples](references/examples.md).
   - For recorded joint positions on UR10 + Revo1, follow
     [Revo1 cylinder transport](references/examples.md#revo1-cylinder-transport).
     Check the lift and the entire carry before release.
   - For a Task Program ID or deployment, follow
     [Task Programs](references/task-program.md). Honor its file-owned backend.
2. Check [solver paths and parameter validity](references/physics.md) before
   proposing changes. Confirm the **prepared** replay uses Newton, composed
   DexUni and a known rigid solver path. Check the grasp validator separately.
   Stop on another solver or an unknown path. Preserve logs for failed setup,
   missing grasps, IK failures and solver capacity errors. Diagnose those
   stages before ranking any execution parameters.
3. **Check collisions before tuning.** Follow [collision preflight](references/collision.md)
   for every scene, including holdouts and custom adapters. Inspect the actual
   local COM against the union of individual collision solids and the combined
   hull for each physical link and dynamic object. **Stop** on a gap, an
   outside-hull COM or an incomplete check. Do not measure a tuning baseline,
   probe parameters, rank candidates or write settings. Show the user the
   affected bodies, distances, source model and collision files, repair guidance
   and, for EmbodiChain assets, the verified repository and upload path.
   Wait for model review or correction and rerun preflight before tuning.
4. Measure repeatability on the original scene. Keep actions, timing, grasp
   labels, geometry, goals and acceptance checks fixed across trials. Trace
   errors from the first failing phase. Use measured retention and contacts
   alongside the host verdict. Inspect missing or invalid quantities explicitly.
5. Run [isolated trials](references/trials.md). Start with subdivision or
   convergence, then the relevant drives, contact or coupling settings. Specify
   a small physically justified candidate list. Combine changes only after
   single-factor evidence. Treat mass, COM, inertia and material coefficients
   as calibration inputs with measured uncertainty. Never alter geometry,
   attach the object, inject states or relax verification to obtain a pass.
6. Check the selected configuration against an unused grasp, object or
   deployment with its own baseline. Report effective values, differences,
   spread, failures, runtime cost and evidence paths. Separate an exploratory
   candidate from a validated improvement. If nothing qualifies, keep the
   baseline and give a minimal reproduction and next diagnostic.
7. **Make validated settings take effect without `--config`.** Write the
   parameter changes into the target task's code or a configuration it loads
   automatically. A saved trial profile alone leaves tuning incomplete.
   Follow [task-specific writeback](references/trials.md#task-specific-writeback).
   Skip writeback if the user requests analysis or trials only. Preserve
   the user's edits. Leave shared defaults and presets unchanged unless
   explicitly requested.
8. **Verify without `--config`.** Start a fresh process through the normal
   entry point with the same task inputs and no trial overrides. Confirm
   the prepared scene uses the validated values and passes the physical
   checks. If either check fails or cannot be verified, undo only your
   writeback and its wiring. Report the files, keys, old and new values,
   replay command and outcome, or explain why no changes were retained.
