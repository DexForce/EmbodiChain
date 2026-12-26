---
name: tune-dexuni
description: >
  Diagnose and tune DexUni rigid-body simulation parameters for EmbodiChain
  examples and Task Programs. Use for DexUni 调参、抓取滑落、关节抖动、接触稳定性,
  中空碰撞模型、质心与凸包检查、Revo1 灵巧手搬运、qpos 回放, drive gains,
  substeps, affordance grasp checks, 固定抓姿调参 and 多抓姿复验.
---

# Tune DexUni physics

Give the skill one task file. It resolves the physics settings and grasp source.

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
   DexUni and a known rigid solver path. Stop on any other solver or an
   unknown path. Identify how each grasp is obtained. Inspect the resolved
   call, the generator and, after collision clearance, the actual selected
   sample. A name such as `grasp`, a candidate ID or a seed alone is insufficient.
   - **Sampled grasps** require a separate check of the affordance validator,
     target, mounted hand, physical labels, pose frame, IK and closure command.
     Stop if selection failed, was reused or lacks evidence.
   - **Explicit poses or qpos**, including Revo1 recordings, use the supplied
     targets and timing directly. Skip grasp generation and resampling.
     In a mixed task apply sampling checks only to sampled calls.
3. **Check collisions before tuning.** Follow [collision preflight](references/collision.md)
   for every scene, including holdouts and custom adapters. Inspect the actual
   local COM against the union of individual collision solids and the combined
   hull for each physical link and dynamic object. **Warn and continue** for
   `gap` and for `outside_hull` offsets below 10% of the local collision
   bounding box diagonal. **Stop** at 10% or above or on incomplete checks.
   Report affected bodies, offsets, source model and collision files, repair
   guidance and, for EmbodiChain assets, the verified repository and upload
   path. For blocking findings, wait for model review or correction and
   rerun preflight before measuring a baseline, tuning or writing settings.
   After clearance, preserve logs for failed setup, missing grasps, IK
   failures and solver capacity errors. Diagnose these before ranking any
   execution parameters.
4. For grasping tasks, freeze the chosen grasp before measuring the baseline.
   Keep its label, side, object-relative pose, closing targets and timed
   commands fixed throughout the search. In a closed-loop program verify
   each selected grasp in sequence. Reject drift or silent replanning to a different grasp. Keep
   geometry, goals and acceptance checks fixed across trials. Trace
   errors from the first failing phase. Use measured retention and contacts
   alongside the host verdict. Inspect missing or invalid quantities explicitly.
5. Run [isolated trials](references/trials.md). Start with subdivision or
   convergence, then the relevant drives, contact or coupling settings. Specify
   a small physically justified candidate list. Combine changes only after
   single-factor evidence. Treat mass, COM, inertia and material coefficients
   as calibration inputs with measured uncertainty. Never alter geometry,
   attach the object, inject states or relax verification to obtain a pass.
6. **After selection**, lock the settings. For sampled tasks, plan at least
   two new, distinct grasp poses with the same sampling policy. Exclude all
   search and previously evaluated poses. Compare the baseline and selected
   settings on each new grasp with matched commands and repeats. A different
   seed, row or label alone does not count. Reject incomplete checks or any
   regression. Never tune on those results. For explicit inputs use a separate
   recording, object or deployment as available. Report effective values,
   differences, spread, failures, runtime cost and evidence paths. Distinguish
   exploratory candidates from validated improvements. If nothing qualifies,
   keep the baseline and give a minimal reproduction and next diagnostic.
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
