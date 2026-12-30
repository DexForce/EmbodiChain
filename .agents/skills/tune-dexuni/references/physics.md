# DexUni rigid manipulation

## Verify which solver owns the contact

Trace the selected preset through the scene overrides and the prepared scene.
Record the installed `dexsim-engine` version and the actual replay simulation.
A grasp validator can build its own scene with different settings.

```python
sim.prepare()
diagnostics = sim.spawn_result.get_solver_diagnostics(include_options=True)
```

Require Newton and `solver_type == "dexuni"`. For the rigid workflow, stop on
missing or unknown dispatch, CHA, MJMPM or fluid composition. Save
`features.backend`, `features.two_way_coupling_enabled`, joint mode, contact
settings, capacities, device and CUDA graph status. Query again after a normal
update to check `last_substep_dt`. The initial value can be null. Active MuJoCo
options describe the first world. Keep readback separate from requested values.

| Prepared path | Options worth testing |
| --- | --- |
| `pure_mujoco` | Dynamic drives, `mujoco_options.iterations`, `ls_iterations`, contact parameters. Check `cone` and `impratio` together. |
| `coupled`, one-way | MuJoCo articulation tracking and VBD contact convergence separately. Object reactions cannot correct the arm. |
| `coupled`, two-way | Also test `coupling_options` when dynamic joints and feedback are confirmed. |
| `pure_vbd` | VBD rigid contact settings. Skip MuJoCo and proxy feedback options. |

Exclude drive gains on prescribed kinematic joints in any path. Automatic
ownership can place all dynamic bodies in MuJoCo. Explicit coupling, VBD
settings or a change in scene composition can change dispatch. Recheck each
trial and separate path changes from within-path comparisons. For internal
DexUni collisions use `solver_cfg.collision_options`. The external Newton
`collision_cfg` controls a separate pipeline.

## Select the next experiment

1. Repeat the baseline to gauge noise. Freeze commands, control interval,
   initial poses, random seeds, geometry, targets, hold durations and success
   checks. Compare one change at a time. Check that the executed command
   sequence still matches, including any hand settling steps.
2. Vary `num_substeps` around the baseline while holding the outer step fixed.
   At 100 Hz with one update per command, 10 and 20 substeps give 1 and
   0.5 ms. Record cost per simulated second separately from startup and planning.
3. Find the first divergent phase. Only combine changes that improved the
   relevant measurements beyond baseline variation.

| Symptom | Evidence and next check |
| --- | --- |
| Approach lag or oscillation | Compare position and velocity targets with measured joints in the same order. Inspect effort saturation, drive damping, stiffness and actuator inertia (`armature`). Check gravity compensation for sustained load error. |
| Fingers close unevenly | Inspect pad contacts and follower error `q_follower - (ratio * q_leader + offset)`. Check drive limits and `newton_mimic_stabilizer` before probing `newton_mimic_solref` or `newton_mimic_solimp`. |
| Impact bounce or ejection | Check initial overlap, collision proxies, margin and gap. Test subdivision and iterations before altering contact compliance. |
| Slow slip or spin | Measure object translation and angular drift in the moving tool frame from settled closure. Check contact duration, friction mixing and contact dimensions. |
| Sudden drop in transit | Align loss of contact, tool acceleration, finger error and effort. Check VBD convergence and, only with two-way feedback, proxy response. |
| Unstable placement | Check support contact, release height and post-release motion through the full hold. Inspect contact resolution and solver convergence. |

For VBD rigid contacts, probe `vbd_options.iterations`, `friction_epsilon` or
`rigid_avbd_contact_alpha` (in [0, 1]) where supported. Test `rigid_contact_history=True`
with `collision_options.contact_matching="latest"` as one combined change.
Two-way probes can bracket `mass_scale` (positive, e.g. 0.5, 1, 2),
`proxy_relaxation` (in [0, 1]) or `iterations` (positive integer). These
control proxy response and passes per substep. Authored body mass stays fixed.

## Check parameter validity

- Resolve exact joint names and regex rules before broader control groups.
  `target_mode` of `none` or `effort` masks both PD gains. Velocity mode masks
  stiffness. `passive_damping` and joint `friction` are separate from drive
  damping. Limit gains matter at joint bounds. Check enforcement before
  interpreting `max_effort` and keep it within hardware limits. Skip
  `max_velocity` without direct evidence of solver support.
- Inspect the imported asset and `asset_physics_mode`. Preserve mode can leave
  overrides inactive. Treat mass, inertia, COM, armature and surface friction
  as calibrated quantities with documented uncertainty. A joint has no
  independent link mass. Use link mass in kg, the body-frame inertia about
  the COM in kg m² and joint-space armature separately. Reject nonphysical
  principal moments and inspect fallback inertia warnings before calibration.
  Positive mass overrides density. Source inertia may be preserved and static
  bodies omit mass data.
- Newton maps `dynamic_friction` to `mu` with no independent static coefficient.
  Check both surfaces. Native MuJoCo Warp takes the componentwise maximum
  at equal priorities without a pair override. Newton's reference VBD uses
  the geometric mean. Confirm the installed private DexUni path before
  assuming the reference rule. With coefficients 1 and 0.25 these rules
  predict 1 and 0.5 respectively.
- For MuJoCo contacts, collision `condim` of 4 or 6 admits torsional friction,
  and 6 admits rolling friction. Material `solref` overrides the `ke`/`kd`
  conversion. Keep material `solimp` separate from mimic impedance.
  Skip restitution without evidence of support. Exclude Default-only
  `linear_damping`, `angular_damping`, `min_position_iters` and `min_velocity_iters`.

## Decide whether to keep a change

Use measured lift after the hold, peak lift, relative slip and each host's
original success checks. Report unavailable evidence as null. For
`ContactSensor.get_data()`, filter `is_valid` and actor pairs, then apply
`impulse_valid` and `friction_valid` separately. Geometry alone cannot establish
a measured load. A PD estimate alone cannot prove actuator saturation.
Reject nonfinite states, implausible motion, truncated runs and capacity
overflows. Preserve failed trials with their first failure phase.

Retest the unchanged candidate against a matched baseline on a held-out
object, grasp or task. Never optimize the grasp, trajectory, kinematics or
success threshold, attach the object or overwrite measured states to pass.
If evidence is insufficient, report the limitation and preserve replay inputs
and diagnostics for reproduction.

## Source anchors

- `embodichain/lab/sim/cfg/{physics,articulation,rigid}.py` and
  `embodichain/lab/sim/spawn/descriptors.py` own configuration and lowering.
- `embodichain/lab/sim/sensors/contact/sensor.py` defines row validity.
- In the installed SDK, inspect `dexsim/scene/_scene.py`,
  `dexsim/engine/newton_physics/solvers_cfg.py` and
  `dexsim/_dexuni_option_contract.py` for dispatch, bounds and accepted keys.
- Compare `mujoco_warp/_src/collision_core.py` (`contact_material_params`) and
  `newton/_src/solvers/vbd/rigid_vbd_kernels.py` (`_average_contact_material`)
  when investigating material mixing.
