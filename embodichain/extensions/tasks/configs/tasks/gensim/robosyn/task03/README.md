# Task03: Dry pouring motion

Both deployments use Default physics and the generated cup, empty bottle and
workcell. They retain cup/bottle grasps, the cup-relative tilt and restore
sequence, vessel set-down, and both arm returns. There is no fluid object,
particle initialization or fluid observation. Acceptance covers the retained
rigid-object and arm conditions; it does not establish water transfer.

Use the [suite preparation instructions](../README.md) with `task=3`,
`name=water_pouring` and either embodiment. The built-in main camera records
the dry motion with `--renderer rt`. No Newton or MuJoCo upgrade is required
by this configuration.

The [original liquid demo](https://github.com/DexForce/EmbodiChain/pull/1362)
used a different runtime and measured received water. Those results do not
qualify these selectors.

## Shared-runtime cold run

Tianji completed 9/9 segments and all five terminal conditions from reset on
DexSim `0.6.0rc2` with the installed MuJoCo pair `3.15.0`, without historical
grasp or collision caches. The 2410-frame main-camera recording was decoded
and checked through the bottle tilt and vessel return. The bottle reached
102.61 degrees from upright during the dry tilt.

On Default physics, Franka lifted the cup by 79.45 mm, but stopped at the
first segment because the cup tilted 22.38 degrees against the existing
12-degree limit. This is not a completed dry demonstration.
