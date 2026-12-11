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
