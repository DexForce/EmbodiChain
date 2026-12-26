# Task03: Dry pouring motion

Both deployments use Default physics and the generated cup, empty bottle and
workcell. They retain cup/bottle grasps, the dry tilt and restore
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

## Grasp and return paths

On Franka, the left TCP approaches the cup from the side to keep the
wrist clear during the tilt. The grippers have separate closure commands
for the cup and bottle. Both open hands move clear before the joint-space
returns. On main `c7a128a9`, the final cup and bottle position errors
were 3.37 mm and 3.41 mm in both installations. Cup uprightness is checked
at set-down and after return, not while held. This is a dry-motion check;
it does not test liquid transfer or require the mouth to be centered over
the cup.

On Tianji, the open hand first rises above the bottle without turning.
Only then does it rotate toward the parking posture. The bottle must remain
within 35 mm of its target after both arms have returned, not just at release.

## Historical compatibility runs (DexSim 0.6.0rc2)

Tianji completed 9/9 segments and all five terminal conditions from reset on
DexSim `0.6.0rc2` with the installed MuJoCo pair `3.15.0`, without historical
grasp or collision caches. The 2410-frame main-camera recording was decoded
and checked through the bottle tilt and vessel return. The bottle reached
102.61 degrees from upright during the dry tilt.

An earlier Franka selector stopped during pickup on the in-hand cup tilt
check. The dry Franka demonstration no longer tests uprightness in hand.
It still requires the placed cup to finish within 12 degrees of upright.
The open right gripper lifts and clears the bottle before parking.
The corrected Docker run completed 9/9 segments and 5/5 final checks,
with 27.54 mm bottle error against the unchanged 35 mm limit.
