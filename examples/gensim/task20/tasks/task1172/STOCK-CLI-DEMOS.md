# Task1172 stock-CLI demonstrations

These opt-in selectors reproduce the demonstration actions from reset: open
the drawer, put the apple and orange on the plate, close the drawer, and park.
The reference executions below used EmbodiChain main
`32eaf155aa91ce9e87359db6e0f0314d740e688e`, DexSim `0.7.0rc1`, the
`default` physics backend, seed 0, and 25 Hz. No recorded motion is an input.

| Embodiment | Reference execution | Max opening / closed position |
| --- | ---: | ---: |
| Franka | 63.80 s | 190.97 / 0.00 mm |
| UR10 | 63.60 s | 194.56 / 0.00 mm |
| Tianji | 68.08 s | 193.46 / approximately 0.00 mm |

An isolated repeat of UR10 with the frozen inputs, without grasp-label files,
reproduced the 63.60 s episode, 194.56 mm opening, and zero terminal opening.
The fruit each had an individual 1.52 s native support observation. This does
not mean they satisfied a common support window. The opt-in configurations
retain the unresolved shared support and original full-task outcomes; they
are not strict native qualifications.

In the [paired checks](../../README.md#paired-reset-checks), Tianji used
the same plate-relative offset for the orange hover and release, with
32 mm release clearance. It executed all 23 segments in 68.08 s in Conda
and 68.12 s in Docker.

## Run from the repository root

Use the [shared preparation and launch steps](../../README.md#stage-assets-and-inspect-a-deployment) with `task=1172` and the selected robot. The results above refer to the earlier recorded runs.
