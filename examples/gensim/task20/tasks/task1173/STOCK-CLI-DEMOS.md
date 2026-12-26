# Task1173 stock-CLI demonstrations

These opt-in selectors reproduce cup placement, the pouring motion, pot
return, and the bell press and release from reset. No liquid transfer is
claimed. The reference executions below used EmbodiChain main
`32eaf155aa91ce9e87359db6e0f0314d740e688e`, DexSim `0.7.0rc1`, the
`default` physics backend, seed 0, and 25 Hz. No recorded motion is an input.

| Embodiment | Reference execution | Max tilt | Max bell press |
| --- | ---: | ---: | ---: |
| Franka | 64.20 s | 60.79° | 5.94 mm |
| UR10 | 52.12 s | 58.23° | 5.94 mm |
| Tianji | 60.24 s | 55.12° | 5.94 mm |

An isolated repeat of Tianji with the frozen inputs and two matching
grasp-label files ran for 59.08 s, reached 55.17° of tilt, and reproduced the
5.94 mm press and release. The cup and pot passed the separate terminal
support observations. The opt-in configurations retain the unresolved
shared support and original full-task outcomes; they are not strict native
qualifications.

For the [paired checks](../../README.md#paired-reset-checks), the Tianji
pot path uses a consistent world orientation for the cup reference frame.
Both runs executed all 12 segments (Conda 64.44 s, Docker 64.48 s).

## Run from the repository root

Use the [shared preparation and launch steps](../../README.md#stage-assets-and-inspect-a-deployment) with `task=1173` and the selected robot. The results above refer to the earlier recorded runs.
