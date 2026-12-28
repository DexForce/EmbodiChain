# Task1171 / Franka stock-CLI sample

`task.franka.yaml` is an opt-in reproduction of the can set-down,
withdrawal, and regrasp sequence, followed by placing the bottle and cup.
It uses the standard configured Task Program launcher, without recorded motion,
package-local Python, or bundled SDK wheels as inputs.

The sample requires three seconds of native support for the upright can on
the table before the second grasp. Its terminal checks verify three seconds
of native support per object, in separate windows. It uses the calibrated
release and support tolerances in `task_program/integration.franka.yaml`.
This is distinct from the archived acceptance contract. The sample does not
qualify its original full-task acceptance or shared-support window.

## Run from the repository root

Use the [shared preparation and launch steps](../../README.md#stage-assets-and-inspect-a-deployment) with `task=1171` and `robot=franka`.

## Verified result

With a 25 mm approach and a narrower direction filter for the can grasp,
Franka executed all 13 segments in 78.88 s in each environment. The table,
tray and coaster support checks were unchanged.

## Earlier result on `32eaf155`

Two fresh-process runs from reset with seed 0 on an RTX 5060 Ti completed
all 13 segments in 86.32 simulated seconds each. The can passed its three
seconds of table support before regrasp. After bottle release, the bottle
and can each passed three seconds of support, and all three objects passed
their separate terminal support windows. After its initial tray support check,
the can tilted at most 0.56 degrees; the bottle's final tilt was 0.24 degrees.
