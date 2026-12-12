# Task Program fault recovery

Run a disturbance against a real simulation, then inspect the recovery and
measured task outcome. Each scenario injects a scene, controller, or feedback
fault at a named execution boundary. The Task Program selects the recovery
action through its existing execution policy.

## Run a case

Use an installed EmbodiChain environment with the current checkout's
dependencies. The reference runs use Linux, Python 3.12, CUDA, and DexSim
`0.6.1rc1`. The lab loads the packaged robot and scene assets and downloads
missing assets on first use. HandOver and Drawer Storage also prepare validated
grasp labels for their mounted grippers before the run. HandOver can spend
10 minutes or more on this first-run step. Later runs reuse the labels for the
same assets and grasp settings.

```bash
embodichain run-example sim/task_program/recovery --help
embodichain run-example sim/task_program/recovery hand-over --help
embodichain run-example sim/task_program/recovery hand-over \
  --mode once --output outputs/task_program/hand-over-once
embodichain run-example sim/task_program/recovery hand-over \
  --mode disabled --output outputs/task_program/hand-over-disabled --no-video
```

Use a new or empty output directory for each run. Pass `--no-video` to skip
writing video while retaining the checks. The single-fault HandOver reference
run takes about 31 seconds of simulation time. HandOver video recording can
buffer several GB of host memory. Office recordings use the deployment's native
third-person camera with Hybrid and DLSS Ray Reconstruction.

`dynamic-obstacle` and the two parallel motion modes require
[cuRobo V2-Fast v0.9.0](https://github.com/NVlabs/curobo/releases/tag/v0.9.0)
installed in the same Python environment.

## Scenarios and expected results

The selectors in the first column follow `embodichain run-example sim/task_program/recovery`.
Append `--output <directory>` to run the selected mode.

| Selector | Fault and acceptance |
| --- | --- |
| `hand-over --mode once` | Open the source UR5 gripper during receiver approach. The can falls, a new HandOver reacquires it, and the original delivery validator passes. |
| `hand-over --mode disabled` or `--mode persistent` | Disable workflow recovery or repeat the loss through both recovery attempts. The program rejects delivery and enters a safe hold. |
| `pick-place --mode target-shift` or `--mode target-shift-wide` | Move the cube before grasp. The former applies a force pulse, and the latter moves the cube roughly 12 cm. One replan reaches the moved cube and the original place target passes. |
| `pick-place --mode missed-grasp` | Hold the gripper open through the first acquisition check. The runtime retries the same Pick invocation and completes Place. |
| `pick-place --mode place-drop` or `--mode place-drop-offset` | Open the gripper during Place approach. The offset mode also moves the falling cube sideways. The workflow runs a measured Pick and retries Place. |
| `pick-place --mode settle-pulse` or `--mode settle-persistent` | Move the cube after release. A single pulse resets the measured stability count and the placement passes. Repeated pulses expire the stability window. |
| `dynamic-obstacle` or `dynamic-obstacle --wide-obstacle` | Move a kinematic cuboid onto the planned Cartesian route. The runtime uses the updated collision world and reaches the original target. The wide case checks at least 8 cm of measured detour. |
| `motion-feedback --mode replan`, `--mode no-replan`, or `--mode persistent` | Offset a joint drive target. Valid observations trigger a replacement plan when budget is available. Zero budget or repeated divergence produces a safe stop. |
| `motion-feedback --mode feedback-loss` | Make required tracking feedback unavailable. The runtime cancels and holds before dispatching more motion. |
| `motion-feedback --mode parallel` | Fail tracking on one arm in Arena 0. The peer lane is cancelled in that arena and Arena 1 continues with active mask `[false, true]`. |
| `press --mode fallback`, `--mode disabled`, or `--mode blocked` | Constrain the wrist so the nominal press cannot be planned. A declared 90° roll can press the button. An infeasible set of candidates emits zero motion commands. |
| `pour` | Limit the CobotMagic gripper to 1 N on a 250 g bottle. The lift validator rejects the episode before pouring. |
| `drawer --mode recover` or `--mode disabled` | Move the drawer rail to its open target during approach. One local replan confirms the rail position and the program resumes loading and closure. Zero budget stops before loading. |
| `push --mode recover` or `--mode disabled` | Displace the cube 8.5 cm before contact. One local replan reaches the original target. Zero budget stops on the same disturbance. |
| `stack --mode recover` or `--mode disabled` | Open the right gripper during stacking. One workflow recovery reacquires the dropped upper block and completes the original stack. Zero budget stops on the same loss. |

Use `--mode baseline` for `hand-over`, `pick-place`, `motion-feedback`, `press`,
`push`, and `stack`. Motion feedback also has `--mode parallel-baseline`.
Use `--baseline` for `dynamic-obstacle` and `pour`.

## Inspect the evidence

Every case writes `report.json` and `runtime.json`. Case-specific additional
files include `timeline.json`, `paths.json`, and `program.json`. By default
the cases also record `native.mp4`.

`report.json.success` marks the scenario check. A stop case can pass its
scenario check with `episode_accepted: false` or a false completion mask.
Inspect the event sequence, grasp or motion evidence, and measured validators
to identify the outcome. Drawers, handovers, and stacks use the original
deployment's task validators.
