# MicroDuck policies on DexUni

This example runs Pollen Robotics' public MicroDuck ONNX policies in an
EmbodiChain DexUni World. The source geometry, joint limits, drives and props
are imported in source units. The actor receives 61 observations and writes 14
actions at 50 Hz. Reports identify the actual DexUni dispatch and SDK version.

## Run

For live playback and headless evaluation, use the Playground with the same
actors and native scenes. The examples below also support capture and trace export.

```bash
embodichain playground list --robot MicroDuck
embodichain playground run microduck-roulade
embodichain playground run --robot MicroDuck --scenario basketball --headless --json
```

Use an EmbodiChain environment with the repository's DexSim wheel and install
the matching `embodichain-extensions` package, `onnxruntime` and `colorama`
in that environment. The [MicroDuck actor](../../../docs/source/resources/models/policy/locomotion.md)
runs the main and optional fallback graphs and owns LSTM memory. Video capture also uses
`PyOpenGL`, system FFmpeg and an EGL-capable renderer.

```bash
embodichain run-example learning/microduck_policies --list
embodichain run-example learning/microduck_policies --prepare --policy roulade
embodichain run-example learning/microduck_policies --policy roulade --no-video
```

Asset preparation verifies the actor digests and materializes the pinned
source checkouts. Playback resolves only prepared local inputs. Set `--cache`
to share a prepared input directory and `--output` to select report and video
paths. Each case starts a fresh world when run with `--all`.

The official cases include recovery from a supine pose, a commanded sit and
rise, a front roll, and left and right kicks. The ball case uses the same
DexUni rigid dispatch for the robot and the independently moving ball.

## Attribution

Pollen Robotics publishes the [ONNX actors](https://huggingface.co/pollen-robotics/microduck-policies)
and [MicroDuck MJCF](https://github.com/pollen-robotics/microduck_rl) under
Apache-2.0. The upstream STL meshes retain their
[CC BY-NC-SA 4.0 license](https://github.com/pollen-robotics/microduck_rl/blob/29fe1f1a50ba2f05f196c3979da8b42622413d21/LICENSE-MODELS.md).
The [BAM motor model](https://github.com/Rhoban/bam) parameters and controller
come from Rhoban's Apache-2.0 release. The version and digest references live
in the [release manifest](../../../extensions/src/embodichain/extensions/playground/scenarios/microduck/replays.json)
and [scene sources](../../../extensions/src/embodichain/extensions/playground/scenarios/microduck/_catalog.py).

Add `--trace` to capture poses and a local geometry sidecar for the
[MicroDuck Motion Lab](motion_lab/README.md).

## Extended policies

The catalog adds Pollen's remaining released behaviors, Vottivott's
basketball, platform, wall and ladder scenes, and HD1910 variants. Use
`--list` for the IDs. The catalog includes a local ONNX route for the 318 Lab
jump through `--policy jump --checkpoint PATH`; its published file digest is
checked. Webster lacks a public actor and the documented Dance10 export was
unavailable when checked.

The community scenes use mjlab only during explicit `--prepare` to export
their seeded reset state, positions of props, and initial controller
settings. DexUni owns every subsequent playback step. Use the release's
Python 3.12 setup with mjlab 1.3.0, rsl-rl-lib 5.0.1, MuJoCo 3.10.0,
MuJoCo Warp 3.8.1 and Warp 1.12.1 for export. To select it independently
of the playback environment, set `MICRODUCK_SCENE_PREPARATION_PYTHON`
to its Python interpreter. For an environment with separate package paths,
`MICRODUCK_SCENE_PREPARATION_PYTHONPATH` sets the exporter’s Python path.
Prepare and replay with the same seed. With both environments configured,
use `--prepare --all` followed by `--all --no-video` to verify the full
public catalog.

```bash
embodichain run-example learning/microduck_policies --prepare --policy basketball
embodichain run-example learning/microduck_policies --policy basketball --no-video
```

The exported setup retains the selected sensor lag, motor lag range and
reset calibration. The native adapter runs the exported actor with this
setup, including the LSTM hidden state for basketball. Basketball, the desk
climb, and roller crouch use 2.5 ms DexUni integration steps with the source
5 ms motor cadence. Reports include the source, solver, seed, and measured motion. The long jump and the separate
stages of climbing are exploratory replays. A completed duration only
reports that the native rollout ran its configured horizon.

Community weights come from their versioned upstream sources. The
[MicroDuck Playground notice](https://github.com/Vottivott/microduck-playground/blob/c1ba96f596df5e99829cbb6590971eca97d96e2d/NOTICE)
describes source and hardware terms. [The HD1910 release](https://github.com/Ley-WL/microduck-rl/tree/4a4a34a5ab0bbef5b9229e7759abdac8030a149d)
supplies the HD1910 inputs. Prepared local geometry retains its upstream terms.
