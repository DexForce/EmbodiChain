# MicroDuck policies on DexUni

This example runs Pollen Robotics' public MicroDuck ONNX policies in an
EmbodiChain DexUni World. The source geometry, joint limits, drives and props
are imported in source units. The actor receives 61 observations and writes 14
actions at 50 Hz. Reports identify the actual DexUni dispatch and SDK version.

## Run

Use an EmbodiChain environment with the repository's DexSim wheel and install
`onnxruntime` and `colorama` in that environment. Video capture also uses
`PyOpenGL`, system FFmpeg and an EGL-capable renderer.

```bash
embodichain run-example learning/microduck_policies --list
embodichain run-example learning/microduck_policies --prepare --all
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
in [the example catalog](_catalog.py).

Add `--trace` to capture poses and a local geometry sidecar for the
[MicroDuck Motion Lab](motion_lab/README.md).
