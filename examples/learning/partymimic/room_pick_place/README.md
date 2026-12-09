# RP1 room pick-and-place

RP1 picks up four household objects from the dining table, walks to the coffee
table, and releases each object into its matching receptacle. The scripted
route supplies sparse5 pose references to the published PartyMimic RP1 actor.
The wrist controller tracks the grasp and release poses with IK, and both wrists
carry the same simulated parallel jaws used by the H1 demo. The object stays
free in MuJoCo and is held by the finger pads.

| Case | Object | Receptacle |
| --- | --- | --- |
| `juice-basket` | Juice carton | Bread basket |
| `apple-bowl` | Red apple | Ceramic bowl |
| `peaches-wood-tray` | Canned peaches | Wooden tray |
| `mug-wire-basket` | Red coffee mug | Wire basket |

## Reproduce the rollouts

Use an EmbodiChain Python environment with Git and OpenUSD. The reference run
used Python 3.12, MuJoCo 3.17.0, and ONNX Runtime 1.26.0. The existing
[PartyMimic example](../README.md) documents the robot and controller sources.
This example downloads the pinned RP1 model, torso visual, and ONNX actor on
first use. Its per-case configs include the authored room geometry, grasp
references extracted from the H1 runs, and the calibrated motion parameters.
The compact collision meshes and parallel-jaw description ship with the
example.

```sh
python -m pip install mujoco==3.17.0 onnxruntime==1.26.0 usd-core
embodichain run-example learning/partymimic/room_pick_place run \
    --output outputs/rp1-room-demo
```

For one task, add `--case mug-wire-basket`. The command writes
`runs/<case>/scene.xml`, `trace.npz`, and `task.json` below the output directory.
The JSON records the measured lift, contact during transport, and final
receptacle support after opening the gripper. A successful run sets
`complete_task: true` and has `payload_attachments: 0`. The controller requires
at least 0.90 seconds of verified post-release support.

## Render the four-panel video

Use a DexSim environment with OfflineRT and DLSS Ray Reconstruction on an
NVIDIA GPU, plus `ffmpeg` and `ffprobe`. The first render downloads the
[288 MiB room and prop visual bundle](https://huggingface.co/datasets/DexForceAI/embodichain_data/tree/5e31b54dadc7dadb7a23fdc17a23f62d1969bf8d/examples/rp1-room-pick-place/v1)
and checks the pinned SHA-256. The [asset credits](ASSET_CREDITS.md) identify
the sources, licenses, and collision-mesh adaptations.

```sh
embodichain run-example learning/partymimic/room_pick_place render \
    --output outputs/rp1-room-demo
```

The renderer replays the recorded simulation and writes `clips/<case>.mp4`
plus a 1080p comparison at `rp1_room_pick_place.mp4`. The four panels follow the
order in the table, from upper left to lower right. The carry is played at
1.65× speed, with grasp and release at simulation speed. Use `--case` to render
only one clip.
