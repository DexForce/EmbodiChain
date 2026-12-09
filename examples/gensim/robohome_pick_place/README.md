# RoboHome cup-on-tray example

Generate a RoboHome apartment shell, place local task assets and run a verified
dual-UR5 pick-and-place task through GenSim. The example uses the bundled
`demo_1br` floorplan, seed 42 and local GLBs for the table, cup and tray.

## Run

Install the optional adapter in the active EmbodiChain GenSim environment.
Prepare a RoboHome checkout with its shell dependencies and Blender as
described in the [provider setup guide](../../../tools/robohome_provider/README.md#install).
The example has been exercised with RoboHome revision `efcdac134940671bcfcd8675af619d88aa3fbc87`.
It uses a headless EmbodiChain RT camera for RGB and instance masks.

Run from the EmbodiChain repository root with a fresh output directory.

```bash
embodichain run-example gensim/robohome_pick_place outputs/robohome-cup-tray \
    --embodichain "$PWD" \
    --robohome /path/to/external/RoboHome
```

`--embodichain` selects the checkout that supplies the runtime configuration and
scripted Task Engine responses. The example measures the cup and tray bounds
with native instance masks, then submits the task-conditioned scene request
using the rendered RGB and scripted responses. GenSim qualifies the resulting
scene package, prepares the deployment and executes Pick and Place.

The default uses a calibrated top-down cup grasp. Pass `--sampled-grasp` to
exercise native grasp-label preparation and automatic grasp selection. The
execution report records the outcome of each attempt.

| Output | Contents |
| --- | --- |
| `preview/task-view.png`, `preview/room-rt.png` | Planning input and room overview |
| `run/scene/generated_scene.json`, `run/scene/scene.usdz` | Verified scene manifest and runtime package |
| `run/qualification/scene_qualification.json` | Bound task roles and placement checks |
| `run/prepared/deployment/task.yaml` | Runnable Task Program deployment |
| `run/execution_report.json` | Measured simulation outcome |
