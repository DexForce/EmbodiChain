# First Run

Follow {doc}`install` and {ref}`verify the installation <verify-install>`.
From a source checkout, {ref}`create a scene <first-run-scene>` with the SDK.
With the official extensions installed, you can also
{ref}`preview a task <first-run-task>` directly from the installed package.

(first-run-scene)=
## Create your first scene

From the repository root, drop a cube onto a table. This first lesson runs
100 physics steps on a CUDA GPU with Newton and DexUni.
It needs no window, recording or asset downloads. For a CPU example,
see the {doc}`simulation manager guide </overview/sim/sim_manager>`.

```bash
python -m scripts.tutorials.basics.scene
```

The cube centre should settle near **0.425 m**. Continue with
{doc}`/tutorial/basics/objects` to compare friction and shape, or start
{doc}`/tutorial/robotics/index` to add a Panda arm. Browse
[runnable examples](https://github.com/DexForce/EmbodiChain/blob/main/examples/README.md)
for demos with an installed SDK.

### Record a scene with mesh assets

The {doc}`scene recording lesson </tutorial/data/video>` adds a chair.
This separate script needs a working renderer and video encoder in headless mode.

```bash
python scripts/tutorials/sim/create_scene.py --headless --max_steps 1000
```

The script stops automatically and prints the recording path. If SDL reports
no available video device on a headless server, try `SDL_VIDEODRIVER=dummy`
with a compatible offscreen build. Omit `--headless` for the native viewer.

### Watch with WebRTC

WebRTC streams DexSim's rendered view to your browser and shows the simulation's
startup information. This read-only viewer requires a WebRTC-enabled DexSim
build and a Linux host with an NVIDIA GPU that supports NVENC.

```bash
python scripts/tutorials/sim/create_scene.py --web --max_steps 100000
```

Open the address printed in the terminal, `http://127.0.0.1:8765/` by default.
For remote connections, see the [WebRTC networking and media requirements](https://github.com/DexForce/EmbodiChain/blob/main/embodichain/lab/visualization/README.md#dexsim-boundaries).

### Inspect with Viser

Run `python scripts/tutorials/sim/create_scene.py --viser` and open the endpoint
printed in the terminal. If the simulator runs on a remote host, forward its
loopback port. For the default port, run

```bash
ssh -N -L 8080:127.0.0.1:8080 user@worker-host
```

See {doc}`/overview/sim/visualization/viser` for browser setup details.

(first-run-task)=
## Preview an official task

This example requires the {ref}`official extensions <official-task-environments>`.
Run `embodichain doctor` to check that both packages have the same version.
Check that `embodichain show-task repeated_pick_place` lists the Franka
deployment, then preview it on a machine with a display.

```bash
embodichain run-task \
  --gym_config embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.franka.yaml \
  --physics newton --preview
```

The deployment provides two environment variants. `--physics newton` selects
the DexUni variant so you can inspect the Franka robot and cube. Add `--web` to the command to watch the task in the WebRTC viewer.
See {doc}`/guides/run_task` for display and preview controls, or
{doc}`/resources/assets` for asset setup. To run and edit the program, follow
{doc}`/overview/task_program/quickstart`.
