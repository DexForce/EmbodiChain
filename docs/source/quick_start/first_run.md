# First Run

Follow {doc}`install` and {ref}`verify the installation <verify-install>`.
Run the slider below with the SDK alone. You can also
{ref}`create a scene from a checkout <first-run-scene>` or
{ref}`preview an official task <first-run-task>` with the extensions installed.

(first-run-external)=
## Run your own task with the SDK

Activate the environment containing the SDK from this checkout or a paired
release. From a writable directory outside the repository, create a new
project and install it into that environment. If you created the environment
with `uv sync`, use `uv pip install -e '.[test]'` in place of the pip command
below.

```bash
embodichain doctor
embodichain new project my_robot
cd my_robot
python -m pip install -e '.[test]'
python -m pytest tests
embodichain show-task my_robot.tasks:slider
python -m my_robot
```

The generated project owns its task registration, deployment YAML, and
one-joint URDF. The test checks discovery and asset resolution. The last
command runs a headless CPU simulation and prints the slider's initial and
final positions. The final position should be closer to the 0.1 m target.
Choose a new directory name if `my_robot` already exists.

(first-run-scene)=
## Create your first scene

From the repository root, run the scene tutorial.

```bash
python scripts/tutorials/sim/create_scene.py --headless
```

The terminal prints simulation step and FPS logs once the scene is running.
Press `Ctrl+C` to stop. Omit `--headless` to open the DexSim viewer on a machine
with a display, or add `--device cuda` to the headless command to select the GPU.

See {doc}`/tutorial/create_scene` for the code walkthrough.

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
Inspect the deployment without starting a simulator first.

```bash
embodichain task-program inspect \
  embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.franka.yaml
```

A successful inspection reports the compiled segments and calls. To open
the Franka pick-and-place scene on a machine with a display, run

```bash
embodichain run-task \
  --gym_config embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.franka.yaml \
  --preview
```

The preview opens the initialized scene so you can inspect the Franka robot
and cube. Add `--web` to the command to watch the task in the WebRTC viewer.
See {doc}`/guides/run_task` for display and preview controls, or
{doc}`/resources/assets` for asset setup. To run and edit the program, follow
{doc}`/overview/task_program/quickstart`.
