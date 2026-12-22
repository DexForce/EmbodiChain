# Example gallery

**[Open the Streaming DAgger replay](https://dexforce.github.io/EmbodiChain/main/examples/streaming.html)** to compare three Panda policies on the same targets. No installation required.
For step-by-step lessons start with the [simulation fundamentals](https://dexforce.github.io/EmbodiChain/main/tutorial/basics/index.html).

```bash
embodichain run-example --list --featured
embodichain run-example --list
embodichain run-example learning/dagger/streaming --output outputs/panda-stream --open
```

<!-- featured:start -->

### Core workflows

| | |
| --- | --- |
| [![Learn while simulating](../docs/source/_static/examples/featured/streaming.jpg)](https://dexforce.github.io/EmbodiChain/main/examples/streaming.html)<br>**[Learn while simulating](https://dexforce.github.io/EmbodiChain/main/examples/streaming.html)**<br>Watch a Panda learn from expert corrections while the simulator supplies new trajectories. Compare three policies on the same eight goals.<br><sub>Linux, official extensions and CPU physics</sub><br>[Run](learning/dagger/streaming/README.md) · [Lesson](https://dexforce.github.io/EmbodiChain/main/tutorial/advanced/streaming.html) | [![One task, multiple robots](../docs/source/_static/atomic_actions/embodiment_switching/single-arm-comparison.png)](https://dexforce.github.io/EmbodiChain/main/examples/embodiments.html)<br>**[One task, multiple robots](https://dexforce.github.io/EmbodiChain/main/examples/embodiments.html)**<br>Keep the PickUp and Place calls fixed. Swap the arm, hand and tool calibration, then measure the outcome.<br><sub>Official extensions and CPU physics</sub><br>[Run](sim/atomic_skill/README.md) · [Lesson](https://dexforce.github.io/EmbodiChain/main/tutorial/atomic_skills.html) |
| [![From instruction to execution](../docs/source/_static/examples/featured/instruction.jpg)](https://dexforce.github.io/EmbodiChain/main/examples/instruction.html)<br>**[From instruction to execution](https://dexforce.github.io/EmbodiChain/main/examples/instruction.html)**<br>Turn a scripted tabletop instruction into a semantic graph, bind it to a dual UR5 and inspect measured execution.<br><sub>Extensions and GenSim, CPU physics</sub><br>[Run](gensim/scripted_pick_place/README.md) · [Lesson](https://dexforce.github.io/EmbodiChain/main/guides/gensim_scripted_deployment.html) | [![One demonstration, many experiences](../docs/source/_static/examples/featured/expansion.jpg)](https://dexforce.github.io/EmbodiChain/main/examples/expansion.html)<br>**[One demonstration, many experiences](https://dexforce.github.io/EmbodiChain/main/examples/expansion.html)**<br>Vary a planned UR5 task and a demonstration-driven Franka trajectory. Inspect aligned motion, RGB-D and physical checks.<br><sub>Source checkout, extensions, CUDA, LeRobot and FFmpeg</sub><br>[Run](expansion/engine/showcase/README.md) · [Lesson](https://dexforce.github.io/EmbodiChain/main/tutorial/data/expansion.html) |

### Technology highlights

| | |
| --- | --- |
| [![Multiphysics in one world](../docs/source/_static/examples/featured/cloth.jpg)](https://dexforce.github.io/EmbodiChain/main/examples/cloth.html)<br>**[Multiphysics in one world](https://dexforce.github.io/EmbodiChain/main/examples/cloth.html)**<br>Watch a sewn panel drape over a beam as a gel cube compresses on impact.<br><sub>CUDA, DexUniCHA, OfflineRT and FFmpeg</sub><br>[Run](sim/dexunicha/README.md) · [Lesson](https://dexforce.github.io/EmbodiChain/main/tutorial/advanced/multiphysics.html) | [![Grasp inside a 3D scan](../docs/source/_static/examples/featured/gaussian.jpg)](https://dexforce.github.io/EmbodiChain/main/examples/gaussian.html)<br>**[Grasp inside a 3D scan](https://dexforce.github.io/EmbodiChain/main/examples/gaussian.html)**<br>See the same physical grasp from a fixed camera and a wrist camera inside a Gaussian scene.<br><sub>Extensions, Gaussian rendering GPU and FFmpeg</sub><br>[Run](gym/gaussian_pick_place/README.md) · [Lesson](https://dexforce.github.io/EmbodiChain/main/tutorial/data/camera.html) |
| [![Recover after a disturbance](../docs/source/_static/examples/featured/recovery.jpg)](https://dexforce.github.io/EmbodiChain/main/examples/recovery.html)<br>**[Recover after a disturbance](https://dexforce.github.io/EmbodiChain/main/examples/recovery.html)**<br>Move the cube 8.5 cm before contact. See a Task Program replan the push toward its original goal.<br><sub>Extensions, CUDA and video encoding</sub><br>[Run](sim/task_program/recovery/README.md) · [Lesson](https://dexforce.github.io/EmbodiChain/main/tutorial/task_program.html) | [![Differentiate a robot trajectory](learning/differentiable_toppra/assets/showcase.png)](https://dexforce.github.io/EmbodiChain/main/examples/retiming.html)<br>**[Differentiate a robot trajectory](https://dexforce.github.io/EmbodiChain/main/examples/retiming.html)**<br>Compare two Franka trajectories before and after optimizing free path nodes through a duration gradient.<br><sub>CPU and browser with Plotly, Matplotlib, Trimesh and yourdfpy</sub><br>[Run](learning/differentiable_toppra/README.md) · [Lesson](https://dexforce.github.io/EmbodiChain/main/tutorial/trajectory_planning.html) |
<!-- featured:end -->

## Explore by capability

| Area | More examples |
| --- | --- |
| Multiphysics | [Soft contact](sim/dexunicha/) · [Material points](sim/mpm/) · [Attachments](sim/attachments/) |
| Rendering and perception | [Gaussian scenes](gym/gaussian_pick_place/) · [Sensors](sim/sensors/) |
| Manipulation | [Motion](sim/motion/) · [Atomic Skills](sim/atomic_skill/) · [Assembly](sim/assembly/) |
| Task Programs | [Direct execution](sim/task_program/) · [Recovery](sim/task_program/recovery/) |
| Generative simulation | [GenSim workflows](gensim/) |
| Data generation | [Expansion](expansion/) · [Grouped randomization](expansion/grouped_scene_randomization/) · [Online datasets](data_pipeline/) |
| Learning | [Policies and dynamics](learning/) · [ACT](learning/act/) · [Streaming DAgger](learning/dagger/streaming/) · [DAgger](learning/dagger/) |
| Integrations | [MCP](mcp/) · [Grasp labeling](toolkits/grasp_labeling/) |

## All examples

The full list includes support modules and individual workflow stages.
Options following a script path go to the script. Use the linked guides for dependencies.

<details>
<summary>Installation, command syntax and additional demonstrations</summary>

The SDK includes the example scripts. Examples that use official tasks, robots,
models, or benchmarks also require `pip install 'embodichain[extensions]'`.

The [Gaussian scene Pick/Place example](gym/gaussian_pick_place/README.md)
records the official `gaussian_pick_place` task deployments from the task
extension, using standardized public 3DGS backgrounds, independent collision
supports, and third-person/wrist RGB cameras.
Use `embodichain run-example gym/gaussian_pick_place/run --scene office`.

The [Gaussian rendering capability showcase](sim/gaussian_rendering_showcase.py)
demonstrates DexSim 0.7.0+ 3DGS features through EmbodiChain's public APIs using
self-contained procedural 3DGS assets: `splatting` / `hybrid_ray_tracing` /
`ray_tracing` approaches with `approximate_lambert` relighting and mirror
reflections, world-space `normal` and Entity ID `mask` outputs,
`depth_opacity_threshold` control, per-camera `depth` vs `radial` sorting, and
differentiable CUDA 6-DoF pose and color-gain fitting via
`SimulationManager.bind_gaussian_capture()`.
Use `embodichain run-example sim/gaussian_rendering_showcase`.

Use the path of any Python script under this directory, with or without `.py`:

```bash
embodichain run-example --list
embodichain run-example sim/motion/planners/curobo_planner --help
embodichain run-example learning/act/train --help
embodichain run-example learning/nerd --help
embodichain run-example learning/lewm/cube --help
embodichain run-example learning/rwm --help
embodichain run-example learning/rigidformer demo --help
embodichain run-example sim/atomic_skill --skill place --variants 8
embodichain run-example sim/atomic_skill/coordinated_pickment --help
```

The [DexUniCHA examples](sim/dexunicha/README.md) drape a sewn cloth over a
beam, drop a deformable cube and pack a jar into a flexible bag with a W1.
Both support a native viewer, headless physics and offscreen MP4 recording.
Both require CUDA. The cloth example generates its meshes.
The W1 example requires the V030 parallel-gripper URDF and its mesh files.

```bash
embodichain run-example sim/dexunicha/cloth_and_gel --headless
embodichain run-example sim/dexunicha/w1_gift_bag --help
```

The DexUni pouring example plans a fresh Franka grasp, pour and place sequence
with live fluid physics. It requires CUDA and a DexSim build with DFSPH support:

```bash
embodichain run-example sim/demo/franka_dexuni_pour_demo --help
```

The [X-Humanoid hand-motion example](sim/motion/x_humanoid_hand_motion.py)
records a right-hand wave, left wrist turn and two-hand reach with a fixed
upper-body camera. It writes a 30 fps MP4 and a JSON trajectory with the joint
names, gesture intervals and radian samples. The example loads the
[published robot assets](../docs/source/resources/robot/x_humanoid/tiangong3.md)
and requires a DexSim OfflineRT environment with FFmpeg and libx264.

```bash
embodichain run-example sim/motion/x_humanoid_hand_motion --robot XHumanoidTianyi2Pro
embodichain run-example sim/motion/x_humanoid_hand_motion --robot XHumanoidTiangong3
```

The default output directory is `outputs/x_humanoid_hand_motion/`.

A directory with `__main__.py` can be selected by its directory path. All arguments
after the path go to the script, including `--help`; an optional `--` separator is
also accepted. `--list` discovers Python files from the directory without importing
them. Private files and `__init__.py` are omitted from the list.

Examples keep their existing command-line options and dependency requirements.
The launcher preserves the caller's working directory, so relative input and
output arguments resolve there. Package imports such as `examples.learning.act`,
relative imports, sibling imports, exit codes and Ctrl+C reach the selected script.

Add new examples and their resources anywhere in this tree. Ordinary examples need no registration. Only the gallery uses [featured.yaml](featured.yaml).
Executable scripts should use the usual `if __name__ == "__main__":` entry point.

Source and editable installs run the checkout's examples. Wheels and source
distributions preserve this same tree and its resources; wheels install it under
`share/embodichain/examples/`. The CLI locates the installed data through the
distribution metadata and works outside the repository. Example code is not
installed inside the `embodichain` Python package.

The [NeRD showcase](learning/nerd/README.md) prepares pinned external resources,
trains through the shared SL recipe, exports models and evaluates saved
transitions. Its private support code owns teacher collection, historical
training and reference experiments. Reusable models and codecs are installed
as `embodichain.extensions.models`; downloaded datasets, weights and raw reference assets
are stored outside the repository and wheel.

The [LeWM Cube example](learning/lewm/cube/README.md) prepares the official
Cube corpus, adapts the published visual encoder to native camera observations,
and evaluates the fixed queries in DexUni. It exports weights and optional MP4
previews to caller-owned directories.

The [RP1 PartyMimic example](learning/partymimic/README.md) runs an official
sparse5 ONNX export to carry a crate along level ground and onto a platform.
It records the DexUni rollouts, payload welds, and foot contacts.

The [SL data-source example](learning/sl_data_source/README.md) connects resident
causal windows to explicit action or state-transition encoders, and describes
caller-owned online sampling and the limits of exact recovery.

The [standard DAgger example](learning/dagger/README.md) trains a CPU policy with
an analytic feedback expert, complete historical aggregation and round recovery.
It documents optional ODS transport, ACT label adapters and streaming DAgger
execution.

The [differentiable FK example](learning/differentiable_fk/README.md) trains a local
Franka joint predictor through fixed FK using TCP pose supervision and the shared
SL trainer. Its browser preview compares initialized and trained predictions on
held-out targets, with frozen inference for interactive target edits.

The [RWM fitting example](learning/rwm/README.md) qualifies controlled supervised
state-transition fitting and state/action gradients. Its generated recipes use
the installable `embodichain.extensions.models.dynamics.rwm` model family and shared SL
trainer; its corpus generation and acceptance helpers remain private to the example.

The [Sharpa in-hand example](learning/sharpa_inhand/README.md) trains cylinder
rotation with native eight-scale, domain-randomized physics, EmbodiChain APG
actor updates and the pinned upstream teacher/world model, then evaluates saved
policies against frozen source receipts.

The [Wuji in-hand example](learning/wuji_inhand/README.md) adapts that learner
to the 20-joint Wuji hand with authored actuator limits and screened holding
states. It is evaluated separately from Sharpa and does not imply identical
randomization or an algorithm comparison.

The [visual ACT example](learning/act/README.md) collects Franka PushCube
demonstrations, trains an RGB and proprioception action-chunking policy, and
evaluates checkpoints on independently seeded simulator scenes.

The [RigidFormer showcase](learning/rigidformer/README.md) prepares official
weights and geometry, trains and evaluates the model, and runs an engine demo
with Newton spheres beside a free model rollout. The demo opens a native window
or records an engine-camera video with `--headless`.

The [Atomic Skill example catalog](sim/atomic_skill/README.md) contains standalone
skill, coordinated-manipulation and Atomic Skill recovery demonstrations.
The two source-checkout walkthroughs and compatibility entry under `scripts/tutorials/atomic_skill/`
teach single-arm and dual-arm API composition using the canonical example setup.

The [Task Program recovery example](sim/task_program/recovery/README.md) runs
physical fault injections and verifies replanning, retries, workflow recovery,
safe termination, and parallel row isolation.

The [CobotMagic grasp labeling example](toolkits/grasp_labeling/README.md)
samples stable cup placements and saves physically verified object-local TCP
poses with `embodichain affordance label-grasps`. Add `--save-evidence` to
include opening widths and trial measurements.

The RoboCasa365 example tracks recorded PandaOmron joint trajectories across
six fixed episodes and checks their outcomes in live simulation.
[RoboCasa365 physical replay](sim/robocasa365/README.md)

The [scene and robot feasibility preview](expansion/scene_robot_feasibility/README.md)
compares an authored installation with task-conditioned joint layout/deployment
search in an offline 3D viewer. It replays measured successful episodes, exposes
failed candidates and keeps independent region validation separate.

The [GenSim workflow configuration](gensim/README.md) runs image task planning,
scene generation, native binding and configured Task Program execution through
`embodichain gensim run`.
The [scripted GenSim reproduction](gensim/scripted_pick_place/README.md) rebuilds
fixed table/cube inputs and executes the same binding/deployment workflow,
preserving the measured pickup/placement verdict, graph frontend and wall time.
The [RoboHome cup-on-tray example](gensim/robohome_pick_place/README.md) runs
scene generation and native pick-and-place with the optional RoboHome provider.
The [RP1 room pick-and-place example](gensim/rp1_room_pick_place/README.md)
uses a prepared room to reproduce four contact-driven pick, carry, and place tasks.

The [differentiable retiming showcase](learning/differentiable_toppra/README.md)
compares a stopped duration objective with autograd optimization of free path
nodes. Its CPU browser preview displays gradients, finite-difference checks and
trajectories on a shared physical clock, with portable export and replay.

The [camera ground visibility example](sim/camera_ground_visibility.py) uses one
physical ground across four Arenas. Training and debug cameras independently
include it, then change selected environment policies and reset one camera row.
It saves RGB mosaics, depth arrays and capture-policy metadata. This requires the
DexSim camera render-category API; the default camera configuration continues to
work with older SDKs. Ground hidden in a camera still supports the falling box.

The [Library Pick/Place example](gym/library_pick_place/README.md) combines the
existing Library Gaussian scan with a verified Dual UR5 task. It records every
initial, control and terminal RGB-D boundary, saves the native trajectory, and
provides a CPU-only offline integrity and physical-result verifier.

The [Expansion Engine showcase](expansion/engine/showcase/README.md) demonstrates
native and real-demonstration-driven experts through the shared engine. Its offline
viewer pairs measured 3D playback with RGB-D, recipes, source clocks and explicit
capability/acceptance results. Full and quick modes preserve unrun and failed cases;
recovery and portability diagnostics keep their evidence separate from expert data.


## DexUni deformable attachments

The garment pocket mounts its cloth to a moving hanger and sews the sides and
bottom with 53 ordered pairs. A free payload drops into the open pocket. The
zipper uses four material guides on a free slider. Its measured position releases
32 pairs while the bottom stop stays closed. Both examples check physical motion
and report distances in metres. Run with a CUDA build providing DexSim's deformable
attachments. Omit `--headless` for the native window or use `--viser` for
browser visualization.

```bash
python -m embodichain data download --name DexUniAttachmentFixtures
python -m embodichain run-example sim/attachments/garment_pocket --headless
python -m embodichain run-example sim/attachments/zipper_panel --headless
```

## Newton cable runtime

The [create-cable tutorial](../scripts/tutorials/sim/create_cable.py) creates a
procedural cable with one fixed segment, steps it under gravity, reads world
segment state and restores the episode creation state. Use a CUDA-enabled
EmbodiChain installation to run it with the native viewer or with two headless
environments.

```bash
python scripts/tutorials/sim/create_cable.py
python scripts/tutorials/sim/create_cable.py --headless --renderer no-render --num-envs 2
```

EmbodiChain defaults to DexUni when no solver is selected;
legacy `auto`/`AutoSolverCfg` selections must migrate to `dexuni` or the concrete
solver needed by the scene. Explicit `semi_implicit` remains required for
Newton gradient mode.

The [cable Viser demo](sim/demo/cable_viser.py) displays replicated segment
capsules in the browser:

```bash
python -m embodichain run-example sim/demo/cable_viser --num-envs 2 --port 8080 --duration 12
```

The [NMG examples](sim/motion/planners/nmg/README.md) use ONNX/PT2 policies
from [GS-World/nmg](https://huggingface.co/GS-World/nmg) to follow eight joint and
Cartesian goals on Franka and PiPER. They record retimed free motion and
live recovery from a simulated joint disturbance. Two dual Franka examples show synchronized free-space motion and a proximity
interlock using paired NMG waypoints. The [dynamic tracking example](sim/motion/planners/nmg/dynamic_tracking.py)
updates both references at each tick and differentiates their relative motion
through the PT2 graph and forward kinematics.

### DexUni material points

The three demos load the shared `DexUniMpmDemoAssets` bundle through
`embodichain.data.get_data_path()`. The first run downloads the pinned archive
into the standard asset cache. It contains OpenUSD scene geometry, NPZ material
points and a manifest of solver settings for each demo.

The [bread-cutting demo](sim/mpm/cut_material_point_dough.py)
loads the fixture URDF, drive targets, textured loaf meshes and skin bindings
from the bundle. It uses the swept-edge damage law and implicit cohesion solver
from DexSim's `demo_dexuni_mjmpm_w1_bread_cut.py`. A three-axis tabletop fixture
follows the sawing and withdrawal trajectory.
Both runs use one MPM body and the same one-way fixture motion. The intact
control keeps all links and material strengths active. The visual crust and
crumb use DexSim's native soft-mesh renderer with eight particle weights per
vertex. The crumb texture depicts pores; constitutive damage is measured on
the underlying particles.

The demo uses the Python example sources from the matching DexSim build.
An editable SDK source checkout is discovered automatically. For wheel installs,
pass `--dexsim-examples /path/to/dexsim/examples/python/physics/multiphys`.
Add `--frames-dir frames/cut --trace cut.npz` to capture OfflineRT images,
a same-step close-up and measured trajectories. The final report includes
fragment sizes, loose samples, conserved mass, opening, recoil and retained notch.
Run the commands from the matching source checkout with its editable installation,
or set `PYTHONPATH="$PWD"` there when sharing an existing SDK environment.

```bash
python -m embodichain data download --name DexUniMpmDemoAssets
embodichain run-example sim/mpm/cut_material_point_dough --headless
embodichain run-example sim/mpm/cut_material_point_dough --headless --no-damage
python -m embodichain run-example sim/mpm/sand_collapse --headless --friction 0.1
python -m embodichain run-example sim/mpm/sand_collapse --headless --friction 0.6
python -m embodichain run-example sim/mpm/chute_fill --headless --viscosity 0.001
python -m embodichain run-example sim/mpm/chute_fill --headless --viscosity 0.02
```

The sand and chute examples require a DexSim build with DexUni MJMPM support.
Omit `--headless` to open the native viewer. Use `--viser` to view their material
points in a browser. The sand column reports height and footprint quantiles.
The chute reports arrival time, half-collection time and the mass in each region.

</details>
