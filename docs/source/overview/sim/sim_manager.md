# Simulation Manager

```{currentmodule} embodichain.lab.sim
```

A {class}`SimulationManager` owns one world. It builds the scene, advances
physics and publishes state to sensors and viewers. Start with **Newton**
as the physics backend and **DexUni** as its solver. In a Gym task, the
environment owns the manager.

(initialization)=
## Simulation Lifecycle

```text
Create → Build → Prepare
                    ↓
         Reset ⇄ Simulate → Close
```

| Stage | What to do |
| --- | --- |
| Create | Use `SimulationManager(cfg)` to create a world with the chosen physics backend and renderer. |
| Build | Add assets and sensors with methods such as `sim.add_robot(robot_cfg)` and `sim.add_sensor(cam_cfg)`. |
| Prepare | Call `sim.prepare()` before reading state or joint metadata. Preparation does not advance time. |
| Simulate | Call `sim.update(step=1)` for one physics step. The default `sim.update()` advances **10 steps**. |
| Reset | Use `sim.reset_objects_state()` to restore object state without rewinding the clock or step counter. |
| Close | Leave the `with` block or call `sim.close()` to release this world and return to Python. |

(declare-prepare-then-step)=
```{dropdown} When to call prepare()
Declare all deformables and register any Newton trajectory or contact-material
schedules before the first preparation. Newton builds the physical model at
this point. Default can create assets earlier, but its CUDA buffers also need
preparation.

Call `prepare()` before reading state, metadata or native handles. Repeating
it on an unchanged scene is safe and does not advance time. After a supported
topology change, prepare again and reacquire native views.
```

## Usage Patterns

Start with **Standalone Script** for a single simulation. Choose another tab
if your application manages the lifetime, needs independent worlds or uses Gym.
These examples run Newton on CPU. `NewtonPhysicsCfg` selects DexUni when
you omit `solver_cfg`.

::::{tab-set}
:::{tab-item} Standalone Script

Drop a cube from 0.5 m, then reset it. The first height is below 0.5 m.
The reset restores the starting height. Both readings show step 10.

```python
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import NewtonPhysicsCfg, RenderCfg, RigidObjectCfg
from embodichain.lab.sim.shapes import CubeCfg

cfg = SimulationManagerCfg(
    headless=True,
    physics_cfg=NewtonPhysicsCfg(device="cpu"),
    render_cfg=RenderCfg(renderer="no-render"),
)

with SimulationManager(cfg) as sim:
    cube = sim.add_rigid_object(
        RigidObjectCfg(
            uid="cube",
            shape=CubeCfg(size=[0.1, 0.1, 0.1]),
            body_type="dynamic",
            init_pos=(0.0, 0.0, 0.5),
        )
    )
    sim.prepare()
    sim.update(step=10)
    print(sim.physics_step_index, cube.get_local_pose()[0, 2].item())
    sim.reset_objects_state()
    print(sim.physics_step_index, cube.get_local_pose()[0, 2].item())
```

Leaving the block closes the manager on normal return, an exception or Ctrl+C.
See {doc}`/tutorial/basics/scene` for a drop that settles on a table.
:::

:::{tab-item} Explicit Lifecycle

If an application keeps a manager across calls, close it in the application's
shutdown path. Use `finally` to cover early returns and exceptions.

```python
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import NewtonPhysicsCfg, RenderCfg

cfg = SimulationManagerCfg(
    headless=True,
    physics_cfg=NewtonPhysicsCfg(device="cpu"),
    render_cfg=RenderCfg(renderer="no-render"),
)
sim = SimulationManager(cfg)
try:
    sim.prepare()
    sim.update(step=1)
    print(sim.physics_step_index)
finally:
    sim.close()
```

`close()` releases this instance synchronously. Repeating a successful close
is safe. Create a new manager to run another simulation after closing.
:::

:::{tab-item} Multiple Instances
:name: multiple-instances

Use `SimulationManagerCfg(num_envs=2)` for two arenas that step together. Create separate
managers when worlds need independent clocks. Here the first world keeps
running after the second closes.

```python
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import NewtonPhysicsCfg, RenderCfg


def make_world() -> SimulationManager:
    return SimulationManager(
        SimulationManagerCfg(
            headless=True,
            physics_cfg=NewtonPhysicsCfg(device="cpu"),
            render_cfg=RenderCfg(renderer="no-render"),
        )
    )


with make_world() as first:
    first.prepare()
    with make_world() as second:
        second.prepare()
        first.update(step=1)
        second.update(step=3)
        print(first.physics_step_index, second.physics_step_index)  # 1 3
    first.update(step=1)
    print(first.physics_step_index)  # 2
```

Renderer selection is shared across the process. Use `no-render` for this
example. The ray-tracing backend does not support multiple simultaneous worlds.
:::

:::{tab-item} Gym Environment

Keep the Gymnasium wrapper and let `env.step(action)` advance physics.
Run this example from a source checkout. Importing the
{doc}`RandomReach tutorial </tutorial/basic_env>` registers the task.

```python
import gymnasium as gym
import torch
from scripts.tutorials.gym import random_reach  # Registers RandomReach-v1

with gym.make(
    "RandomReach-v1", headless=True, device="cpu", renderer="no-render"
) as env:
    obs, info = env.reset(seed=7)
    home = torch.as_tensor(env.unwrapped.robot_init_qpos, dtype=torch.float32)
    obs, reward, terminated, truncated, info = env.step(home.unsqueeze(0))
```

The environment finishes committed recordings and closes its manager.
If you manage the environment explicitly, call `env.close()` once. Do not
wrap `env.unwrapped.sim` in another context or close it separately.
See {doc}`/overview/gym/runtime` for the full environment lifecycle.
:::
::::

(closing-a-simulation)=
```{dropdown} Cleanup and error handling
A failed constructor releases its own resources and propagates the original
error. Closing one manager leaves other worlds running. A closed manager cannot be prepared, stepped or re-entered.

On normal context exit, a cleanup error propagates. If the body already
raised an exception, that exception remains primary and carries a note about
any cleanup failure. Native cleanup can clear locals in unwound traceback frames.

A Python `with` block does not create a new variable scope. Keep borrowed
native handles, views and callbacks inside a helper that returns before the
manager closes. To keep a result, return a scalar with `.item()` or copy a
tensor with `.detach().cpu().clone()`.
```

(simulation-migration)=
```{dropdown} Upgrading from earlier simulation APIs
Existing scripts that used the previous lifecycle or thread-configuration APIs
need the following replacements:

| Previous interface | Current replacement |
| --- | --- |
| `sim.init_gpu_physics()` or `sim.finalize_newton_physics()` | Call `sim.prepare()` once after declaring the initial scene, on CPU or GPU. |
| `sim.destroy()` or `sim.destroy(exit_process=...)` | Use `with SimulationManager(cfg) as sim:` or call `sim.close()` in the owner's shutdown path. |
| `SimulationManager.flush_cleanup_queue()` | Remove the call; each owner releases native resources synchronously on close. |
| `env.close(exit_process=...)` | Call `env.close()` on the outer wrapper or use `with gym.make(...) as env:`. |
| `EMBODICHAIN_SIM_EXIT_PROCESS` | Remove from launchers, CI, and worker environments; application code controls process exit. |
| `SimulationManagerCfg(..., thread_mode=..., cpu_num=...)` | Remove `thread_mode` and `cpu_num` from constructor calls and saved dicts; EmbodiChain uses DexSim's `RENDER_SHARE_ENGINE` default and a single CPU thread budget (`dexsim.WorldConfig` callers retain native control). Pass `num_envs` and later arguments by keyword. |

These removals apply to `SimulationManager` and `BaseEnv`. Object-specific
cleanup methods such as `sensor.destroy()` and native `dexsim.World` methods
keep their own contracts.
```

## Configuration

Use {class}`SimulationManagerCfg` to select the backend before constructing
the manager. Specify `num_envs` and all subsequent arguments by name.
This example runs ten arenas together with DexUni, using ten solver substeps
per 10 ms physics step.

```python
from embodichain.lab.sim import SimulationManagerCfg
from embodichain.lab.sim.cfg import NewtonPhysicsCfg

cfg = SimulationManagerCfg(
    width=1920,
    height=1080,
    num_envs=10,
    arena_space=5.0,
    physics_cfg=NewtonPhysicsCfg(
        device="cuda:0",
        physics_dt=0.01,
        num_substeps=10,
        solver_cfg={"solver_type": "dexuni"},
    ),
)
```

For rigid scenes on CPU, change `device` to `"cpu"`. After `sim.prepare()`,
inspect `sim.physics.solver_type` to confirm the active solver. The table
below lists SDK defaults. Omitting `physics_cfg` entirely still selects
`DefaultPhysicsCfg()`.

### Configuration Parameters

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `width` | `int` | `1920` | The width of the simulation window. |
| `height` | `int` | `1080` | The height of the simulation window. |
| `headless` | `bool` | `False` | Whether to run the simulation in headless mode (no Window). |
| `render_cfg` | `RenderCfg` | `RenderCfg()` | The rendering configuration parameters. |
| `gpu_id` | `int` | `0` | Rendering GPU index; also resolves an unindexed CUDA compute device. |
| `num_envs` | `int` | `1` | The number of parallel environments (arenas) to simulate. *(Keyword-only from here onward.)* |
| `arena_space` | `float` | `5.0` | The distance between each arena when building multiple arenas. |
| `device` | `str` \| `torch.device` \| `None` | `None` | Optional explicit compute-device override. When omitted, the selected physics config keeps its backend default. |
| `physics_cfg` | `NewtonPhysicsCfg` \| `DefaultPhysicsCfg` | `DefaultPhysicsCfg()` | Use `NewtonPhysicsCfg()` for DexUni. The configuration class selects the backend. |
| `profiler` | `ProfilerCfg` \| `None` | `None` | Optional hierarchical wall-time profiler for simulation updates. |
| `visualization` | `VisualizationCfg` | `VisualizationCfg()` | Browser visualization, opt-in Gizmo commands, and Viser server settings. |
| `scene_node_capacity` | `int` \| `None` | `None` | Optional DexSim scene-node allocation capacity. `None` keeps the native default. |

Large articulated batches can set `scene_node_capacity: 262144` in the training
configuration, or pass `scene_node_capacity=262144` to `SimulationManagerCfg`.
The value reaches `WorldConfig.scene_node_capacity` and leaves physics parameters
unchanged.

### Physics

Start with {doc}`Newton and DexUni <sim_manager/physics/newton>` for rigid
robots, contact and deformable coupling. See the
{doc}`capability matrix <sim_manager/physics/index>` for solver and device
requirements. Manager-owned {doc}`rigid constraints </tutorial/rigid_constraint>`
work on both {doc}`Default <sim_manager/physics/default>` (native fixed joints)
and composed DexUni's dynamic MuJoCo partition.

### Material reuse

The Default backend supports `DefaultPhysicsCfg(cache_material=True)` to
reuse identical physics materials across objects and arena clones. The
corresponding Gym field is `physics_config.cache_material`. It defaults to
`False` and applies only to `physics: default`.

### Rendering

Rendering configuration and advanced renderer features live in the dedicated
{doc}`sim_manager/rendering/index` section. Start with
{doc}`sim_manager/rendering/configuration` for renderer selection and common
image-quality settings, then see {doc}`sim_manager/rendering/dlss` for DLSS
behavior, quality modes, frame timing, and
availability/fallback notes.

```{toctree}
:maxdepth: 2

sim_manager/physics/index
sim_manager/rendering/index
```

(assets-management)=
## Asset Management

Declare objects on the open manager before calling `prepare()`. For example,
use `add_rigid_object()` for a cube, `add_articulation()` for a drawer and
`add_robot()` for a manipulator. The {doc}`asset guide <sim_assets>` lists
the configuration and creation method for each asset type.

### USD Import and Export

#### Importing USD Files

Use `sim.add_usd(UsdImportCfg(...))` before `sim.prepare()` to load a scene
or subtree with connected assets. Include both ends of each mount, seam,
collision filter or cable weld in the selection. See
{ref}`composite-usd-import` for naming and solver requirements.

For a standalone rigid object or articulation, the following configurations
preserve the USD file's physical properties.

```python
# Import rigid object with USD properties
rigid_cfg = RigidObjectCfg(
    shape=MeshCfg(fpath=get_data_path("path/to/object.usd")),
    asset_physics_mode="preserve",
)
obj = sim.add_rigid_object(cfg=rigid_cfg)

# Import articulation with USD properties
robot_cfg = ArticulationCfg(
    fpath=get_data_path("path/to/robot.usd"),
    asset_physics_mode="preserve",
)
robot = sim.add_articulation(cfg=robot_cfg)
```

#### Exporting to USD

Call `export_usd()` on the open manager to save the scene.

```python
# Export the entire scene to USD
sim.export_usd("my_scene.usda")
```

The USD file contains objects, articulations, robots and their current states.
You can reimport it into EmbodiChain or inspect it in a USD viewer.

See `scripts/tutorials/sim/export_usd.py` for a complete example.

## Simulation Loop

Physics advances only through explicit {meth}`~SimulationManager.update` calls.
Each call applies pending Gizmo controls before every physics step, then updates
simulation time, recording, and browser visualization. Gym environments own this
sequence through `env.step(action)`.

To pace an interactive simulation against wall time, call this function
inside the manager context after preparing the scene.

```python
import time


def run_realtime(sim, steps=100):
    for _ in range(steps):
        start = time.perf_counter()
        sim.update(step=1)
        elapsed = time.perf_counter() - start
        time.sleep(max(0.0, sim.sim_config.physics_dt - elapsed))
```

Wall-clock pacing limits playback speed without changing the configured physics
timestep. Waiting at a REPL or breakpoint pauses physics. Drawing markers and
calling `capture_visualization(force=True)` publish visual changes without
advancing physics.

Pure IK/FK queries do not require a physics loop.

## Visualization

### Browser visualization

{class}`SimulationManager` owns the optional Viser runtime. Configure it through
{attr}`SimulationManagerCfg.visualization`:

```python
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import NewtonPhysicsCfg
from embodichain.lab.visualization import VisualizationCfg

with SimulationManager(
    SimulationManagerCfg(
        headless=True,
        physics_cfg=NewtonPhysicsCfg(device="cpu"),
        visualization=VisualizationCfg(
            backend="viser",
            env_ids=[0],
        ),
    )
) as sim:
    print(sim.visualization_health.endpoint)
    sim.update(step=1)
```

When `backend="viser"`, the manager starts the server during construction.
Assets added or removed later are published automatically on the next
{meth}`SimulationManager.update`. The runtime is stopped by
{meth}`SimulationManager.close`, or explicitly with
{meth}`~SimulationManager.stop_visualization`.

The browser supports rigid objects and groups, robot and articulation links,
cloth, soft bodies, camera frustums, low-frequency RGB preview, overlays, and a
1 m ground grid. For configuration, performance behavior, deformable-object
limitations, remote access, and troubleshooting, see
{doc}`visualization/viser`.

### Native point-cloud visualization

Use {meth}`~SimulationManager.visualize_point_cloud` to add static point-based
debug or analysis data to the native DexSim viewer. It accepts NumPy arrays or
Torch tensors with point positions shaped `(N, 3)`, plus optional per-point RGB
or RGBA colors. Colors can be normalized floats or `uint8` values in `[0, 255]`.
The manager converts them to renderer-ready RGB values. Omitting `colors`
renders the point cloud in green.

```python
import numpy as np

points = np.array([[0.0, 0.0, 0.2], [0.1, 0.0, 0.2]], dtype=np.float32)
colors = np.array([[255, 0, 0], [0, 255, 0]], dtype=np.uint8)

point_cloud = sim.visualize_point_cloud(
    points,
    colors=colors,
    point_size=6.0,
    name="debug_points",
)
```

Use the returned native handle inside the manager context to query or modify
the point cloud. For browser overlays, see {doc}`visualization/viser`.
See {doc}`/tutorial/point_cloud_visualization` for a runnable color-and-position
verification example.

(profiling-simulation-updates)=
## Profiling

Configure {class}`ProfilerCfg` on the manager to measure a standalone simulation.

```python
from embodichain.lab.sim import ProfilerCfg, SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import NewtonPhysicsCfg, RenderCfg

with SimulationManager(
    SimulationManagerCfg(
        headless=True,
        physics_cfg=NewtonPhysicsCfg(device="cpu"),
        render_cfg=RenderCfg(renderer="no-render"),
        profiler=ProfilerCfg(enable_time=True, warmup_steps=0),
    )
) as sim:
    sim.prepare()
    sim.update(step=4)
    sim.profiler.report()
```

Each standalone {meth}`SimulationManager.update` call creates a `sim_update`
root. The `physics_steps` section contains one `gizmo_update` and one
`world_update` sample per physics substep, plus optional
`window_record_capture` and `visualization_capture` samples when those features
are enabled. Consequently, `world_update.calls` is the total number of physics
substeps, its mean is the mean cost of one substep, and its total is the
aggregate physics-update time.

When a Gym environment owns the manager, it reuses the same profiler instance.
Simulation sections compose below `step.sim_update` without adding another
`sim_update` path component, so existing environment reports remain compatible.

(mainly-used-methods)=
## API Reference

| Task | Methods and properties |
| --- | --- |
| Prepare and step | {meth}`~SimulationManager.prepare`, {meth}`~SimulationManager.update`, {meth}`~SimulationManager.enable_physics` |
| Reset or close | {meth}`~SimulationManager.reset_objects_state`, {meth}`~SimulationManager.close` |
| Look up a live manager | {meth}`~SimulationManager.get_instance_num`, {meth}`~SimulationManager.get_instance` |
| Start, refresh or stop Viser | {meth}`~SimulationManager.start_visualization`, {meth}`~SimulationManager.refresh_visualization`, {meth}`~SimulationManager.stop_visualization` |
| Publish a frame | {meth}`~SimulationManager.capture_visualization`, {meth}`~SimulationManager.capture_visualization_safely` |
| Inspect the viewer | `sim.visualization_health`, `sim.visualization_stats` |
| Display a native point cloud | {meth}`~SimulationManager.visualize_point_cloud` |

See the {doc}`complete SimulationManager API </api_reference/embodichain/embodichain.lab.sim.sim_manager>`
for signatures and return values.

### Related Documentation

- {doc}`Basic scene creation </tutorial/basics/scene>`
- {doc}`Interactive Gizmos </overview/sim/visualization/gizmo>`
- {doc}`Viser browser visualization <visualization/viser>`
