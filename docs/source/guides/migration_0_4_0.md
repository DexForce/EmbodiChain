# Migrating simulations to 0.4.0

In 0.4.0, the owner of a simulation closes it synchronously. Python keeps
running after the world is released. If a script previously relied on
`destroy()` to stop the process, move the end of the simulation to the
end of the function or return explicitly. Let the CLI choose its exit status.

## Replace the removed interfaces

| In 0.3.x | In 0.4.0 |
| --- | --- |
| `sim.init_gpu_physics()` or `sim.finalize_newton_physics()` | Call `sim.prepare()` after declaring the initial scene, on CPU or GPU. |
| `sim.destroy()` or `sim.destroy(exit_process=False)` | Use `with SimulationManager(cfg) as sim:` or call `sim.close()` in the owner's shutdown path. |
| `SimulationManager.flush_cleanup_queue()` | Remove the call. Each owner finishes its own cleanup before returning. |
| `env.close(exit_process=...)` | Call `env.close()` on the outer wrapper or use `with gym.make(...) as env:`. |
| `EMBODICHAIN_SIM_EXIT_PROCESS` | Remove this setting from launchers, CI and worker environments. |

These changes apply to EmbodiChain's simulation manager. DexSim's native
World methods and object-specific operations such as `sensor.destroy()`
retain their own contracts.

## Remove thread settings from `SimulationManagerCfg`

Remove `thread_mode` and `cpu_num` from constructor calls and saved
`SimulationManagerCfg` dictionaries. EmbodiChain uses DexSim's default
`RENDER_SHARE_ENGINE` mode and keeps the native CPU thread budget at `1`.
If you used the previous defaults, no replacement settings are needed.
Custom values no longer have an equivalent in `SimulationManagerCfg`.

The first five parameters (`width`, `height`, `headless`, `render_cfg` and
`gpu_id`) still accept positional arguments. Pass `num_envs` and all later
parameters by keyword so old thread settings cannot become arena settings.

```python
from embodichain.lab.sim import SimulationManagerCfg

# 0.3.x positional call
# SimulationManagerCfg(1280, 720, True, None, 0, ThreadMode.RENDER_SHARE_ENGINE, 1, 4)

cfg = SimulationManagerCfg(width=1280, height=720, headless=True, num_envs=4)
```

Code that creates `dexsim.WorldConfig` directly can still use its native
thread settings.

## Keep native views inside the simulation lifetime

Move the **work** into a function if it holds native materials, cameras,
solver views or callbacks. A `with` block alone does not limit the lifetime
of Python variables. Stop background consumers and let the function return
before closing the manager. Return independent results such as a scalar
or a tensor copied with `.detach().cpu().clone()`.

```python
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import NewtonPhysicsCfg, RenderCfg


def measure(sim: SimulationManager) -> float:
    sim.prepare()
    sim.update(step=10)
    return sim.simulation_time


cfg = SimulationManagerCfg(
    headless=True,
    physics_cfg=NewtonPhysicsCfg(device="cpu"),
    render_cfg=RenderCfg(renderer="no-render"),
)
with SimulationManager(cfg) as sim:
    elapsed = measure(sim)

print(f"Simulated {elapsed:.2f} seconds")
```

A successful close is safe to repeat. If a context body fails, its original
exception remains primary and any cleanup failure is attached as a note.
A constructor that fails releases its own resources. Other managers remain
usable.

## Gym, training and collection

Close the Gym environment once. It owns the simulator and finishes committed
recordings. Keep evaluation environments separate from environments created
inside ODS workers. The owner of the online engine must stop it and join its
worker before releasing the associated storage.

See {doc}`/overview/sim/sim_manager` for the four ownership patterns and
{doc}`/overview/gym/env` for recording and shutdown behavior.

## Choosing physics

For a new simulation, start with Newton and DexUni. An existing deployment
can keep its original backend during migration. `SimulationManagerCfg()`
still selects the Default backend when `physics_cfg` is omitted. Review
the {doc}`physics matrix </overview/sim/sim_manager/physics/index>` before
changing a task's solver and validate the resulting contacts and trajectories.
