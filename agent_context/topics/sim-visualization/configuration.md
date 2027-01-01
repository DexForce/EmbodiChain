# Visualization configuration and activation

Read this when the request needs these details. [Topic overview](sim-visualization.md).

## Configuration

Top-level `SimulationManagerCfg.web=True` (Gym `web: true`) selects native
WebRTC presentation, alongside headless/window selection. The compatibility
`visualization.backend="dexsim-web"` spelling remains valid;
`visualization.web` owns `DexSimWebCfg`. Shared launchers accept
`--web`, mutually exclusive with `--viser`, and optional `--web-port` /
`--web-fps` overrides, including when the file already selects Web.
Browser modes force headless before World construction.
WebRTC calls to `capture_visualization()` pump application events and render
the observer on the creator thread, including while physics is paused.
The Web page is read-only and uses the same structured initialization data
as the terminal. `allow_commands` applies to Viser and is disabled in Web mode.
On supporting DexSim builds, `DexSimWebCfg.fps` forwards to
`WorldConfig.webrtc_fps`, `bitrate_bps` forwards to `WorldConfig.webrtc_bitrate_bps`,
`video_policy` applies `World.set_webrtc_video_policy`, and `observer_only=True`
restricts publication to the observer camera via `World.set_webrtc_cameras`
(restored to all cameras when the viewer closes).
Native RTC input uses a reserved nonmatching camera selector, independently of
frontend flags and the custom command route. Raw SDK camera factories must
preserve that reservation; the viewer guide owns the name and policy.
Its sensor restrictions, network and lifecycle boundaries are documented in
[the viewer guide](../../../embodichain/lab/visualization/README.md).
Following a Web observer while recording uses creator-thread simulation-time
capture. Explicit wall-clock capture requires a fixed or thread-safe custom pose
source; it cannot read the observer from the render thread.

Whole-scene USD preview is owned by `lab/scripts/preview_scene.py`, including
GenSim deliveries. Web remains a persistent viewport when the World is headless;
the preview opens and frames it through `open_viewer()` and `viewer`. Native
keyboard controls belong only to the window, and joint editing belongs to Viser.

The following snapshot and server settings describe the Viser backend.

`SimulationManagerCfg.visualization` owns a `VisualizationCfg`. Server settings
are nested under `visualization.viser_server`; there is no top-level
`SimulationManagerCfg.viser_server`.

### `VisualizationCfg`

| Field | Default | Operational meaning |
|---|---:|---|
| `backend` | `"none"` | `"viser"` enables the runtime |
| `scene_fps` | `15.0` | Maximum rigid pose, camera-frustum pose, and overlay capture rate |
| `env_ids` | `[0]` | Environment instances exported to the browser; `None` selects all |
| `max_visible_envs` | `None` | Optional validation limit for `env_ids` |
| `point_cloud_max_points` | `100000` | Deterministic per-cloud downsampling limit |
| `sensor_image_fps` | `2.0` | Maximum RGB image capture rate; `None` captures once per eligible simulation step |
| `soft_body_fps` | `5.0` | Maximum soft-body and cloth vertex capture rate |
| `allow_commands` | `False` | Allow trusted Viser clients to drag configured Gizmos; common `--viser` launchers enable commands when the deployment does not specify a policy |
| `viser_server` | `ViserServerCfg()` | Server bind configuration |

### `ViserServerCfg`

| Field | Default | Operational meaning |
|---|---:|---|
| `host` | `"127.0.0.1"` | Bind interface |
| `port` | `8080` | TCP port, validated in `[1, 65535]` |
| `label` | `"EmbodiChain"` | Browser application label |
| `verbose` | `False` | Viser diagnostics |

Viser configuration validation rejects an unsupported backend, empty or duplicate explicit
`env_ids`, negative IDs, a violated optional environment limit, non-positive
sampling rates, invalid server fields, and commands enabled without the Viser backend.
`SceneExporter` performs the later check that every selected environment
exists in the simulation.

## Activation

### Programmatic

```python
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.visualization import VisualizationCfg, ViserServerCfg

sim = SimulationManager(
    SimulationManagerCfg(
        headless=True,
        visualization=VisualizationCfg(
            backend="viser",
            env_ids=[0],
            viser_server=ViserServerCfg(host="127.0.0.1", port=8080),
        ),
    )
)
```

`SimulationManager.__init__()` calls `start_visualization()` after creating the
default scene and all configured arenas. `BaseEnv` requests a safe forced
capture after task assets and sensors are initialized, which refreshes the
manifest when manager APIs marked the topology dirty.

### Common launcher

`add_env_launcher_args_to_parser()` always installs:

- `--viser`
- `--viser-host`
- `--viser-port`
- `--viser-fps`
- `--viser-image-fps`
- `--viser-soft-body-fps`
- `--viser-env-ids ID ...` or `--viser-env-ids all`

`merge_args_with_gym_config()` makes `--viser` set `headless=True`, changes the
backend to `"viser"`, and applies the CLI sampling/server overrides. A
file-based config may also contain a `visualization` section. An explicit
`visualization.allow_commands=False` remains read-only when `--viser` enables
the viewer, so automated deployments can reserve robot drive targets for their
expert. The old nested
key `visualization.server` is accepted and normalized to
`visualization.viser_server`.

`run-task` changes the omitted `--viser-image-fps` default to `None`, so camera
images are captured once per environment step after its final physics substep.
An explicit CLI value or file-based `sensor_image_fps` retains wall-clock rate
limiting.

`visualization_cfg_from_args()` only builds visualization config.
`SimulationManagerCfg` makes the simulation headless whenever the resulting
backend is `"viser"`. The common `--viser` option defaults to enabling Gizmo
commands when no file policy is present; there is no separate `--viser-gizmo`
option. Programmatic configurations retain their configured command policy.

### Asset preview

`embodichain preview-asset --asset_path <path> --viser` loads rigid objects or
articulations and keeps the headless simulation stepping until `Ctrl+C`.
Because `SimulationManager` starts Viser before the requested assets are
loaded, the command forces a safe capture immediately after loading; this
refreshes the dirty topology and publishes the initial poses before entering
the update loop or optional `--preview` REPL.

### Robot preview

`embodichain preview-robot` owns a standalone simulation and defaults to the
native window. It creates the World headless, declares the robot, and calls
`prepare()` before opening that window. `--viser` uses the existing browser
runtime and publishes a forced initial capture after registering Gizmos and
joint controls. Shared setup/stepping lives in `lab/scripts/_preview.py`;
robot selection is owned by [robot-system](../robot-system/robot-system.md).

Managed control-part Gizmos use the existing [native/Viser IK contract](native-gizmos.md).
`--no-gizmo` disables automatic robot IK; unsupported parts keep their joint
controls. With Gizmos enabled, `ArticulationPreviewController` follows the
latest drive targets before applying new slider commands. Manager Gizmo
processing then runs before physics, so a new IK target survives subsequent
preview pose holding. Asset preview retains its original controller default.

Pure headless preview without a step limit exits after loading; `--max-steps`
provides bounded stepping for any frontend. The launcher owns the manager context and releases
borrowed native views before closing its world. Laboratory package exports are lazy so preview
help does not import simulation or concrete robot modules.
