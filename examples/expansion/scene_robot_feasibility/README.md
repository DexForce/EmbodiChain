# Joint scene and robot installation search

## Prepare the grasp labels

From a checkout, install the SDK and official extensions together. Before the
first preview or search, prepare the physical grasp labels for the deployment
you will use. The search reads these labels during planning. It never launches
a labeling worker for a missing cache entry.

```bash
python scripts/install_dev.py

# UR5 cube preview and search
embodichain affordance precompute-grasp-cache \
  --gym-config embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.ur5.yaml

# Dual UR5 bar handover
embodichain affordance precompute-grasp-cache \
  --gym-config examples/expansion/scene_robot_feasibility/hand_over/task.dual_ur5.yaml
```

Run preparation and search in the same environment and user account. Repeat
preparation if the hand, object, physical settings or engine version changes.
If a search ends with no successful episodes, check `diagnostics/attempts.jsonl`
for the underlying failure before increasing the candidate budget.

## Preview the effect in 3D

![Original installation and measured successful search result](assets/showcase.png)

```bash
embodichain run-example expansion/scene_robot_feasibility/preview --output outputs/scene_feasibility_preview --open
```

The preview first checks an intentionally distant UR5 installation, then searches
the permitted cube XY and installation XY/yaw domain using the same task,
physical parameters, fixed placement goal and measured acceptance conditions.
The default demo allows 300 seconds for eight search candidates and one independent
validation trial; the initial comparison has its own bounded check. A successful
search is not guaranteed within this budget.

Open `outputs/scene_feasibility_preview/index.html` to compare the original
installation with the selected search result. Drag to orbit both views, scroll
to zoom, select candidates from the plot/dropdown, and play or scrub successful
recordings. The page shows actual stage outcomes, changed base/object poses,
confirmed writes and independent validation separately. Failed candidates retain
their initial proposal and diagnostic checks, without a fabricated trajectory.

Playback uses measured joint and entity states from accepted NPZ episodes. Robot
link meshes are exported through the native scene exporter and animated with FK;
the export checks native/FK frame agreement. No physics is rerun in the browser,
and no external JavaScript or network service is required. The original view
shows an initial configuration, not an executed failure trajectory. Small-sample
region intervals do not certify neighboring configurations.

After generating once, rebuild/open the HTML without importing simulation:

```bash
embodichain run-example expansion/scene_robot_feasibility/preview --output outputs/scene_feasibility_preview --reuse --open
```

To visualize an existing run, supply the original workflow:

```bash
embodichain run-example expansion/scene_robot_feasibility/preview --config examples/expansion/scene_robot_feasibility/search.ur5.yaml --from-run outputs/scene_feasibility --output outputs/scene_feasibility_replay
```

The last command evaluates that workflow's authored installation and reads its
existing `atlas.json`/`episodes/`; it does not perform another search. The resolved
request must match. `preview.json` preserves the detached mesh/frame data and
`workflow.json` preserves the exact search configuration. Custom workflows retain
their authored resource paths, resolved from the original `--config` file.
Output directories
must be new, or explicitly reopened with `--reuse`.

## Search configuration

Run from the repository root with the installed simulation runtime:

```bash
embodichain search-scene-feasibility --config examples/expansion/scene_robot_feasibility/search.ur5.yaml --output outputs/scene_feasibility
```

The authored task picks, lifts, places and releases one cube. The job changes the
cube layout and UR5 installation while preserving the robot/tool, goal and
measured acceptance criteria. It checks an explicit phase graph before invoking
the existing Task Program runtime; actual runtime replanning and physical outcome
still decide acceptance. Structural contact permissions name physical URDF
frames and must be re-authored when the embodiment changes.

`atlas.json` contains exact proposals, independent held-out trials and conditional
joint regions. `session.json` retains shared attempt/receipt accounting. Accepted
`episodes/*.npz` contain T controller targets with T+1 measured state/timestamp
samples. Failures stay diagnostic evidence. `report.html` is an offline slice
inspector; the remaining dimensions are explicit conditions, and outlined boxes
are proposal regions rather than continuously certified sets.

The example allows 600 seconds, eight search candidates and two held-out trials
per selected region. These small counts are a smoke configuration, not evidence
of a high population success rate. Search and validation are bounded; finding no
successful region is a valid result. The general API defaults to eight independent
validation trials per region and reports an exact 95% interval only for a complete
fixed-count allocation.

For composed dual arms, define both simultaneous TCPs in a phase and move the
whole robot installation as one group. A Python `TaskProgramFeasibilityHost` can
bind multiple operation modes through `configure_mode` and supply richer semantic
or event validators. The configured adapter accepts one runtime mode, preserves
control-part names, and requires explicit runtime provenance-to-phase mappings.

The UR5 job enables a workspace prior for the declared grasp target. A bounded
joint-uniform FK population is prepared when no workspace cache is configured;
valid cached qpos/FK data can be reused instead. Half of prior requests retain
uniform exploration, and every proposed layout still runs fresh IK/path/physical
checks. The report records prior identity and guided/fallback counts.

`search.dual_ur5.yaml` reuses the existing
[`hand_over` task](../../../extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/hand_over/README.md)
for rigid-bar grasp, handover and placement. The example-local `hand_over/`
directory contains an inline physical deployment, scene binding and a
specialization of `hand_over/task_program/program.bar.yaml` for this table's target poses and
acceptance tolerance. It retains the `tabletop_hand_over` program identity and
shared HandOver flow, DualUR5 embodiment and verified execution policy.
The example deployment uses a distinct process-local Gym ID,
`HandOver-DualUR5-FeasibilityExample-v1`, so it can coexist with the official
deployment. It has no task catalog entry. The search preserves the composed
robot's relative mounting while varying the installation and bar/support-group
layout.

Run the example with:

```bash
embodichain search-scene-feasibility \
  --config examples/expansion/scene_robot_feasibility/search.dual_ur5.yaml \
  --output outputs/hand_over_feasibility
```

Measured successful episodes qualify their exact layouts and attempts. Region
sampling remains exploratory until frozen-distribution validation supplies
statistical evidence; rejected or unverified episodes remain diagnostics.

## Evaluate Newton collision queries

From a source checkout with the installed simulation runtime:

```bash
OMP_NUM_THREADS=4 python -m scripts.benchmark.scene.feasibility_collision \
  --collect-config examples/expansion/scene_robot_feasibility/search.ur5.yaml \
  --collect-config examples/expansion/scene_robot_feasibility/search.dual_ur5.yaml \
  --output outputs/benchmarks/newton_collision
```

Each configured workload uses one search candidate and at most one independent
trial to profile the existing execution path. It saves physical collision shapes,
the SDK's original convex declarations, phase permissions and a bounded reservoir
of 256 queried states. The standalone comparison uses independent Newton states
with no physics stepping. It compares CPU, CUDA and CUDA Graph queries against
the production Newton CPU checker and captured/analytic outcomes at B=1/8/32/256.
The physical task host remains B=1.

`results.json` retains measurements and qualification errors; `report.md` contains
timing/memory, classification agreement and complete-fixture qualification tables.
Reuse captured inputs with repeated `--fixture path/to/fixture-*.json` arguments
to rerun measurements without collecting another task. Timings separate geometry
setup, device-resident queries and the full host-input-to-host-result call. B=1
timings repeat one representative query, not the average cost of a task.

The production checker is `NewtonCollisionChecker`, using DexSim-provided
dependencies. It supports explicitly declared convex/primitive colliders and
the global ground. Unsupported triangle meshes and SDFs are rejected; they are
not substituted by convex hulls. Clearance estimates are capped by the contact
detection band and are not global minimum distances. Runtime query identity
and precision/device settings are recorded alongside the measured task outcome.

Queries default to CPU. Set `search.collision_device: cuda:0` to select CUDA;
`search.collision_use_cuda_graph` controls replay of the fixed query topology.
These settings do not change the deployment's physical backend. No additional
collision package or optional installation extra is required.
