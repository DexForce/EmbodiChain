# URDF Convex Decomposition

The URDF convex decomposition toolkit prepares mesh-based robot models for
physics simulation. It supports three collision-generation modes — multi-hull
CoACD (`coacd`), compact watertight single convex hulls (`single_hull`), and
pure-NumPy analytical oriented bounding boxes (`obb`) — along with isolated
output staging, per-link regex filtering/stripping, micro-mass conditioning,
and structured geometry auditing.

If a selected link has no collision geometry, the toolkit falls back to its
visual mesh and creates a collision element. Primitive geometries and links
without usable meshes are left unchanged.

## Capabilities

- **Three collision modes**:
  - `coacd` *(default)* — decomposes concave meshes into a configurable number
    of convex hulls via CoACD (requires `open3d` and `dexsim`).
  - `single_hull` — builds one compact watertight convex hull per link
    (`<= max_hull_vertices` vertices via farthest-violation refinement,
    requires `scipy`), avoiding high-poly or non-watertight CAD meshes in
    contact-rich dexterous hands.
  - `obb` — fits a PCA-oriented `<box>` primitive per link in pure NumPy
    (zero `open3d`/`scipy` dependencies).
- **Isolated output staging (`output_dir`)** — optionally writes all generated
  files into a separate output directory, leaving the source URDF directory
  untouched and staging unchanged visual/collision meshes via short relative
  symlinks under `vis/` (avoiding native URDF loader path-length limits).
- **Per-link filtering & collider stripping** — selectively target sub-chains
  (e.g., an end-effector hand on a manipulator) with `include_links` /
  `exclude_links`, and remove degenerate micro-tip or overlapping casing
  colliders with `strip_collision_links` while preserving `<visual>` meshes
  and kinematic frames.
- **Numerical conditioning** — clamp near-zero link masses with
  `min_link_mass_kg` (applying a solid-sphere diagonal inertia floor), strip
  unused `<gazebo>` / `<transmission>` tags, scale geometry (`scale`), or
  recompute inertia (`recompute_inertia`).
- **Structured audit report** — every run returns a
  `URDFCollisionAuditReport` (and can persist it via `audit_json_name`) with
  SHA-256 checksums, per-link before/after face counts, hull vertex counts,
  watertightness, outside-error bounds, and preserved joint/mimic counts.

```{note}
When `output_dir` is omitted, generated files are written beside the source
URDF under `Collision/` and `Scale/`. Keep those directories together with the
output URDF when moving the processed asset.
```

## Python API

Use `generate_urdf_collision_convexes` (directly or with
`URDFCollisionOptimizeCfg`) when integrating asset preprocessing into a Python
pipeline.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `urdf_path` | `str` | required | Path to the source URDF. |
| `output_urdf_name` | `str` | required | Name of the output URDF. |
| `max_convex_hull_num` | `int` | `16` | Maximum hull count passed to CoACD when `mode="coacd"`. |
| `recompute_inertia` | `bool` | `False` | Recompute inertial properties from collision geometry. |
| `scale` | sequence of 3 floats or `None` | `None` | Per-axis scale factors `[x, y, z]`. |
| `mode` | `"coacd" \| "single_hull" \| "obb"` | `"coacd"` | Collision generation strategy. |
| `output_dir` | `str \| None` | `None` | Isolated output directory; leaves source directory unmodified. |
| `max_hull_vertices` | `int` | `64` | Maximum vertices per hull when `mode="single_hull"`. |
| `hull_tolerance_m` | `float` | `1.5e-4` | Hull outside-violation stopping tolerance in metres (`mode="single_hull"`). |
| `include_links` | sequence of regex or `None` | `None` | Whitelist of link names to process (defaults to all links). |
| `exclude_links` | sequence of regex | `()` | Blacklist of links whose original collisions stay untouched. |
| `strip_collision_links` | sequence of regex | `()` | Selected links whose `<collision>` tags are removed. |
| `min_link_mass_kg` | `float \| None` | `None` | Optional minimum mass clamp (kg) for selected links. |
| `strip_gazebo_and_transmission` | `bool` | `False` | Strip top-level `<gazebo>` and `<transmission>` XML tags. |
| `audit_json_name` | `str \| None` | `None` | Optional JSON filename (inside output directory) for the audit report. |
| `cfg` | `URDFCollisionOptimizeCfg \| None` | `None` | Optional config object overriding individual keyword arguments. |

```python
import numpy as np

from embodichain.toolkits.acd import (
    URDFCollisionOptimizeCfg,
    generate_urdf_collision_convexes,
)

# 1. Default multi-hull CoACD decomposition (legacy-compatible).
report = generate_urdf_collision_convexes(
    urdf_path="./assets/robot.urdf",
    output_urdf_name="robot_processed.urdf",
    max_convex_hull_num=16,
    recompute_inertia=True,
    scale=np.array([1.0, 1.0, 1.0]),
)

# 2. Compact watertight single-hull preprocessing for a dexterous hand
#    mounted on a manipulator, staged into an isolated output directory.
hand_cfg = URDFCollisionOptimizeCfg(
    mode="single_hull",
    output_dir="./outputs/robot_hand_opt",
    max_hull_vertices=64,
    hull_tolerance_m=1.5e-4,
    include_links=(r"(?i)(hand|palm|thumb|index|middle|ring|pinky)",),
    strip_collision_links=(r"_tip$", r"_palm_casing$"),
    min_link_mass_kg=1e-4,
    strip_gazebo_and_transmission=True,
    audit_json_name="collision_audit.json",
)
hand_report = generate_urdf_collision_convexes(
    urdf_path="./assets/arm_with_hand.urdf",
    output_urdf_name="arm_with_hand_opt.urdf",
    cfg=hand_cfg,
)
print(
    f"Reduced {hand_report.total_faces_before} -> {hand_report.total_faces_after} "
    f"faces ({hand_report.face_reduction_ratio}x), watertight={hand_report.all_active_watertight}"
)
```

## Command-Line Interface

Use the unified CLI for one-off or batch asset preparation:

```bash
embodichain decompose-urdf [OPTIONS]
```

### Options

| Argument | Type | Default | Description |
|---|---|---|---|
| `--urdf_path` | `str` | required | Path to the source URDF. |
| `--output_urdf_name` | `str` | `articulation_acd.urdf` | Name of the generated URDF. |
| `--output_dir` | `str` | `None` | Isolated output directory (stages unchanged meshes under `vis/`). |
| `--mode` | `coacd \| single_hull \| obb` | `coacd` | Collision generation strategy. |
| `--max_convex_hull_num` | `int` | `8` | Maximum hull count for each mesh when `--mode coacd`. |
| `--max_hull_vertices` | `int` | `64` | Maximum vertices per hull when `--mode single_hull`. |
| `--hull_tolerance_m` | `float` | `1.5e-4` | Hull outside-violation tolerance in metres when `--mode single_hull`. |
| `--include_links` | regex (repeatable) | all links | Select matching links to process. |
| `--exclude_links` | regex (repeatable) | none | Keep original collisions on matching links. |
| `--strip_collision_links` | regex (repeatable) | none | Remove `<collision>` tags on matching selected links. |
| `--min_link_mass_kg` | `float` | `None` | Clamp near-zero link masses (kg) with an inertia floor. |
| `--recompute_inertia` | flag | disabled | Recompute inertia from generated collision geometry. |
| `--scale` | 3 floats | `None` | Per-axis scale factors, for example `--scale 1.5 1.5 1.5`. |
| `--strip_gazebo_and_transmission` | flag | disabled | Remove top-level `<gazebo>` and `<transmission>` tags. |
| `--audit_json` | `str` | `None` | Save the structured audit report as JSON in the output directory. |

The Python API and CLI intentionally have different default CoACD hull limits:
`16` for the function and `8` for the CLI.

### Examples

```bash
# Generate multi-hull CoACD collision meshes beside the source URDF.
embodichain decompose-urdf \
    --urdf_path ./assets/my_robot.urdf \
    --output_urdf_name my_robot_convex.urdf \
    --max_convex_hull_num 16

# Build compact watertight single-hull colliders for a dexterous hand into an
# isolated directory without modifying the source assets.
embodichain decompose-urdf \
    --urdf_path ./assets/arm_with_hand.urdf \
    --output_dir ./outputs/hand_opt \
    --output_urdf_name arm_with_hand_opt.urdf \
    --mode single_hull \
    --max_hull_vertices 64 \
    --include_links '(?i)(hand|palm|thumb|index|middle|ring|pinky)' \
    --strip_collision_links '_tip$' \
    --min_link_mass_kg 1e-4 \
    --strip_gazebo_and_transmission \
    --audit_json collision_audit.json

# Replace mesh colliders with pure-NumPy analytical OBB <box> primitives.
embodichain decompose-urdf \
    --urdf_path ./assets/my_robot.urdf \
    --output_dir ./outputs/obb_opt \
    --output_urdf_name my_robot_obb.urdf \
    --mode obb

# Scale the model and recompute inertia.
embodichain decompose-urdf \
    --urdf_path ./assets/my_robot.urdf \
    --output_urdf_name my_robot_scaled.urdf \
    --recompute_inertia \
    --scale 0.5 0.5 0.5
```

## Output Layout

When `output_dir` is omitted (default), files are written relative to the
source URDF directory (`assets/`):

```text
assets/
├── robot.urdf
├── robot_processed.urdf
├── Collision/
│   └── *_auto_convex.obj   # Or <link>.stl in single_hull mode.
└── Scale/                  # Created only when --scale is used.
```

When `output_dir` is set, the source directory remains untouched and the output
directory is self-contained with short relative paths:

```text
outputs/hand_opt/
├── arm_with_hand_opt.urdf
├── collision_audit.json    # Created only when --audit_json is used.
├── col/
│   └── <link>.stl          # Generated collision meshes.
└── vis/
    └── m0.stl, m1.stl, ... # Relative symlinks to unchanged source meshes.
```

Review the generated URDF before simulation, especially when using non-uniform
scaling or inertia recomputation. The inertia calculation assumes unit mesh
density, and non-watertight geometry may produce inaccurate values.
