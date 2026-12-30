# URDF Convex Decomposition

Use `embodichain decompose-urdf` to simplify collision meshes before
simulation. The command writes a new URDF and prints the number of converted
links, removed colliders and triangle counts.

```bash
embodichain decompose-urdf \
    --urdf_path ./assets/robot.urdf \
    --output_dir ./outputs/hand \
    --output_urdf_name robot.urdf \
    --mode single_hull \
    --max_hull_vertices 64 \
    --include_links '^hand_' \
    --exclude_links '_sensor$'
```

## Choose a representation

| Mode | Behavior | Use case |
|---|---|---|
| `coacd` (default) | Decompose the first collision if it is a mesh. Preserve subsequent collisions. | Concave parts that need multiple convex pieces. |
| `single_hull` | Transform the link's readable meshes into its local frame and fit one closed convex STL. | Finger segments with a limited vertex budget. |
| `obb` | Fit one oriented URDF box to the same points using principal axes. | Simple links for which a box is sufficient. |

If a link has no collisions, the tool uses visual meshes as input. CoACD
uses only the first visual. Fitting preserves primitives, unresolved URIs
and the original visual elements. A single hull or box can fill gaps between
separate meshes. Inspect contact surfaces before using the result.

CoACD uses Open3D and DexSim. The STL box path uses NumPy, and single hulls
also require SciPy. Other mesh formats, mesh scaling and mesh inertia use
`trimesh` (available in the `geometry` extra).

## Select links and control geometry

- Repeat `--include_links` to select links by regex. Omit it to select all.
  A match on any `--exclude_links` pattern takes precedence.
- `--strip_collision_links` removes **all** collisions on matching selected
  links and skips fitting them. Visuals, joints and mimic relations remain.
- `--max_convex_hull_num` limits CoACD pieces per mesh. The existing defaults
  are 8 for the CLI and 16 for Python.
- `--max_hull_vertices` limits a single hull to 64 vertices by default.
  At least four non-coplanar points are required. Refinement stops at the
  vertex budget or when no input vertex lies more than 0.15 mm outside any
  hull face plane. A small budget can produce a larger final error.
- `--scale X Y Z` applies positive factors to meshes and origins across the
  model before filtering. Review non-uniform scaling and primitive sizes.
- `--recompute_inertia` replaces the mass, center of mass and inertia of
  converted links using all their final collisions at unit density.
  Contributions are additive, so overlapping volumes count more than once.
  Leave this off to preserve calibrated inertial properties.

## Use from Python

```python
from embodichain.toolkits.acd import (
    URDFCollisionOptimizeCfg,
    generate_urdf_collision_convexes,
)

cfg = URDFCollisionOptimizeCfg(
    mode="single_hull",
    output_dir="./outputs/hand",
    include_links=r"^hand_",
    exclude_links=(r"_sensor$", r"_mount$"),
    max_hull_vertices=48,
)
result = generate_urdf_collision_convexes("./assets/robot.urdf", "robot.urdf", cfg=cfg)
print(result.processed_links, result.original_faces, result.optimized_faces)
print(result.output_path, result.max_error_mm)
```

You can also pass options directly, for example
`generate_urdf_collision_convexes("robot.urdf", "boxes.urdf", mode="obb")`.
Use a single regex string or a sequence for each filter.

`CollisionOptimizationResult` lists converted and stripped links separately.
Face counts cover only meshes used for conversion. A box contributes zero
mesh triangles and zero hulls. Only `single_hull` reports `max_error_mm`.

## Locate generated assets

Pass a filename for `--output_urdf_name` (default `articulation_acd.urdf`).
Without `--output_dir`, generated meshes go under `Collision/` beside the
source URDF. With a separate output directory they go under `col/` there.
Scaling writes auxiliary meshes under `Scale/`. Existing inputs are protected
and different generated meshes receive distinct filenames.

Retained meshes and textures are referenced relative to the output URDF.
Keep the original assets accessible when moving it. Missing local resources
prevent relocation. The consuming loader must resolve package URIs.
