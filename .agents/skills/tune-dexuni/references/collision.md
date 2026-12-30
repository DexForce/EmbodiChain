# Collision review before tuning

Use the requested environment from the checkout. The geometry checks use
SciPy and Trimesh (available through the `geometry` extra).
`run_trials.py` prepares the unmodified case and each supplied holdout in a
separate process **before the first baseline**. Holdouts generated after
selection get a separate check under `fresh-preflight/` before replay.
Warnings allow the remaining cases and trials to run. A blocker stops the
initial search or disqualifies the selected candidate during holdout checks.
For diagnosis alone use a new directory and `--preflight-only`.

```bash
S=.agents/skills/tune-dexuni/scripts
T=examples/sim/atomic_skill/tuning
D=$(mktemp -d)
python "$S/run_trials.py" --preflight-only --adapter "$T/revo1_trial.py" \
    --case examples/sim/atomic_skill/assets/grasp134.npz --output "$D/hand"
```

For PickUp, use `--adapter "$T/pickup_trial.py"` with a saved case. Before
recording, combine `--preflight-only` with `--case pickup:so101`,
`--case pickup:default` or `--case pickup:ur10`. For a Task Program use
`--adapter "$S/task_trial.py" --case DEPLOYMENT`. Inspect `preflight.md`,
`preflight-*/collision.json` and `run.log`, including any warnings.
A blocked initial check must have no numbered trial, parameter diff or best configuration.
Setup can populate normal caches. Do not bypass the check by running the
adapter directly or exercising a different gripper.

## Interpret the result

- Read the effective Newton COM and enabled collision geometry in the same
  body frame. Inspect each articulated link separately, including the palm,
  and each dynamic object. The adapter checks a single prepared environment.
  Recheck each distinct variant or reset that alters geometry or inertia.
  Static scenery and `helper_frame` links do not count toward coverage.
  Only empty URDF root or fixed frames without visual or collision geometry
  and without physical inertia qualify. This includes the SO101 gripper
  frame's zero inertia and 1e-9 kg placeholder. Any other link with no
  enabled collision shapes stops tuning. Check both the source model and
  the collision flags on the prepared link.
- `inside` passes when the COM lies in at least one collision solid within 1 µm.
  For closed triangle meshes the check uses signed winding numbers so
  overlapping outward shells count as solid and an inward shell can bound
  a cavity.
  A `gap` places the COM outside **all** solids but inside their combined convex
  hull within the same tolerance. Report the gap and continue tuning even
  when the nearest surface is far away. A hollow part can have a large gap.
- For `outside_hull`, divide the shortest distance to the combined convex hull
  (`hull_distance_mm`) by the diagonal of the axis-aligned bounding box of
  all enabled collision pieces on **that body** (`bbox_diagonal_mm`). Both
  measurements use scaled vertices transformed once into the body frame.
  Report `hull_offset_ratio` as a percentage. **Warn and continue below 10%.
  Stop at 10% or above.** This threshold screens for possible model errors
  and does not predict physical stability. For a 60 mm diagonal, a 3 mm
  offset warns and a 6 mm offset blocks. The distance to the nearest
  individual piece (`distance_mm`) can be much larger. Neither distance
  measures hand–object penetration.
- `unresolved`, missing data or failed setup also stop tuning. Obtain the
  missing COM, units and physical shapes before retrying. Use source
  `<inertial><origin xyz>` only to cross-check Newton readback. Compare
  collision origins, mesh scale, component transforms, inertia overrides
  and the actual importer decomposition. Visual meshes cannot certify a pass.
  Sphere, capsule and native Newton cylinder containment is analytic.
  Combined hulls involving rounded primitives use sampled surfaces.
  Inspect borderline combined-hull results against the native geometry.

## Explain the finding and the repair

Report in the user's language. Name the case, object UID or robot and link,
piece count, local COM, classification, severity, nearest piece and distance.
For exterior COMs include the hull distance, diagonal and percentage. Give
absolute paths to the **source** URDF and collision mesh or to the object's
mesh, USD prim, task configuration, NPZ or creation code. Label generated
assembly files separately. Follow component prefixes, derived subtrees and
symlinks back to the original inputs. If automated attribution is incomplete,
trace the selected configuration and source assets before advising edits.
For `urdf_attachments`, use the source fragment that declares the affected
link. The generated `embodichain-urdf-*/robot.urdf` expires when the scene
closes. Resolve `asset://` meshes through `get_data_path` because cache
directories can include a version suffix absent from the asset ID.
Keep uncertain mappings explicit.

A COM in a real hollow part or slot can be valid. Treat the finding as a
review trigger. It does not prove the origin of vibration. Check the real
shape, units, frames and inertial origin first. For unintended gaps, recommend
repairing missing faces, closing the intended solid, or building a convex
proxy **per rigid link** in a working copy. Retain functional openings and
independently moving joints. For an outside-hull COM also check misplaced
meshes, scale and measured mass properties. Never move the COM, fill an
intentional opening, change geometry or adjust gains just to clear the check.
Keep the task, robot defaults, shared assets and caches intact. After the user
reviews or repairs the model, reassemble in an isolated workspace, rerun the
same preflight, and regenerate stale recordings and validation labels as needed.
Proceed with warnings once all cases have completed without blockers.

## Identify the publication target

For EmbodiChain assets **tell the user where the corrected files go**. Give
the asset ID, owning data descriptor, dataset repository, revision, folder and
exact archive or file name. Check the registered descriptor in the current
checkout and its provenance README. `_collision_sources.py` resolves common
cache prefixes and simple download descriptors without constructing datasets.
For unresolved or custom descriptors follow the registry and configured
origin manually. Do not infer a filename from a cache key or use a download
mirror, `resolve/` URL, local cache, or generated assembly as an upload target.
If the publishing destination remains unverified, identify the missing
information and ask the asset maintainer to confirm it.

For example, the current `BrainCoHandRevo1` inputs use
`BrainCoRightHand/BrainCoRightHand.urdf` and `BrainCoRightHand/Collision/*.obj`.
The [registered definition](../../../../extensions/src/embodichain/extensions/robots/brainco/revo1/assets.py)
points to `eef_assets/BrainCoHandRevo01_visacd_v1.zip` in the
[DexForceAI/embodichain_data dataset on main](https://huggingface.co/datasets/DexForceAI/embodichain_data/tree/main/eef_assets).
Preserve both hands and their relative paths. An authorized maintainer submits
the revised asset, synchronizes the descriptor checksum and provenance record,
then verifies a clean download and assembly. Reporting the destination grants
no permission to upload. For user-owned files give local repair paths only.
