# Affordance sampling boundary

Read this when changing geometric pose variation in Atomic Skills.
[Topic overview](atomic-actions.md).

## Ownership

`Affordance` owns sampling inside legal geometry: antipodal grasp candidates,
interaction points, assembly symmetry, Press contact-frame roll, and declared
Twist grasp-roll symmetry. The public entry point is
`Affordance.sample_candidates()`. Do not add a competing candidate `select()`
method or a strategy hierarchy.

`AffordanceSamplingContext` is immutable caller-owned identity: `count`, `seed`,
`episode_id`, and `attempt_id`. It flows through `PlanningContext`; Affordances
never retain it. `AffordancePoseCandidates` retains poses, costs, and an
explicit validity mask. `AffordanceSample` returns row-local success, poses,
and owned metadata.

A caller can supply keyed `preferred_local_poses` from a previously verified
episode. A non-nominal pose selection may match one of the current valid,
geometrically distinct alternatives in the same reference frame. The ordinary
rank applies when no equivalent alternative exists. The sample records the
current candidate ID and whether it matched. The caller owns selection history.

Actions own IK, reachability, complete trajectory feasibility, and diagnostics.
They intersect `AffordanceSample.success` with their feasibility result and put
the sampling record under `diagnostics.metadata["affordance_sample"]`.
Slide distance, Twist angle, and OpenDoor opening fraction remain exact
Action/Goal inputs rather than Affordance variation.

An Atomic Skill using the Antipodal generator requires a GraspValidator cache
and two configured contact pads. The worker validates proposals on the scaled
target mesh in an isolated physics process and caches object-local TCPs,
contact widths and tested joint commands by hand URDF, mesh and validation settings. The target is
validated on its simulated collision representation when its binding supplies one
(`validation_attrs["collision"]`; Task Program bindings supply it for meshes and convex
primitives, not for compound shapes, whose parts collide separately), otherwise on the
default 12-hull decomposition. Width-aware labels require the exact collision
and policy key. Regenerate older caches before planning.
An `env_variants` replacement is validated with its own physics and collision, so
its labels prepared with the parent's physics no longer resolve; a missing label
names `precompute-grasp-cache`, which prepares matching ones.
An explicit refresh regenerates each cache key once per service instance. The standalone host prepares the resolved invocation before compiling it.
Deployment precomputation lowers matching program occurrences and reads the same
resolved endpoints and final TCP options. Shared affordance queries delegate to
the supplied geometry generator. Atomic Skills require physical labels when they
register an Antipodal generator and keep planning read-only. For a bound hand the
validator applies the mounted joint drives and link contact properties under
their native URDF names.
Changing a finger gain, effort limit or pad friction selects a new cache entry.
A configured object-local pickup or receiving pose selects the exact contact
pose for that phase. It needs no sampled labels for the calibrated phase.
The primitive still plans the approach and verifies its physical effects.
PickUp, AxisAlign, HandOver, Slide, OpenDoor and CoordinatedPickment first
filter the final calibrated TCP +Z against the requested direction in the
current scene. The default cone has a 20° half-angle. Surviving labels pass
through the contact-frame closing-axis filter and the configured region,
support-clearance and gripper checks. Before waypoint IK, eligible labels are
ranked by contact-frame geometric cost with label order breaking ties. External
providers retain their order, and geometric generators retain their candidate costs.
For each selected grasp the pre-grasp position is the grasp position minus the
pre-grasp distance along that TCP's own +Z. HandOver and coordinated grasps
retain their per-arm regions. HandOver end grasps exclude the central 20%
of the mesh span along the partition axis. HandOver can configure source and
receiving TCP angle limits independently in degrees. During vertical pickup, the source
approach uses the farther arm root when the TCP projects within the pre-grasp
distance of the object in XY. This preserves a source-side approach after a
drop beneath the gripper. The live angle limits reuse the same physical labels.
Handle validation tests the isolated link mesh. Slide and OpenDoor check
motion against the live joint. In the validation cache,
`validation_support_up_axis` is object-local and guides stable drops.
`validation_approach_directions` is expressed in the validation world. Both
affect the label key independently of the live TCP cone. Suspended handles and receiving
hands skip the inferred tabletop. Explicit mirror, upright and retraction
adjustments and PickUp's `grasp_frame_to_eef` are applied before physical
validation and included in the cache key. Labels test both orientations about
the final TCP's local Z axis for parallel pads. Width-aware single-pivot
labels pair and rank the sampled `contact_pose` before applying the opposite
half-angle correction. Both sides retain the actual validated TCP and command
for clearance checks and execution. The runtime
`tcp_symmetry` setting uses the same file in either mode. Its default,
`z_roll_180`, allows both tested sides. With `none`, only surviving original
sides are eligible. The per-label `authored_mask` also identifies original
trials mapped to the second side of a retained pair. Full legacy tables can
recover these IDs from their trials. Older compact pairs retain only the
representative's original side and can be regenerated. Pose NMS treats reversed
pairs as the same grasp and prefers a complete pair over a nearby compatible
singleton. The retained label IDs identify exact tested TCPs, with a missing
side marked -1. Legacy pose-only providers supply singletons.
Keep the file key and label ID together across hand-command pools. Resolve
the selected side's tested command in endpoint order before trajectory checks.
A retry replaces both pose and command only on accepted rows. An explicit
grasp override selects fixed validation. A semantic prototype can use the
selected command, while a recorded hand requires fixed validation.

Branch selection and preferred-pose matching operate on groups that pass
waypoint IK. By default, paired queries prefer groups with a reachable,
physically tested side within 90 degrees of twist about TCP Z from the arm's
starting frame. Grasp quality order is preserved within this set. If every such
side is unavailable, the first reachable farther side is used. Within a group
the default picks the side closest in rotation. PickUp and each HandOver role
can independently select the side by joint travel while preserving group quality order. PickUp and the
receiving hand can also rerank a bounded shortlist by travel. A full
trajectory failure can retry the other validated side for that row. An
existing hold keeps its attachment, and successful rows keep their
trajectories. A preview host can additionally
check the commanded PickUp approach against scene collision geometry.

## Current host boundary

The only host integration is direct simulation. The PickUp, AxisAlign,
HandOver, OpenDoor, Press, Slide, and Twist examples map
`--affordance_branches` one-to-one to simulation rows and inject the context
through the shared host helpers in
`examples/sim/atomic_skill/support.py`. HandOver samples pickup
and receiving grasps in separate named streams while preserving opposite object
ends and per-row arm assignment; its diagnostics retain the selected assignment's
candidate metadata and control parts. When the hands use different providers,
a provider-specific diagnostic is null on rows where it does not apply.
Press samples local contact-frame roll;
the Twist example explicitly declares `grasp_roll_range=(-pi, pi)` for parallel
branches. Press, Slide, and OpenDoor examples use `ik_interp` for their exact
Cartesian contact/path samples.

The seed and attempt identity control Affordance selection, not upstream grasp
generation. Antipodal approach-direction perturbations still use PyTorch's
global RNG and each row has its own candidate pool. Candidate IDs and reuse
flags are row-local; they do not certify cross-row uniqueness. One branch keeps
sampling disabled. See the human-facing
[example matrix](../../../docs/source/overview/sim/atomic_skills/affordance_sampling.md)
for supported geometric freedom and CLI examples.

Do not route this feature through Task Program, the Gym bridge, environment
configuration, episode retry/commit, or dataset recording until those hosts
define an explicit expansion policy.

## Change and validation sites

- Sampling contracts and selection: `affordance/sampling.py`.
- Geometric samplers: `affordance/interactions.py`.
- Feasibility and diagnostics: matching file under `atomic_skills/primitives/`.
- Direct host examples: `examples/sim/atomic_skill/` and its shared
  `support.py` sampling helpers.
- Tests: `tests/sim/atomic_skills/test_affordance_sampling.py`,
  `test_affordance.py`, `test_actions.py`, `test_core.py`, and `test_engine.py`.
