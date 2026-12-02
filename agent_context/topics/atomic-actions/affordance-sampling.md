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
target mesh in an isolated PhysX process and caches object-local TCPs and
opening widths by hand URDF, mesh and validation settings. An explicit refresh
regenerates each cache key once per service instance. The standalone host prepares the resolved invocation before compiling it.
Deployment precomputation lowers matching program occurrences and reads the same
resolved endpoints and final TCP options. Shared affordance queries delegate to
the supplied geometry generator. Atomic Skills require physical labels when they
register an Antipodal generator and keep planning read-only. For a bound hand the
validator applies the mounted joint drives and link contact properties under
their native URDF names.
Changing a finger gain, effort limit or pad friction selects a new cache entry.
PickUp, AxisAlign, HandOver, Slide,
OpenDoor and CoordinatedPickment rank eligible labels by live closing-axis
and contact-center cost, then TCP +Z alignment, and check each skill's IK
waypoints in groups of 50. HandOver and coordinated grasps retain their
per-arm regions. HandOver can additionally limit the source and receiving TCP
approach angles independently in degrees. During vertical pickup, the source
approach uses the farther arm root when the TCP projects within the pre-grasp
distance of the object in XY. This preserves a source-side approach after a
drop beneath the gripper. The live angle limits reuse the same physical labels.
Handle validation tests the isolated link mesh; Slide and
OpenDoor check motion against the live joint. Suspended handles and receiving
hands skip the inferred tabletop. Explicit mirror, upright and retraction
adjustments and PickUp's `grasp_frame_to_eef` are applied before physical
validation and included in the cache key. A generator declaring
`tcp_symmetry: z_roll_180` validates both orientations around the final
calibrated TCP's local Z axis. The cache records the two tested label IDs
as one grasp, with a missing side marked -1. Each skill checks its own path
for both eligible sides and uses its arm's starting TCP to choose within the
pair. PickUp can use joint travel to break an angular tie or explicitly
rank a bounded set of reachable grasps by travel. A requested single side
uses its original validation key. Legacy pose-only labels supply singletons.
Branch selection and preferred-pose
matching operate on the ranked labels that pass waypoint IK. A preview host with
physical collision geometry can screen the commanded PickUp approach before
accepting a label. Rejected labels stay out of that row’s selection pool;
the rollout still checks measured collision and task events.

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
