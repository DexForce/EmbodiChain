# IK Solvers

## Find the owner

| Change or question | Start here |
|---|---|
| Public solver/config names | `embodichain/lab/sim/motion/solvers/__init__.py` |
| FK/IK adapters, TCP, limits and capabilities | `embodichain/lab/sim/motion/solvers/base_solver.py` → `BaseSolver`, `SolverCfg` |
| Robot config decoding and solver binding | `embodichain/lab/sim/cfg/robot.py`, `embodichain/lab/sim/objects/robot.py` |
| Chain/reduced-model construction | `embodichain/lab/sim/utility/solver_utils.py` |
| Seed generation and retrieval | `embodichain/lab/sim/motion/solvers/qpos_seed_sampler.py`, `qpos_seed_sel_sampler.py` in that directory |
| Pink posture integration | `embodichain/lab/sim/motion/solvers/null_space_posture_task.py` |
| Floating-root full-tree FK and link-origin velocities | `embodichain/compute/kinematics/tree.py` → `TreeKinematics`, `LinkKinematics`; URDF geometry and explicit tensor joint order |
| Batched matrix products shared with models/tasks | `embodichain/compute/kinematics/matrix.py` → `matrix_product`, `matrix_vector_product`; compiled small matrices and Torch fallback |
| Analytical kernels | `embodichain/compute/kinematics/_warp/` |
| Bounded B=1 waypoint branch search with solver callbacks | `embodichain/compute/kinematics/ik_path.py`; stateful adapter in `lab/sim/motion/ik.py` |

`SolverCfg.from_dict()` resolves a configured type; `init_solver()` creates its
stateful instance. Robot binds solvers to control parts and synchronizes robot
limits. Read [robot configuration](../robot-system/robot-system.md) for part
resolution and asset/chain agreement, rather than duplicating that assembly
inside a solver.

Import public APIs through `embodichain.lab.sim.motion.solvers`. The motion
parent must remain lazy: solver exports must not import planners, the motion
generator or offline workspace analysis during Robot initialization.

## Choose the implementation

The registry is the inventory; inspect the matching module and config for
current options and dependencies. The main change sites are:

| Need | Solver module under `motion/solvers/` |
|---|---|
| Analytical structure for SRS, OPW, UR or Franka (FEP) arms | `srs_solver.py`, `opw_solver.py`, `ur_solver.py`, `fep_solver.py` |
| Model-derived 6R / SRS 7R, opt-in near-parallel correction, prepared Warp RR on CPU/CUDA and optional pinned CPU reference | `ssik_solver.py` |
| General iterative PK solve and multi-start seeds | `pytorch_solver.py` |
| Reduced Pinocchio model or task-based QP | `pinocchio_solver.py`, `pink_solver.py` |
| Jacobian differential commands | `differential_solver.py` |
| Checkpoint-dependent learned inference | `neural_ik_solver.py` |

Use [add-solver](../../../.agents/skills/add-solver/SKILL.md) for a new solver.
Read [solver details](solver-details.md) for cross-call state, analytical buffer
ownership, Pink frame/limit adaptation or seed-cache invalidation.

For graph-preserving fixed-step DLS, use the standalone
[learning layers](../learning-layers/learning-layers.md). They call the compute
implementation directly without a registered runtime solver. Existing solver
names do not imply end-to-end differentiability.

The benchmark's partial-pose TOPPRA route uses the private inference solver in
`compute/kinematics/_masked_ik.py`, supplied with batched FK and joint limits.
It is separate from registered full-pose robot IK; its active-component contract
and benchmark attribution belong to the
[motion planner details](../motion-planning/planner-details.md).

## Frame and result contracts

Solvers consume poses relative to the configured chain root and apply the TCP
transform. Robot/integrations own arena/root conversion and robot/solver joint
ordering. Check those frames, device, radians and effective limits before
changing numerical convergence settings. Shared quaternion conventions belong
to [simulation](../simulation-system/simulation-system.md); external adapters
own any conversion.

`BaseSolver.get_fk_batch()` and `get_ik_batch()` flatten and restore arbitrary
leading batch axes. FK returns `(..., 4, 4)`; nearest IK returns boolean success
`(...)` and qpos `(..., dof)` without a candidate axis. Robot broadcasts root
transforms over those axes without materializing per-target copies.
`BaseSolver.get_fk()` falls back to the same eager PK computation if the optional
compiled FK fails at warmup or later encounters a Dynamo compilation/cache limit.
That fallback preserves TCP application and gradients; ordinary input/runtime
errors still propagate. Do not raise global compiler-cache limits to make a
multi-robot benchmark complete.

Concrete `get_ik()` APIs retain their own candidate and failure shapes. Pink
returns `(N, 1, dof)`. Pytorch's normal nearest path retains a singleton
candidate axis when successful and returns `(N, dof)` when every target fails.
Its all-solutions path always returns validity `(N, samples)` and positions
`(N, samples, dof)`, including the early all-targets-failed path. Do not squeeze
blindly or assume all-solutions masks share one universal shape. Preserve batch
size one; prefer the batch adapter when only the nearest solution is needed.

## Continuous batch IK

`Robot.compute_batch_ik(..., continuous=True)` first checks the typed
`supports_continuous_batch_ik` capability, before frame conversion or candidate
generation. Unsupported solvers raise `ValueError`; independent per-target IK
remains available without that capability.

A supporting solver supplies all-candidate IK and `_select_continuous_ik_path`.
Robot calls `_get_continuous_ik_path` after coordinate conversion; its default
implementation generates candidates and invokes that selector. A solver may
override this target-aware hook when generation depends on each previous result.
The hook consumes candidates `(B, N, K, dof)`, validity `(B, N, K)` and initial
seeds `(B, dof)`, returning validity `(B, N)` and a path `(B, N, dof)`.
Candidate count `K` belongs to the solver; OPW implements this capability.
Pytorch also implements it by choosing each valid multi-start candidate nearest
to the preceding selected posture under `ik_nearest_weight`; this continuous
path selection is independent of its ordinary per-target
`ik_solution_selection` policy. Both nearest comparisons fold candidates into
`[-pi, pi]`; opt-in `PytorchSolverCfg.ik_wrap_to_seed` compares and returns the
whole-turn equivalent nearest the seed or previous waypoint on revolute joints
whose limits exceed one turn, so a joint near `+-pi` keeps its branch. The rule
is the pure `compute.kinematics.nearest_periodic_equivalents`, applied through
`BaseSolver.nearest_periodic_equivalents` with the chain's joint types; other
backends can adopt it the same way.

FEP opts in with `continuous_path_joint_step` (requires `redundancy_search`).
Independent q7 searches seeded by the preceding answer alternate between
sampled q7 values and, near the shoulder singularity (q2 near 0), between
distant joint-1/joint-3 pairs, so Cartesian retiming never converges. The path
hook tries the seed's q7 for every sample, then a quintic q7 ramp to the end
value with the shortest bounded weighted joint path, then a bounded per-sample
search with an unbounded fallback. A single keyframe keeps the point query.
Such lookahead needs the whole path, so FEP also sets
`continuous_ik_whole_path`; `MotionGenerator` then passes each Cartesian path
in one call instead of 32-sample chunks. Both capabilities default to off.

## Computation and state ownership

Stateful configuration, device buffers, seed policy, TCP and limit updates stay
in `lab/sim/motion/solvers`. Pure OPW/SRS/UR/FEP/SSIK kernels belong to
`compute/kinematics/_warp/` and cannot import simulation modules.
`utils/warp/kinematics/*_solver.py` retains compatibility aliases only.

Analytical scratch reuse must not let later calls mutate earlier public results.
See [buffer lifecycle](solver-details.md#analytical-buffers-and-selection) before
changing allocation, stream behavior or nearest/all-solutions dispatch.

FEP validates Franka-compatible URDF geometry at its configured `reference_qpos`
and shares one CPU/CUDA kernel. The optional reference posture rebases geometric
reconstruction; joint inputs, outputs, seeds, limits and final FK acceptance keep
the original URDF coordinates. `axis_alignment_tolerance` permits explicitly
calibrated CAD-axis deviations without relaxing the separate FK tolerances.
The seed fixes q7 unless `redundancy_search` is enabled; finite search failure
does not prove global unreachability. Arm-angle preferences are soft, while
FK acceptance, joint limits and `max_joint_step` remain hard constraints.
Per-call `arm_angle` belongs to `FEPSolver.get_ik`; Robot's generic IK facade
uses the solver configuration. `ik_solution_selection="manipulability"` ranks
valid fixed-q7 branches, or the eight candidates retained by search, using the
shared Yoshikawa helper. It does not rank every sampled q7 candidate. Near-equal
scores use weighted seed distance to avoid mirror-branch jumps from roundoff.
`num_samples` is rejected; enable adaptive `redundancy_search` explicitly.
Franka defaults to FEP with `redundancy_search=True`; the
`examples/sim/motion/solvers/fep_solver.py` circle demo uses that robot default
and adds a per-step joint bound for its 50 Hz commands.

SSIK derives normalized POE geometry from the actual PK chain. Strict Warp accepts
three-parallel 6R or concurrent-shoulder/wrist SRS 7R. Explicit near-parallel 6R
mode generates geometric branches and applies bounded original-model numerical
polishing; it must not be described as pure geometric IK. Explicit Warp
`geometry_mode="rr"` uses verified offline coefficients and matrix-pencil
solving on CPU/CUDA, rejecting unrelated joint prefixes. `cuda_rr` remains
a CUDA-only compatibility alias for the same provider. The runtime cannot derive
coefficients or switch to another solver. The optional pinned reference is
CPU-only; general algebraic models
require an explicitly built artifact and matching manifest before initialization.
Its build/load boundary lives in `solvers/_ssik_reference.py`; Warp imports do not
load that dependency. Explicit prepared ARX5/Rizon4S reference artifacts live in
`embodichain/extensions/robots/_ssik_artifacts/`; the former contains actual-model RR
coefficients, while the latter certifies the pinned prebuilt joint prefix and
bakes its terminal-frame correction. The offline builder's `--prebuilt-model`
option verifies joint order, normalized axes and pre-terminal offsets before
reuse. Loads verify prebuilt source and coefficient sidecars against the
manifest before executing the adapter. Prepared joint-lock queries use only
the verified fixed cached-RR grid: seed changes reorder those samples, and an
empty sweep cannot enter an unprepared HP/symbolic path. These do not expand
strict Warp geometry. The CUDA coefficient bundle and chart consistency
certificate live under compute `_warp/data/`; its reproducible builder is under
`scripts/benchmark/robotics/kinematic_solver/`. Preserve that manifest and
third-party provenance when rebuilding. CUDA scratch validation includes driver
local-stack allocation, not only Torch/Warp counters.
SRS all-candidate results enumerate sampled swivels only. Opt-in seed-local
search adds one geometric redundancy optimum to the unchanged global/seed pool.
Its target-aware path hook uses the preceding result for both generation and
selection. Near-parallel mode also regenerates its corrected candidates and
periodic representatives from each preceding result on CPU/CUDA. Prepared RR's
opt-in seed-local mode uses a separate parameterized POE coefficient bundle;
local and Jacobian-predicted lock angles generate algebraic roots, never returned
linearized joint solutions. Its path hook regenerates the full global/local
pool from the preceding result. Fixed RR retains the original cached lock grid.
Runtime CPU RR uses Warp kernels; its independent SciPy QZ oracle is never
selected by production dispatch. Benchmark reference alignment is explicit and
quality-only, keeping the official SSIK package outside normal execution.
Parameterized RR conditions small valid-pose rotation roundoff only for its
SO(3) coefficient identities; original targets still own final FK acceptance.
CPU and CUDA share bounded algebraic root refinement against the original
quadratic pencil before back substitution. It retains the existing root mask
and lock samples, uses global chunked scratch, and cannot invoke pose IK or
the optional QZ/reference oracle to repair a failed query.
Other modes use `_get_continuous_ik_candidates` and the shared
selector. Hard step bounds apply relative to the preceding selected posture;
failed waypoints retain that posture and a false validity mask.

## Focused validation

| Changed boundary | Existing coverage |
|---|---|
| Typed capability and solver config decoding | `tests/sim/motion/solvers/test_base_solver.py` |
| Concrete algorithm and failure behavior | Matching `test_*_solver.py` under `tests/sim/motion/solvers/` |
| Batch/frame restoration, scratch reuse, CUDA streams | `tests/sim/motion/solvers/test_analytic_batching.py` |
| Seedless calls and seed database invalidation | `tests/sim/motion/solvers/test_default_qpos_seed.py`, `test_qpos_seed_sel_sampler.py` in that directory |
| Compute import boundary | `tests/compute/test_imports.py` |

For viewer-only IK adaptation, follow
[native gizmos](../sim-visualization/native-gizmos.md) instead of coupling solver
code to rendering. Algorithm parameters and benchmark setup remain in source
and `scripts/benchmark/robotics/kinematic_solver/`.
