# Pose-only FK and rollout storage

`embodichain.compute.kinematics` lazily exposes `KinematicModel`, `FrameSelection`,
`BatchedPoseFK` and `FKWorkspace` from `pose_fk.py`. Importing them does not load
Warp, Newton or simulation. The compute root remains free of Torch imports.

`KinematicModel.from_urdf()` reads XML geometry only, without opening referenced
meshes. It freezes a single fixed-root tree, every independent movable joint's
input order, origin transforms, axes and limits. Fixed, revolute, continuous and
prismatic joints are supported; mimic, floating-root and multi-coordinate joints
are rejected. Application adapters own controlled-joint mapping, non-controlled
defaults and world/root transforms. Do not silently drop movable joints.

For a branched hand, `embodichain.compute.kinematics.hand.HandFK` resolves
mimic multipliers, offsets and joint limits before constructing a full-coordinate
`KinematicModel` view. It exposes root-relative double-precision CPU matrices.
Use the original URDF for simulation and map commands by active joint name.

`FrameSelection` freezes output order and fixed link-to-frame xyz/xyzw offsets.
`BatchedPoseFK(q)` maps `(..., J)` to root-relative `(..., F, 7)` xyz/xyzw poses.
It does not project joint limits. Torch supports float32/64; the private
`_warp/pose_fk.py` backend supports float32 and is selected automatically on CUDA.
Both paths propagate poses only, with no velocity state or Newton `eval_fk` call.
The production contract promises first-order joint-coordinate gradients, not
model-parameter or second-order gradients. `TreeKinematics` with a fixed root,
zero velocities and float64 is an independent reference, not the production path.

Ordinary calls own stable output storage. A workspace is exclusive to one
operator, exact batch shape and one live rollout; concurrent work needs separate
workspaces. A differentiable Warp workspace allocates one input/body/output slot
and Tape per horizon step. All forward activations survive until backward. Wrap
each microbatch's complete forward and backward in `workspace.rollout(horizon)`;
only model-parameter gradients accumulate across microbatches. Missing backward,
over-capacity use, repeated backward and stale graphs fail explicitly. Exceptions
abandon the graph, clear adjoints and release recorded launches. Returned joint
gradients own storage, so clearing reusable buffers cannot change them.

Workspace output is borrowed. Copy trajectories or diagnostics before context
exit. A no-grad workspace cycles through at most two slots, so copy a needed
result before those slots are reused even inside the context. Torch uses normal
autograd-owned tensors while enforcing the same capacity/lifetime checks.
Each CUDA context uses one Torch stream for FK, backward and consumers. Cleanup
records an event on that stream; a later context waits before reusing storage,
including after exceptions. Do not use borrowed tensors on untracked streams.

Warp's active Tape and device stream are shared across Python threads. Pose FK
guards initialization, allocation, stream scopes, copies, launches, adjoint
reset/backward and temporary-buffer retirement with one reentrant host dispatch
lock across backend instances. The lock does not wait for GPU completion, and
switching Warp scopes adds no cross-stream waits. Separate workspaces retain
their own Torch-stream dependencies, so background no-grad sampling cannot
enter a training Tape or redirect its kernels. The warmed multithread regression
checks both shared and separate operators against independent FP64 geometry and
gradients.

`tests/compute/kinematics/test_pose_fk.py` covers branched FP64-reference geometry
and VJPs, noncontiguous/reordered coordinates, attachments, fixed-only models,
full-horizon gradients, output ownership, exceptional release and CUDA reuse.
`tests/compute/test_imports.py` owns shared compute import boundaries.
