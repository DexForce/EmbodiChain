# Trajectory Expansion

Two demonstrations can start from the same layout and end at the same
goal while following different paths. Decide whether the contact itself
can change before choosing a motion operator.

## Choose what may move

| Goal | Operation | Keep fixed |
| --- | --- | --- |
| Pick the cube from a different side | Sample another admissible grasp with [affordance sampling](../../sim/atomic_skills/affordance_sampling.md). | The object identity and intended placement. |
| Take a different route between contacts | Change joint positions or via points in an editable free-motion phase. | The annotated contact waypoints. |
| Reach the same waypoints with different timing | Retime eligible free-motion intervals. | The path and required contact and hold durations. |

The [Trajectory Variants](../../sim/motion/trajectory_variants.md) page
includes an interactive comparison of joint paths, tool positions and timing.
Use it to inspect a proposed change before running a physical collection.

## Read a motion profile

The bundled `job.motion.yaml` points to `motion.yaml`. It applies a joint
residual to an authorized motion phase. Timing variation is disabled.
These settings describe proposals. The number of stored episodes still
depends on execution and acceptance.

```{literalinclude} ../../../../../examples/expansion/engine/motion.yaml
:language: yaml
:start-at: trajectory:
:end-before: visual:
```

From the repository root, inspect the resolved job.

```bash
embodichain expansion preflight --job examples/expansion/engine/job.motion.yaml
```

In the [expansion showcase example](https://github.com/DexForce/EmbodiChain/blob/main/examples/expansion/engine/showcase/README.md), compare measured joints
and tool positions at the same task phase. A small joint change can shift the
gripper enough to miss a contact. Check the measured lift and release before
counting the episode.

## Start from recorded motion

A Real2Sim job can use `motion_source: prototype` with a prepared source
profile. Keep its recording identity, calibration and permitted transforms
with the deployment. Use only the spatial or timing changes authorized by
that source. Task Program still decides which calls execute and which
outcomes to verify.

The [Expansion Engine examples](https://github.com/DexForce/EmbodiChain/tree/main/examples/expansion/engine#real2sim)
describe how to prepare the carton prototype. To vary the observation
of a rollout, see [Visual Expansion](visual.md).
