# GraspKit parallel-jaw geometry

`AntipodalGraspPoseGenerator` requires an explicit `collision_geometry`.
Concrete `ParallelJawGripperCfg` defaults supply physical fields and an explicit
`grasp_generators` capability declaration. GraspKit takes keyword scalar inputs
(`model_id`, `min_opening_width`, `max_opening_width`) and numerical collision
geometry; it imports no hand Cfg and performs no hardware lookup. The Sim adapter
`build_gripper_collision_geometry` consumes the resolved description and builds its actual
URDF collision meshes, open joint state and calibrated TCP. Custom hardware
must provide its own geometry; missing geometry is an error.

## Construct a generator

```python
from embodichain.robot_registry import resolve_gripper_defaults
from embodichain.toolkits.graspkit.pg_grasp import (
    AntipodalGraspPoseGenerator,
)
from embodichain.lab.sim.utility.gripper_geometry import (
    build_gripper_collision_geometry, grasp_generator_parameters,
)

defaults = resolve_gripper_defaults("FrankaPandaHand")
generator = AntipodalGraspPoseGenerator(
    **grasp_generator_parameters(defaults),
    collision_geometry=build_gripper_collision_geometry(defaults),
)
```

Task Program, benchmark and example integrations use the same service and
geometry contract. The algorithm, collision policy and annotation/cache policy
retain their separate configuration objects. Marvin requires an explicit
`variant="left"` or `variant="right"` when selecting its Cfg because its two hands have different meshes.
A runtime TCP calibration can be supplied explicitly with `root_from_tcp`;
this changes the returned TCP poses without moving the physical geometry.
`root_from_contact_frame` independently calibrates the canonical grasp origin and
axes in the hand root. It re-expresses surface samples and candidate poses while
preserving the URDF geometry. Configured grasp services accept the same field;
keep it with the embodiment's grasp calibration rather than using a TCP offset
to stand in for contact calibration.

For a custom hand, construct `FixedGripperCollisionGeometry.from_urdf` with
its root/TCP, collision links, actual open joint positions, canonical-to-TCP
transform and point spacing. Use `link_from_tcp` for a virtual TCP and explicit
mesh-path mappings when a registered archive requires them. The loader records
URDF/mesh hashes, resolved joint transforms and the sampled geometry. It does
not construct a robot or simulator.

For simulated lift and disturbance checks, per-trial evidence and planning cache
precomputation, see the [GraspValidator and labeling guide](../../../examples/toolkits/grasp_labeling/README.md).

## Ranking preferences

`AntipodalGraspPoseGeneratorCfg` uses two relative weights. `angle_weight` favors closing
axes perpendicular to the requested approach, and `center_weight` favors contact
midpoints near the selected mesh center. Both default to `0.5`. Opening width
determines eligibility and is saved with the grasp.

```python
from embodichain.toolkits.graspkit.pg_grasp import AntipodalGraspPoseGeneratorCfg

algorithm_cfg = AntipodalGraspPoseGeneratorCfg(
    angle_weight=0.5,
    center_weight=0.5,
)
```

Weights must be finite, nonnegative and not all zero. Scoring normalizes their
sum while configuration snapshots retain the original values. Angle cost uses
deviation divided by pi/2; center cost uses distance divided by the farthest
surviving candidate's distance, with an epsilon guard for centered candidates.
Equal weights therefore specify coefficients, not equal physical tolerances.
Ranking does not relax opening limits, angle eligibility or collision checks.
Ordinary candidates and unqualified center proposals share this scoring policy.

Configured Task Program grasp services accept the same two scalar fields
alongside `center_mode` and `max_candidates`. These are algorithm settings,
independent of the selected hand's physical description.

Disk annotations contain contact pairs, not ranking costs. Changing weights
does not require deleting `antipodal_cache_*.npy`; construct a generator with
the desired algorithm configuration and reuse the annotations.

## Frames and collision scope

Sampling, candidate ranking and collision checks use a canonical contact frame:
X opens the jaws, Z approaches the object, and the origin is the antipodal-pair
midpoint. Opening width is the full distance between contact surfaces. Public
pose outputs are converted once to the geometry's declared runtime TCP; callers
must not add another hand-specific rotation. Explicit canonical poses can use
`geometry.canonical_to_tcp_poses` at the same boundary.

For Panda, native `fr3_hand_tcp` closes along Y. The conversion is `Rz(-pi/2)`
with no translation; the contact pads lie near TCP Z=0. The benchmark's policy
and runtime still use the same TCP. Other hand calibrations come from their
actual asset and embodiment definitions.

Collision geometry uses the complete declared hand/finger mesh surfaces at a
fixed open state. Candidate contact widths do not move the fingers beyond that
physical command. All mesh vertices and deterministic triangle-surface samples
are checked in bounded candidate/point blocks. This finite surface check does
not certify continuous mesh intersection, closing contact, arm/environment
collision, swept paths or physical grasp success.

| Model ID | Minimum contact opening (m) | Maximum contact opening (m) |
| --- | ---: | ---: |
| `dh_pgi_140_80` | 0.005 | 0.100 |
| `franka_panda_hand` | 0.001 | 0.080 |
| `cobotmagic_v100_gripper` | 0.001 | 0.100 |
| `tianji_marvin_gripper` | 0.001 | 0.095 |
| `pika_gripper` | 0.001 | 0.094 |

These are contact-pair eligibility bounds. The actual URDF/open-state geometry
owns collision checking.

## Explicit geometry and opening views

`pg_grasp.opening.OpeningEnvelopeGraspPoseGenerator` wraps an existing service
and requires the complete object mesh to fit the opening after ordinary
ranking. `pg_grasp.constraints.ConstrainedGraspPoseGenerator` additionally
applies an immutable geometry-digest-bound region or release-plane declaration.
Both retain the delegate's order and infinite-cost failure padding. They are
explicit alternatives and do not change the ordinary generator's defaults.
`NominalHandEnvelope` holds caller-declared heuristic dimensions, independently
of actual hand geometry and physical release evidence.

`pg_grasp.preshape` uses an explicit captured whole-hand sweep and table height
for the original bounded handle candidate screening and cross-axis fallback.
`pg_grasp.proposals.unqualified_center_proposals` retains prepared contact pairs,
direction draws, NMS and ranking, deferring final-TCP/command qualification to
the caller. Required ground filtering is rejected by this explicit proposal
path rather than bypassed. These numerical entries import without Lab, Task
Engine or a target-decomposition backend; the `pg_grasp` facade loads concrete backends
only when requested.

## Explicit contact refinement

The ordinary generator continues to check its fixed pre-grasp collision geometry.
`get_dual_arm_grasp_proposals()` is an explicit alternative for callers that own
a later qualification stage: it returns angle/NMS/ranking-qualified proposals,
without target/ground collision or closing-contact qualification.
`CoordinatedGraspSampler` composes these proposals with
`HandContactChecker.refine()`, preserving candidate order and population bounds.
Its left/right refiners share one target-surface query per mesh identity/version,
while retaining their own geometry and diagnostics. Model geometry sampling and
runtime ownership remain with Lab.

Paired consumers compare `paired_query_key` before reusing one query for both
endpoints. The ordinary generator fingerprints numerical geometry, TCP mapping
and policies. Custom services default to instance ownership; independently
calibrated hand facades can share one explicit paired provider.

An explicit proposal `role="left"` or `role="right"` returns that side only.
Both sides consume their original eligibility-dependent direction draws, keeping
the chosen population and final Torch RNG unchanged; unrequested pose building,
NMS and ranking are skipped. Omission retains the ordinary two-sided API.
Raw and validated backends share read-only mesh/antipodal buffers while retaining
separate collision state, including under the first-query refresh policy.

Changing either mesh tensor retires its previous version's cached queries,
refiners and backends, including after storage/shape changes. Distinct tensor
pairs remain cached until `clear_cache()` on the sampler or
`AntipodalGraspPoseGenerator`. Hosts
should clear between unrelated asset cohorts. Lab's paired provider exposes the
same cleanup without recapturing hand geometry; changing model calibration or
commands still requires rebuilding the provider.

Fixed-opening and closing-stroke geometry share URDF mesh/box decoding and
collision-origin handling. Their barycentric and subdivision sampling policies
remain separate, preserving their existing samples and provenance.

## Versioned geometry sources

The source archives are the official assets selected by
the asset registry and `extensions/src/embodichain/extensions/robots/`, pinned here to dataset revision
`48317bd8733182f36d306cc2a7a60ae5e47ed2c9`. Their MD5 checksums were verified
against the download registry. These presets
describe those simulation assets; the CobotMagic V70 variant needs its own ID.

### Franka Panda hand

Source: [FrankaV4.zip](https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/48317bd8733182f36d306cc2a7a60ae5e47ed2c9/robot_assets/FrankaV4.zip).
Archive MD5: `0c613d884798e8b084604381641cc8e1`.

URDF: `Panda/PandaWithHand.urdf`, SHA-256
`a4a2d3265dadd69c4c7d8ed9238ae44494c217db6f66f586fcc40e8754ce2315`.
The packaged Panda model names its hand links `fr3_*` and selects the white
Franka Hand meshes. Both finger joints declare 0–0.04 m travel, giving the
nominal 0.08 m full opening. The finger joints open along hand-frame Y and
approach along hand-frame Z. Their mesh origins and offsets are retained in
the collision template.

Collision meshes under `Panda/meshes/robot_ee/franka_hand_white/collision/`:

| File | Measured extent (m) | SHA-256 |
| --- | --- | --- |
| `finger.stl` | X: 0.021002460, Y: 0.026429254, Z: 0.053766549 | `f36550380d0208f35279b2514db133bfdde5b9242ec35e8ed7970d1ffe985501` |
| `hand.stl` | Z: 0.091886953 | `94493e94f30fe940f2c8ca2f155c3bbe67bbff406d3edf5e261670d2f0f6e2ed` |

### CobotMagic V100 gripper

Source: [CobotMagicArmV4.zip](https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/48317bd8733182f36d306cc2a7a60ae5e47ed2c9/robot_assets/CobotMagicArmV4.zip).
Archive MD5: `8cc54c240c2f26e84e22250c8364b0ec`.

URDF: `CobotMagicWithGripperV100.urdf`, SHA-256
`4340728998d271c3fbc677016baeac1bea014888e1c08fe40e6969b27b61dee6`.
Both finger joints declare 0–0.05 m travel, giving the 0.10 m full opening.
Their joint origins rotate the finger meshes by a quarter turn about X;
mesh Z becomes the opening axis and mesh Y becomes the approach axis.
The collision template preserves those joint transforms and the full palm
geometry. The archive's `../Collision` references require an explicit mapping
to its packaged `Collision/` directory.

Collision meshes under `Collision/`:

| File | Measured extent (m) | SHA-256 |
| --- | --- | --- |
| `link7_acd.obj` | X: 0.055600829, Y: 0.076499882, Z: 0.024499951 | `333fc9cbbcfffe3703d446d452c31f1da391169ac1e3ec0b635c3853affa8525` |
| `link8_acd.obj` | Same rounded extents as `link7_acd.obj` | `7f4aa3068769b89119bbcb6668eb546909f83abeae17e64e3e427956fd1547bf` |
| `gripper_base_v100_acd.obj` | Z: 0.073242376 | `f048466991e252651527e54ac55df064dd8bad79cc523f27c4dd54d156a08218` |

### Tianji Marvin gripper

Source: [TianjiMarvin.zip](https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/48317bd8733182f36d306cc2a7a60ae5e47ed2c9/robot_assets/TianjiMarvin.zip).
Archive MD5: `af91dbcc352fae3469a3190d0c6e1756`.

URDF: `robot_with_ee_acd.urdf`, SHA-256
`691a5f5a08d3335a1e1a50487b0f886f17eb30da4ea7703bf320a0bf9eac874f`.
The four finger joints span -0.05–0 m; on each hand finger 2 mimics finger 1.
Position zero opens the hand and -0.05 m closes it, so the embodiment's command
presets use `[0.0, 0.0]` and `[-0.05, -0.05]` respectively. The bare
`robot_acd.urdf` variant has no gripper preset.

Transform each collision mesh by its URDF joint-origin rotation and translation
into the corresponding `*_hand_base_link` frame. Base-frame X is the opening
axis, Z is the approach axis, and Y is the finger-width axis. The maximum
extent across all four fingers gives length 0.102398208 m, width 0.042925822 m
and thickness 0.033736937 m. The larger palm depth is 0.081209033 m. These are
descriptive asset measurements; the checker uses the transformed mesh surfaces.

The 0.10 m total joint travel is not the open gap: at zero position, the
opposing finger meshes' inner X bounds are 0.095514838 m apart on the left
hand and 0.095523180 m on the right. The preset takes the smaller gap and
rounds downward to 0.095 m rather than using the nominal travel. The gripper
collision template retains the source mesh offsets and joint-axis tilts for the
selected side.

Collision meshes under `Collision/`:

| File | SHA-256 |
| --- | --- |
| `left_hand_base_link_auto_convex.obj` | `7da437d15d0ff48bbc2de3bc6130dbf883cef9662495174dbade3b1344aaf75d` |
| `right_hand_base_link_auto_convex.obj` | `24d69d0ac945323ad4114eccf24f4c99db7e69dba9b59aeaa5ef2bbc35c43920` |
| `left_hand_finger_1_link_auto_convex.obj` | `1baa6e94c0598ca3f9c210928c44b9275767ad792f4078f7b26efef045da14fe` |
| `left_hand_finger_2_link_auto_convex.obj` | `e52c9365e6c67a0a99857364b11e64bbe65b2ed23861bb1e2fea956ccc12d25d` |
| `right_hand_finger_1_link_auto_convex.obj` | `c28eb3fc1ce437c73413999a4d492787e2d98ace879e21672fa3ae052f90bcde` |
| `right_hand_finger_2_link_auto_convex.obj` | `7925becf7dd7de15aab37f0d611eb81c89b2465ee8d6ee8dcdf202f16e788fb2` |

### PikaGripper

Source: `PikaGripper/PikaGripper.urdf`, registered by `embodichain.extensions.robots.agilex.pika.assets.PikaGripper`.
Archive MD5: `8a9d0779e7dbfa7bf5d4713175df014e`; URDF SHA-256:
`cb99efefd74f26011c56d5afcf13839c13a5374160fecb02ac02ba9fa172d952`.

The asset includes its adapter. Native gripper-base X approaches, Y opens,
and Z is the finger-width axis. The Pika TCP aligns these with grasp Z, X,
and Y respectively. Source finger bounds give approach extent 0.11214 m,
width 0.03811 m and thickness 0.05700 m. Palm approach extent is 0.08480 m.
The full open gap measured from opposing inner mesh bounds at q=0.05 m is about
0.09404 m; the preset
rounds down to 0.094 m. Joint zero closes the jaws, and finger 2 mimics finger 1.
These are simulation mesh dimensions, not hardware specifications.

| Collision mesh | SHA-256 |
| --- | --- |
| `gripper_base_link.STL` | `ac4593d07d4d95436bb125e76df22332414c24f287ff3de0b35c3336cdfca5e6` |
| `gripper_left_link.STL` | `16de0af984683c4286bf826557c1ea3c40380c64f890969cde5c880726c7474b` |
| `gripper_right_link.STL` | `0a10906fa2ed940db0de90b0f171db3cc550c8cfd56b83bebd33b9a8955e0b66` |


## Robotiq 2F-85

The `robotiq_2f85` aperture model uses a 1 mm planning cutoff and 85 mm maximum
opening. Full open-hand collision geometry is read from `Robotiq_V2.zip`
(MD5 `9bcbf92946b200c903938d59323e7b2c`), including all linkage meshes and the
authored box-shaped rubber pads. It does not fit scalar envelopes to meshes.
The nominal root-to-TCP is Z=0.15 m, native Y opens, and canonical X opens;
`root_from_tcp` can explicitly supply another calibrated runtime TCP without
moving the physical surface points. Actual closing/contact behavior remains
the execution host's responsibility.

`box_region.project_box_side_grasp()` projects input anchors onto declared
opposed box-Y faces and chooses the nearest jaw-symmetric orientation. It does
not establish physical grasp success or read a hidden reference trajectory.

## Dexterous hands

Use `embodichain.toolkits.graspkit.dex_grasp.DexterousGraspPoseGenerator` with
an explicit URDF and `DexterousHandCfg`. Explicit preshapes give starting
positions, signed stroke and optional palm offsets. For automatic preshapes
specify a bounded, non-closing `sample_joint`, a `sample_count` and the signed
strokes. Moving joints start at their open limits. FK rejects self-collisions
and can estimate a second alignment from opposing finger pads. Revo1 samples
eight thumb-base angles by default. Set `side_axis` and
`include_top_down=True` to split the proposal budget across side and top
approaches. Pass world directions shaped `(B, K, 3)` or `(1, K, 3)` to try
each direction on the same pair instead. Set `approach_direction_samples` and
`approach_deviation_angle` (radians) to pivot the palm around the pair axis.
Use `pregrasp_clearance_m` for an open-hand gap throughout the approach.
The solver expands mimic joints and checks the original collision
surfaces. An empty `required_tip_groups` requires all tips. Otherwise one
tip per group must reach the target. Unreached fingers remain open. Candidate IDs bind the TCP,
contact posture and contact witnesses through ranking and deduplication.

Use `object_from_tcp` and the same row's pregrasp, contact and preloaded
commands for physical testing. The [Revo1 tutorial](../../../scripts/tutorials/grasp/dexterous_grasp_generator.py)
runs the complete lift, disturbance and hold trial. The
[usage guide](../../../docs/source/tutorial/dexterous_grasp_generator.rst)
covers calibration, output frames, replay and failure diagnostics.
