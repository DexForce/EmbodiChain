# Calibrating an independent multi-arm workcell

Run from the repository root with NumPy, SciPy, PyTorch and Pinocchio.
The camera command also uses OpenCV with `aruco.CharucoDetector`.
The offline commands process files and never send robot commands.

## Run the three-arm example

Use a fresh output directory. The [generator](../../../../scripts/tutorials/gym/fit_calibrated_arms.py)
writes a complete synthetic capture, a qualified profile, a report, a
checkpoint evaluation and a copy of this task. It needs the official UR3
and UR5 assets. It leaves the packaged configuration unchanged.

```bash
work=outputs/three-ur
python scripts/tutorials/gym/fit_calibrated_arms.py --output "$work"
python -m embodichain calibration select "$work/capture.json" --count 5
python -m embodichain calibration verify "$work"/versions/*/profile.json "$work/capture.json"
python -m embodichain run-task --gym-config "$work/task/task.yaml" \
  --headless --renderer no-render --seed 42 --max_episodes 2 \
  --record_trajectory --trajectory_save_dir "$work/recorded"
```

The generated example fits three free bases and three second-joint
offsets. It includes independent command traces and retains three
separate native joint namespaces. See [execution limits](README.md#limits-of-this-example)
before changing the task scene.

## Prepare your own measurements

Use a JSON document with schema `embodichain.calibration-capture/1`.
Use metres, radians, seconds and homogeneous matrices mapping local
column vectors to the parent. A frame has one unique string ID across
all partitions and one synchronized set of observations. Supply measured
encoders after settling. Keep separate stops independent across partitions.

| Field | Meaning |
|---|---|
| `hardware_id` | Stable workcell identifier. |
| `profile` | Nominal `embodichain.calibration/1` with `units: ["m","rad"]`, ordered arms and optional constraints. Remove the example's posterior before fitting. |
| `chains` | Map from logical arm ID to `urdf` and `tip`. Resolve relative URDFs from the capture directory. The base link must be fixed to the URDF root. Use scalar revolute or prismatic joints. |
| `noise` | Positive standard deviations `translation_m`, `rotation_rad` and optionally `pixel_px` (default 1). |
| `frames` | Each entry contains `id`, `split` and an `arms` map keyed by logical ID. |
| `limits` | Positive upper limits on held-out RMS errors. Include at least one per arm and every fitted camera's reprojection limit. |

An arm's `joint_names` selects the zeros to estimate. Its `zero` is the
initial correction, with physical position equal to encoder plus zero.
A scene binding or a legacy inline arm declaration can also specify
`"eef": {"id":"feed_jaw","part":"eef"}` for a separate hand endpoint on
the same robot. Its independent joints follow the arm's command columns.
They have zero correction and do not change the posterior dimension.
See the [calibrated pick example](../calibrated_pick/README.md).
Each frame's `encoder` must include **all** movable URDF joints by name.
A `tool` measurement is the independently observed arena-from-tip matrix.
A camera observation uses paired `points` (board-local XYZ) and
`pixels` (undistorted UV). Supply both modalities when available.
The acceptance keys are `arm/position_mm`, `arm/rotation_mrad`,
`arm/reprojection_px` and `first~second/position_mm` or
`first~second/rotation_mrad`. Pair order follows the profile and requires
synchronized tool observations.

### Geometry and observability

Use a common arena reference. The optional `to_world` maps the frame
containing the nominal bases into the arena. An omitted constraint allows
each base six degrees of freedom. Use disjoint groups under
`profile.constraints` according to what was measured.

| Installation | Configuration | Base coordinates |
|---|---|---|
| Reference base | `{"type":"anchored","arms":["ref"]}` | 0 |
| Known baseline length only | `{"type":"distance","arms":["a","b"],"meters":0.6}` | 11, including independent rotations |
| Rigid relative transforms | `{"type":"fixed","arms":["a","b","c"]}` | 6 shared |
| Uncertain baseline | Top-level `distances: [{"arms":["a","b"],"meters":0.6,"sigma_m":0.002}]` | No eliminated coordinates |

Initialize an exact distance group at its specified separation.
Anchor a reference when both the board and all bases would otherwise
float. Avoid a free first-joint zero that duplicates base rotation.
Use `chains.<arm>.link_offsets` entries such as
`{"link":"forearm","axis":[0,0,1]}` for a fitted displacement along
a unit local axis. The simulator keeps its own link dimensions.

### Acquisition and fitting

| Split | Use |
|---|---|
| `candidate` | Synchronized encoder poses for all arms. Only `eligible: true` poses enter deterministic maximin selection. Verify reachability and collision clearance before setting the flag. |
| `fit` | Joint least squares with whitened tool, projection and optional distance errors. Provide more independent captures than free parameters and vary orientation and range. |
| `workspace` | Optional task-representative encoder poses for SAEP. Defaults to the fit poses. |
| `holdout` | Independent validation of the fitted model and its projected simulator equivalent. Cover each fitted modality. |
| `check` | Repeatable drift checks. The fit stores IDs, arm sets and encoder targets if provided. |

For a wrist camera use `camera.uid`, `parent`, `mount_cv` (parent-from-optical)
and a 6 by 6 `cov_b` (zero if no independent residual is known).
Supply `board.pose` in arena coordinates. Set `board.estimate` to true
to fit it as a nuisance parameter. Use positive camera Z and pixel Y down.
The simulator converts the optical mount to its rendering convention once.

For image input put `image` in each observed arm row instead of corners.
Specify `width`, `height`, and optionally `intrinsics: [fx,fy,cx,cy]`
and OpenCV `distortion` on its chain. Add this board configuration under
`board.charuco` and adapt it to the printed board.

```json
{"squares":[7,5],"square_m":0.04,"marker_m":0.03,"dictionary":"DICT_4X4_50"}
```

If intrinsics are omitted, provide at least three independently tilted
fit views. The command estimates pinhole parameters and distortion from
fit views only. For daily checks reuse those camera parameters. The
subsequent geometry covariance is conditional on the supplied intrinsics.

```bash
python -m embodichain calibration corners images.json --output measured.json
python -m embodichain calibration fit measured.json --output versions
python -m embodichain calibration verify "versions/$digest/profile.json" check.json
```

Skip `corners` for already rectified points or tool-only surveys.
The report contains the cluster-robust Godambe covariance, the
workspace-weighted projection, the remaining error moments, held-out
RMS errors and empirical componentwise 95% predictive coverage including
measurement noise. Synchronized observations share one cluster.
Covariance order follows the profile's installation, zero and mount
slices, followed by link displacements in arm order and the optional board.
The posterior marginalizes the board and preserves cross-arm correlations.
Coverage is reported separately for the full and deployed models.
Add optional top-level `min_coverage_95` lower limits such as
`{"probe/tool":0.90,"probe/pixels":0.90}` to reject a version with
insufficient deployed coverage. Set the criteria before collecting the
holdout set. Each tool component uses its own noise scale.
Re-evaluate projection quality when the working range changes.

### Independent bench experiments

An optional top-level `drives` map takes one entry per measured arm.
Supply `joints`, `dt`, `max_delay` in samples, `rmse_limit` in joint units
and independent `fit` and `holdout` traces. Each trace has equally sized
`command` and `feedback` arrays ordered by time then joint. Start with a
held command. Feedback is sampled at the start of each interval.
The fit predicts the next reading from a delayed command and one stable
first-order response. Include measured `filtered` in both traces to fit
the prefilter and servo stages separately.

Use `contact` only for independent bench measurements after checking the
geometry and motion errors. Each experiment has `fit` and `holdout` row
arrays and an `rmse_limit_n` for held-out force predictions.

| Experiment | Columns in SI |
|---|---|
| `mass` | acceleration, signed force with constant tare |
| `friction` | positive normal load, opposing sliding force magnitude |
| `gripper` | positive compression, compression rate, normal force |

Results and violations are versioned with the fit. The session leaves
the native servo and contact parameters unchanged. Review these estimates
against the selected engine and avoid applying a measured plant response
twice.

## Import an existing RoboRAS layered Piper package

```bash
python -m embodichain calibration import-roboras PACKAGE binding.json --group G5 --output versions
```

Supply your own authorized package with `scene/assembly.json`,
`scene/calibration/runtime_model.json` and `config/dr_main5_config.json`.
A binding example for one source arm follows. Add a second row for the
other source side and replace the example names and alignment.

```json
{
  "hardware_id":"my-cell",
  "to_world":[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
  "arms":[{
    "side":"left","arm_id":"feed","robot_uid":"native_a","part":"arm",
    "camera_uid":"wrist_a",
    "links":["base_link","link1","link2","link3","link4","link5","link6"],
    "joint_names":["joint1","joint2","joint3","joint4","joint5","joint6"]
  }]
}
```

The importer composes the supplied alignment with `to_nominal`,
combines baseline and frozen zero corrections, and requires matching
candidate joint origins, axes, topology and camera parameters at binding.
Nonzero unsupported nonrigid compensation fails import. This path reads
only the three data files. Import success alone does not qualify hardware.
The public distributions have separate arm blocks. G3 uses
`joint_uniform`. Use `joint_gaussian` for G1, G2, G4, G5 and native fits.
Gamma scales geometric deviations while the independent camera residual
keeps its own covariance. Use the generic survey path for other robots.

## Deploy, verify and roll back

A published profile contains physical arm IDs, surveyed transforms, joint
names and uncertainty. Its digest is independent of scene names. Configure
the reset event in the physical component. This example uses a single arm
with a calibrated wrist camera and an independently controlled gripper.

~~~yaml
params:
  profile: {fpath: ./versions/<digest>/profile.json}
  binding:
    feed:
      robot_uid: native_a
      part: arm
      camera_uid: wrist
      eef: {id: feed_jaw, part: eef}
  entity_cfgs: [{uid: native_a}]
  distribution: calibrated
~~~

Paths are relative to the component. Bind every logical arm once and list
each distinct robot UID once. Omit the camera UID on arms without a
calibrated wrist camera. Legacy declarations can still carry inline routes.
When present, the CLI prints those defaults separately as `binding`.
In Python, call `profile.bind(mapping)` and pass the result as `binding`
to `CalibrationSession`. Binding a fitted or imported chain requires unit
body scale, matching geometry and matching camera intrinsics.

Use `calibrated` to reproduce the projected fit with zero residual noise.
`nominal` uses the declared baseline without the posterior shift, and
`off` retains the prepared asset geometry. For sampling, select the
profile's joint distribution. Motion planning uses physical joint limits.
Encoder limits subtract the current row's zero offsets from both endpoints.
Replay checks the profile digest and the scene binding separately. Keep
both the version and the exact binding used for recording.

The CLI publishes a separate directory containing `profile.json` and
`report.json`. Repeating identical output is safe. For rollback point
the component back to the previous qualified directory.
Exit status 1 signals acceptance violations and 2 signals invalid input.
For drift checks keep the hardware ID, chain definitions, camera
parameters and fixed pose IDs unchanged. The default per-axis encoder
tolerance is 0.001 in the joint's native SI unit, configurable at fit time
with `checkpoint_tolerance`. The original acceptance limits always apply.
Archive each check result with its measurement timestamp.
