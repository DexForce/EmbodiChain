Multi-arm calibration and domain randomization
==============================================

Start with the two independent robots in
``python -m scripts.tutorials.gym.calibrated_arms --device cpu``.
The tutorial uses a synthetic covariance and two separate instances of
one asset. The two control parts can also have different joint counts.
Use ``--distribution nominal`` for the unshifted baseline or
``--distribution off`` for the prepared asset geometry.

For an end-to-end example with a published profile, run these commands
from the repository root with a fresh output directory. The generator
fits three independent arms, checks the fit and writes the scene binding
into the generated environment component.

.. code-block:: bash

   work=outputs/three-arm-calibration
   python scripts/tutorials/gym/fit_calibrated_arms.py --output "$work"
   python -m embodichain calibration verify "$work"/versions/*/profile.json "$work/capture.json"
   python -m embodichain run-task --gym-config "$work/task/task.yaml" \
     --headless --renderer no-render --seed 42 --max_episodes 2

Environment configuration
-------------------------

In an embodiment component, put each physical robot declaration inside
``simulation.robots``. In a resolved Gym dictionary the corresponding
field is ``robot.robots``. Each entry is a normal robot declaration with
a unique UID. For a single fixed assembly, keep the existing single
robot configuration. Declare the calibration event in the physical
environment component.

The following two-arm example uses the tutorial asset with the native
UIDs ``west`` and ``east`` and the control part ``arm`` on each robot.
Save the JSON below as ``calibration/workcell.json`` relative to the
environment component. The keys under ``binding`` match the logical
``arm_id`` values. The UIDs match the robots listed in ``entity_cfgs``.

.. code-block:: yaml

   env:
     events:
       calibration:
         func: ApplyCalibratedRandomization
         mode: reset
         params:
           entity_cfgs: [{uid: west}, {uid: east}]
           profile: {fpath: ./calibration/workcell.json}
           binding:
             left: {robot_uid: west, part: arm}
             right: {robot_uid: east, part: arm}
           distribution: calibrated

The ``fit`` and ``import-roboras`` commands publish a portable
``profile.json``. Set ``profile.fpath`` to that file and provide one
binding per logical arm. Reuse the mapping printed by the CLI when the
input includes scene defaults. For wrist cameras add ``camera_uid`` to
the corresponding binding. For a separate gripper endpoint add
``eef: {id: left_eef, part: eef}`` to its parent binding. The native
parts must exist on that robot. Fitted and imported chains require a
matching URDF at unit scale.

A minimal portable profile without cameras or a posterior follows.

.. code-block:: json

   {
     "schema": "embodichain.calibration/1",
     "units": ["m", "rad"],
     "arms": [
       {"arm_id":"left","base_link":"arm_base",
        "base":[[1,0,0,0],[0,1,0,0.4],[0,0,1,0.8],[0,0,0,1]],
        "joint_names":["joint2"],"zero":[0.01]},
       {"arm_id":"right","base_link":"arm_base",
        "base":[[1,0,0,0],[0,1,0,-0.4],[0,0,1,0.8],[0,0,0,1]],
        "joint_names":["joint2"],"zero":[-0.015]}
     ]
   }

Use ``calibrated`` for the deterministic center, including the projected
shift of a qualified fit. ``nominal`` omits this shift. Both produce
the same geometry for the minimal profile above. To sample a Gaussian
posterior, supply ``posterior.kind`` as ``gaussian``, a 14-element
``shift`` and a symmetric 14-by-14 ``cov_theta`` for this layout, then
set ``distribution: joint_gaussian``. Use ``joint_uniform`` for a
Piper G3 import.

Legacy inline profiles with complete scene declarations still work.
An explicit ``binding`` replaces the entire inline mapping.

Frames and distributions
------------------------

The ordered ``arms`` list is authoritative. For each arm, allocate its
base block, one offset per named joint in order, then six parameters
if it has a wrist camera. Each six-vector uses a rotation vector in
radians followed by a direct translation in metres. The solver-frame
perturbation left-multiplies ``base``. Optional ``to_world`` maps that
frame into each local arena. The base link must be rigidly connected to
the root. Specify offsets in the asset's joint directions and include
only compensation missing from the asset.

A camera in the profile has a robot-local ``parent``, an optical-frame
installation ``mount_cv`` and a 6-by-6 ``cov_b``. Bind it to a unique
scene camera UID in the event.
The local mount is right-multiplied by the sampled wrist and camera
residual transforms before conversion to OpenGL axes. Residuals are
appended after all geometry blocks. Gamma scales only the random
geometry term. The geometry covariance can couple different arms.
Zero variance axes must have zero correlations. The remaining block
must be positive definite.

Optional ``constraints`` name disjoint groups using an ``arms`` list.

* Free arms each have six base parameters.
* ``{"type":"distance","arms":["left","right"],"meters":0.8}`` uses
  eleven parameters for the pair. The first six rotate the bases
  independently. The next three move their midpoint. The last two
  move the nominal unit direction in a local tangent basis.
* ``fixed`` applies one common six-vector to the listed nominal poses.
  ``anchored`` keeps those poses constant and has no base parameters.
  Shared roots must agree with the actual fixed installation.

Place each shared block at the first member encountered in profile
order. Supply a posterior fitted in that layout. Never trim a free
posterior to fit a constrained setup.

``CalibrationProfile.from_roboras(nominal, config)`` accepts the geometry
part of the public main5 G5 export. Supply a rigid, asset-aligned nominal
profile with the source side IDs, joint names J2 through J5 in order,
and camera mounts. The importer does not estimate alignments or model
posture-dependent flex, controller dynamics or timing.

Commands, metadata and replay
-----------------------------

The calibrated Gym joint view concatenates non-mimic columns for each
declared control part. Use absolute position commands or
``joint_position.absolute@1`` action terms with an arm ID as the part name.
A command adds the episode zero offset exactly once. Feedback subtracts
it. Access ``env.robots[uid]`` for native physical state. For physical
planner output use ``env.calibration.to_encoder(packed_physical)`` first.
Encoder limits subtract the sampled zero offset from each endpoint of the
current physical interval for that environment. Both direct execution
and Action Manager execution accept only absolute ``qpos`` commands.
The following snippets assume two environments with the calibration event.

.. code-block:: python

   obs, info = env.reset(seed=42)
   record = env.get_demo_episode_metadata(1)["calibration"]
   env.step(obs["robot", "qpos"].clone())
   env.reset(options={"reset_ids": [1], "calibration_replay": {1: record}})

Replay checks the physical profile digest and the scene binding separately.
Renaming a native robot keeps the profile version stable, but invalidates
the original replay binding. Restore other scene randomizers
and controller state separately for full task reproduction.

API
---

.. automodule:: embodichain.compute.calibration
   :members:

.. automodule:: embodichain.lab.calibration.profile
   :members:

.. automodule:: embodichain.lab.calibration.session
   :members:

.. automodule:: embodichain.lab.gym.envs.managers.randomization.calibrated
   :members:

Package imports
---------------

.. currentmodule:: embodichain.lab.calibration

.. autosummary::

   CalibrationProfile
   CalibrationSession

Use ``CalibrationProfile.load(path)`` for a versioned profile. In Python,
``profile.bind(mapping)`` validates the same logical-to-native mapping as
``params.binding``. Pass the result to ``CalibrationSession(sim, profile,
binding=binding)`` after preparing the simulation. Access the resolved
routes on ``session.binding.routes``.

Expert commands and replay
--------------------------

Physical joint plans use one tensor per robot or arm with dimensions
``[environment, time, joint]`` on a common control clock. Use
``layout="robot"`` with native robot UIDs and full DOFs, or
``layout="arm"`` with logical arm IDs and non-mimic control columns.
The conversion binds each command to the current calibration sample.

.. code-block:: python

   from embodichain.lab.gym.envs.types import ControllerAction

   env.reset(seed=42)
   positions = {
       uid: robot.get_qpos()[:, None, :].repeat(1, 3, 1)
       for uid, robot in env.robots.items()
   }
   commands = ControllerAction.from_calibrated_trajectory(
       env.calibration, positions, layout="robot"
   )
   for command in commands:
       env.step(command)

Use raw absolute encoder targets directly for policy execution. For expert
execution through absolute action terms enable
``expert_trajectory.use_action_manager``. The terms must have invertible
scales. A new sample on an active row requires rebuilding the plan.

With trajectory recording enabled, each row owns a calibration record in
``meta["demo_episodes"]`` and native states under ``states["robots", uid]``.
Use ``ReplayWrapper`` with a matching scene and a full reset. It restores the
recorded draws and validates the first physical frame. A single source row
can be replayed in several destination environments.

Task Program expert planning
----------------------------

Use each profile arm ID as the endpoint control part. The simulation adapter
selects the native solver for that arm, plans in physical coordinates and
subtracts the selected joint zeros when emitting the Gym controller action.
Do not convert those commands again. Recreate a bridge after any of its rows
resets, including a replay of the same draw. A ``calibrated_workcell``
validator rechecks the final command after merging rejected-row holds.
Gripper preset evaluation reads joint names from the bound native part.

The example in ``examples/sim/task_program/calibrated_arms`` combines one
serial transit and a parallel pair. The opt-in ``calibrated_empty_arena``
validator samples merged motion against fixed-base URDF collision geometry.
It supports fully controlled scalar joints without external obstacles or a
ground plane. Serial interpolation and continuous collision clearance are
outside the validator's scope.

Offline calibration commands
----------------------------

Use ``embodichain calibration --help`` for fitting, package import, pose
selection, corner extraction and checkpoint validation.

.. currentmodule:: embodichain.cli.calibration

.. autosummary::

   main

.. autofunction:: main

Estimation and workspace coverage
---------------------------------

Group synchronized residuals by capture before covariance estimation.
Project the marginal hardware errors in the task workspace.

.. currentmodule:: embodichain.compute.calibration.estimation

.. autosummary::

   pose_error
   linearize
   godambe_covariance
   project_equivalent
   select_poses

.. autofunction:: pose_error

.. autofunction:: linearize

.. autofunction:: godambe_covariance

.. autofunction:: project_equivalent

.. autofunction:: select_poses

Geometry kernels
----------------

Use rotation vectors followed by direct translation in SI units.
The covariance factor preserves deterministic directions.

.. currentmodule:: embodichain.compute.calibration.geometry

.. autosummary::

   factor_covariance
   pose_delta
   fixed_distance_bases

.. autofunction:: factor_covariance

.. autofunction:: pose_delta

.. autofunction:: fixed_distance_bases

Drive and contact experiments
-----------------------------

Use separate experiments and held-out measurements for dynamics.
These estimates do not modify simulator settings.

.. currentmodule:: embodichain.compute.calibration.identification

.. autosummary::

   identify_drive
   identify_contact

.. autofunction:: identify_drive

.. autofunction:: identify_contact

Camera measurements
-------------------

Convert wrist images to board coordinates and rectified pixels.
Cameras with unknown intrinsics use the training views only.

.. currentmodule:: embodichain.lab.calibration.corners

.. autosummary::

   extract_corners

.. autofunction:: extract_corners

Joint calibration and qualification
-----------------------------------

Fit one version across the named arms. A distance measurement with
uncertainty belongs in the capture. Exact fixture constraints belong
in the profile. Only eligible poses enter workspace selection.

.. currentmodule:: embodichain.lab.calibration.fit

.. autosummary::

   fit_calibration
   verify_calibration
   select_calibration_poses

.. autofunction:: fit_calibration

.. autofunction:: verify_calibration

.. autofunction:: select_calibration_poses

Layered Piper packages
----------------------

Map the source sides to explicit joints and links. Bind sensors at deployment.
The importer reads JSON and does not execute package code.

.. currentmodule:: embodichain.lab.calibration.roboras

.. autosummary::

   load_roboras_package

.. autofunction:: load_roboras_package

Version storage
---------------

Point the reset event's ``profile.fpath`` to the selected version's
``profile.json``. Store the scene binding with the deployment and retain
the adjacent report for reproducibility.

.. currentmodule:: embodichain.lab.calibration.versions

.. autosummary::

   save_version

.. autofunction:: save_version
