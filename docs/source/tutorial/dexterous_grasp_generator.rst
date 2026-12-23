Dexterous grasp generation with Revo1
======================================

Use a mesh and the right BrainCo Revo1 URDF to generate paired hand poses
and finger joint positions. The geometric search runs without a physics
scene. The tutorial then mounts the independent hand on a translation stage
and tests the retained candidates with a dynamic object. The test covers retention
by the hand. A mounted arm still needs an approach path and reachable IK.

Run the tutorial
----------------

Install the core package with the ``dex-grasp`` dependencies and the official
robot presets from the same checkout. Run these commands at the project root.

.. code-block:: bash

   python -m pip install -e '.[dex-grasp]' -e ./extensions
   python -m scripts.tutorials.grasp.dexterous_grasp_generator \
       --object cylinder --count 96 --seed 19 \
       --out outputs/revo1/cylinder

The validator, gallery and Revo1 arm examples use Newton with DexUni on
CUDA by default. Pass ``--physics default`` to the generator, gallery or
Atomic Skill launcher to select PhysX. When reusing a validation archive,
check ``simulation.physics`` in ``trials.json`` and select the same backend.

The script locates the right hand through the BrainCo preset. Use
``--urdf PATH`` for a local copy of the same hand with its collision assets.
The built-in cylinder is 44 mm in diameter and 140 mm tall. Choose
``--object box`` for a 40 × 35 × 140 mm box or ``--object cube`` for a cube
with 44 mm edges. Pass ``--mesh PATH`` for a local file or registered
asset. Use a closed, outward-oriented mesh in metres with Z up. Orient it
as it should rest on the table. Coincident vertices along UV or normal
seams are merged for collision queries. The default preset samples side
and top grasps with antipodal spans of 30–55 mm.

For example, generate a cube and run the full validation and arm sequence.

.. code-block:: bash

   python -m scripts.tutorials.grasp.dexterous_grasp_generator \
       --headless --object cube --open-preshapes 8 --count 96 --seed 19 \
       --num-envs 144 --out outputs/revo1/cube
   embodichain run-example sim/atomic_skill --skill place --gripper revo1 \
       --grasps outputs/revo1/cube/validated.npz --headless --renderer no-render

A mesh balanced on an edge or a vertex may roll before the hand arrives.
The validator waits up to five simulated seconds for every arena to settle.
If that times out, ``--geometry-only`` still lets you inspect the proposed
poses and postures. They remain unverified.

After validation, open the local Viser address printed by the script. Select
a candidate frame or ID. **Geometry** displays the corresponding pregrasp
and contact hand via **Finger curl (%)**. Inspect the contact points and
inward normals or hide the hand to see the object surface. **Measured**
shows the recorded hand and object motion. Use **Play** or **Physics step**
to inspect a drop or the final hold. The joint display includes the four
mimic joints.

Run without a browser, then inspect the same trials later.

.. code-block:: bash

   python -m scripts.tutorials.grasp.dexterous_grasp_generator \
       --headless --object box --num-envs 8 --out outputs/revo1/box
   python -m scripts.tutorials.grasp.dexterous_grasp_generator \
       --replay outputs/revo1/box

To count distinct pose and joint combinations without starting physics
or a browser, use a separate output directory for the geometry search.

.. code-block:: bash

   python -m scripts.tutorials.grasp.dexterous_grasp_generator \
       --object cylinder --count 96 --seed 19 --geometry-only --headless \
       --out outputs/revo1/cylinder_geometry

Read the ``retained`` count after geometric checks and deduplication.
Each row pairs one palm pose with its own finger commands. The count
depends on the mesh, proposal budget and seed. These rows are unverified.

.. code-block:: python

   import numpy as np

   with np.load("outputs/revo1/cylinder_geometry/candidates.npz") as data:
       print(len(data["candidate_ids"]), data["joint_names"])
       for cid, palm, contact, target in zip(
           data["candidate_ids"], data["object_from_palm"],
           data["contact_qpos"], data["target_qpos"], strict=True,
       ):
           print(cid, palm, contact, target)

Sample several approaches per point pair
-----------------------------------------

The tutorial draws 96 point-pair and preshape combinations by default.
It divides these draws between side and top approaches. For each draw,
it rotates the entire calibrated hand about the line through the two
points. The anchor stays at the midpoint. All rotations share the same
open posture and hand calibration. Each rotation gets its own collision
checks and finger closure.

By default, ``--approach-samples 3 --approach-angle-deg 30`` tries
−30°, 0° and +30° around each nominal approach. One sample uses the
nominal direction. A half-width of 180° samples a full turn without
repeating the endpoint. To specify directions into the grasp in world
coordinates, repeat ``--approach-direction X Y Z``. This replaces the
side/top split. Each draw tries every requested direction projected
perpendicular to the pair axis. Parallel directions are skipped and
coincident rotations are merged.

.. code-block:: bash

   python -m scripts.tutorials.grasp.dexterous_grasp_generator \
       --object cylinder --geometry-only --headless --count 96 --seed 19 \
       --approach-direction 0 1 0 --approach-direction 0 0 -1 \
       --approach-direction 1 0 0 --approach-samples 1 \
       --out outputs/revo1/directions

The open hand must stay more than ``--pregrasp-clearance`` metres
(default 0.002) from the object along the entire 8 cm approach, including
the pose where closure starts. This margin ends when the fingers begin
to close. If the solver cannot certify the whole path within its step
budget, it rejects the row and records ``approach_budget`` in the diagnostics.
The solver also checks self-collision, table clearance and
required fingertip contacts. The ``geometric`` count precedes joint and
pose deduplication. ``--max-candidates`` caps the remaining rows in cost
order. The default retains all distinct rows with ``--geometry-only`` and
at most 32 with physics. ``--num-envs`` controls parallelism within that
limit. Only retained rows enter the validator.

Generate paired poses and postures
-----------------------------------

.. code-block:: python

   import numpy as np
   import torch
   import trimesh
   from embodichain.extensions.robots.brainco.revo1 import BrainCoRevo1Cfg
   from embodichain.extensions.robots.brainco.revo1.grasp import revo1_right_hand_cfg
   from embodichain.toolkits.graspkit.dex_grasp import (
       DexterousGraspPoseGenerator,
       DexterousGraspPoseGeneratorCfg,
   )

   mesh = trimesh.creation.cylinder(radius=0.022, height=0.14, sections=32)
   hand = revo1_right_hand_cfg(open_preshapes=8)
   urdf = BrainCoRevo1Cfg.from_dict({"side": "right"}).fpath
   generator = DexterousGraspPoseGenerator(
       hand_urdf=urdf,
       hand_cfg=hand,
       algorithm_cfg=DexterousGraspPoseGeneratorCfg(
           seed=19, proposal_count=96, max_candidates=32,
           approach_direction_samples=3, approach_deviation_angle=np.pi / 6,
           pregrasp_clearance_m=0.002,
           side_axis=(0., 0., 1.), include_top_down=True,
           approach_tolerance_deg=180.,
           center_radius_m=0.018, approach_distance_m=0.08,
           support_plane=(0., 0., 1., -float(mesh.bounds[0, 2]) - 0.002),
       ),
   )
   rows = generator.get_grasp_candidates(
       mesh_vertices=np.asarray(mesh.vertices),
       mesh_triangles=np.asarray(mesh.faces),
       obj_poses=torch.eye(4)[None],
       approach_direction=torch.tensor([0., 1., 0.]),
       obj_longest_axis=torch.tensor([0., 0., 1.]),
       is_positive_part=True,
   )[0]
   if len(rows.qpos):
       print(rows.object_from_tcp[0], dict(zip(rows.joint_names, rows.qpos[0])))
       print(rows.contact_points[0, rows.contact_mask[0]])
   targets = generator.preload_targets(rows, ratio=0.1)

Each entry in the returned list corresponds to one world-from-object input
transform. The candidate dimension can be empty. Results are double-precision
tensors on the object pose device. The CPU search caches the last mesh and
the prepared hand. In the example, the world and object frames coincide.
The tutorial samples the upper half of the mesh within 18 mm of the
bounds center. The side and top samplers each get half the proposal budget.
Both cycle through the same resolved templates before joint ranking and
deduplication. The generator checks an 8 cm approach and reserves 2 mm above
the table at the mesh minimum for settling.

The library defaults to a single roll and zero extra object clearance.
With ``approach_direction`` of shape ``(3,)`` or ``(B, 3)``, the configured
side/top settings apply. Pass ``(1, K, 3)`` to share K explicit directions
across objects, or ``(B, K, 3)`` for separate sets. For one object with
K > 1, ``(K, 3)`` also works.

* ``pair_id`` indexes the pairs returned by ``prepare_mesh()``. The tutorial
  stores those two seed points in ``sampled_pair``. The actual contact
  points follow from closing the fingers. ``approach_id`` indexes the
  requested direction (zero in automatic mode) and ``roll_rad`` gives
  the rotation about the axis from the first seed point to the second.
* ``preshape_id`` is the zero-based template index. The Boolean ``top_down``
  flags proposals from the top branch of the mixed sampler. The viewer
  shows the sampling mode, template and geometric contact count.
* ``poses`` contains world TCPs. Pass ``object_from_tcp`` directly to the
  validator after it settles the object. The runtime TCP transform is already
  applied. The independent Revo1 TCP coincides with the fixed palm.
* ``pregrasp_qpos`` and ``qpos`` contain the six active positions before
  closure and at first contact. ``qpos_full`` includes the four coupled
  joints in ``full_joint_names`` order. Angular units are radians.
* ``contact_points``, ``contact_hand_points``, ``contact_normals`` and
  ``contact_gaps`` describe corresponding object and hand witnesses in the
  object frame. Only use entries selected by ``contact_mask``.
* ``get_valid_grasp_poses()`` returns aligned world TCPs, contact qpos
  and costs for each object. ``get_best_grasp_poses()`` returns a success
  mask, best world TCPs and contact qpos. Use only successful rows.

Sample open hand postures
-------------------------

Use ``--open-preshapes N`` to request up to N distinct thumb angles (default
8). Generation runs once per hand, before reading the object point pairs.

#. The signed closing stroke determines the open limit of each moving joint.
   The URDF mimic constraints tighten these limits. On Revo1 the four finger
   flexion joints and thumb flexion start at zero. The independent thumb
   base rotation is ``RIGHT_HAND_THUMB2``, the second actuator in command order.
#. Evaluate at least 181 evenly spaced rotations across that joint's limits.
   FK and link collision checks remove overlapping postures. Select N evenly
   spaced indices from the valid samples, or all of them if fewer remain.
   A single sample uses the middle valid index. The thumb base remains
   fixed during closure and preload.
#. Each posture uses the calibrated palm contact frame. With one opposing
   tip group containing a single tip, a second group and calibrated pad
   normals, the generator also estimates a fingertip frame. It traces the
   closure with FK and selects an opposed pad span near the midpoint of the
   hand's span range. This alignment shares the same joint positions. The
   geometry solver still searches for actual contact on each mesh.

Inspect ``generator.preshapes[rows.preshape_id[i].item()]`` to recover a
candidate's starting joint values and alignment. For Revo1 eight angles
usually give sixteen alignments. Allow at least twice as many proposals
as alignments to visit each one in both branches when pairs are available.

Adapt the hand
--------------

Build a :class:`~embodichain.toolkits.graspkit.dex_grasp.DexterousHandCfg`
with a fixed URDF palm root, named active joints and the palm-local TCP and
contact frames. The contact frame origin locates the midpoint of an antipodal
pair. X spans opposing surfaces and Z points in the approach direction.
For side sampling set ``side_axis`` in the object frame. Enable
``include_top_down`` to also project its negative onto the plane perpendicular
to each pair. The top branch skips pairs more than 45 degrees from horizontal
relative to this axis. The supplied world approach direction ranks the side
branch. Without a side axis, the sampler projects the world approach direction
perpendicular to each pair.

Give each ``DexterousPreshapeCfg`` a signed ``closing_direction`` for all
active joints. The stroke equals direction times group travel. For automatic
sampling, set ``sample_joint`` to a bounded zero-stroke coordinate and
``sample_count`` to the desired number of values. Supply only the remaining
zero-stroke coordinates in ``pregrasp_qpos``, using an empty dict if none
remain. The hand must specify which joint controls opposition.

For an explicit posture leave ``sample_joint`` unset, give every active
joint a pregrasp value and optionally set ``jitter``, ``offset_m`` and
``rotation_rad`` to adjust its joints, midpoint and palm angles.

Use separate ``DexterousFingerCfg`` groups for
independently moving fingers. Include all moving collision links and identify
the tip and its local pad region. The first obstruction stops a shared drive. A non-tip
obstruction that prevents tip contact rejects the proposal.

The default empty ``required_tip_groups`` requires every fingertip to make
contact. For Revo1 the preset requires the thumb tip and at least one of
the other four tips. A finger that exhausts its stroke without touching stays
at its pregrasp position with zero preload. Its links still participate in
approach, clearance and self-collision checks. The separate ``contact_groups``
setting governs physical validation.

The solver keeps existing convex components. For a nonconvex collision mesh
it decomposes the concave portion into ``hull_count`` pieces, four by default.
It expands URDF mimic relations before FK and checks the full joint limits.
Each group advances according to its clearance and an upper bound on point
speed. Contact is a positive gap at most 1 µm by default. The final check
uses the original collision triangles. Sphere and cylinder primitives are
tessellated. Self and support checks use a finite set of closing postures.
Set ``approach_distance_m`` to check a straight pregrasp approach and
``support_plane`` to check a world-space plane. Assembly-specific self
collision exclusions do not affect object contacts.

The registered Revo1 hand has one convex collision mesh per physical
link. The palm and distal thumb hulls overlap at the thumb pivot across
the opposition range. The preset excludes this pair from self-collision
checks only. After changing the hand model, regenerate the grasp archive.
The mounted example checks the hand URDF against the validation record.

Use ``additional_contacts`` to record simultaneous contact with other
links, such as the palm. The ``--mu`` option sets the friction of the hand
and object during simulation. It does not affect geometric sampling.

Read the physical results
-------------------------

The tutorial constructs :meth:`~embodichain.lab.sim.affordance.grasp.grasp_validation.GraspValidator.for_dexterous_hand`
and submits each batch to ``validate_joint_targets()``. Each arena
approaches from 8 cm away, closes through the contact posture, and maintains
a preloaded command. The preload scales each group's signed stroke by
``--preload-ratio`` and its preset scale, up to the remaining travel.
The Revo1 example applies preload mainly to the thumb and index finger.
These settings are example simulation parameters.

Each trial lifts 10 cm, moves 3 cm out and back along world X and Y,
and holds for three seconds. At lift completion and throughout disturbance
and hold, the object needs at least 2 cm of clearance, no support contact
and continued hand contact. Both opposing groups must touch at the end of
each retention window. The Revo1 groups are the thumb and the other four
fingers. Contact can transfer from a fingertip to another link of its group.
Palm contact is recorded separately. Any hand contact with the table
during the trial disqualifies that candidate. Check ``hand_support_stage``
for the first such phase. Early hand contact with the object and relative
slip within each window are diagnostics. A passing grasp may still shift
relative to the hand.

* ``candidates.npz`` stores all retained poses, paired hand states, contact
  geometry and recorded trajectories indexed by candidate ID.
* ``trials.json`` records the hand settings, physical parameters, individual
  stage results, failure stage and measured endpoints. Inspect
  ``approach_contact`` if the application requires a contact-free approach.
* ``validated.npz`` contains only fully observed trials that passed lift,
  disturbance and hold. It preserves ``contact_qpos`` and the tested
  ``target_qpos`` alongside the measured final hand state. Failed and
  incomplete trials are excluded. Geometry-only runs omit this file.

.. code-block:: python

   with np.load("outputs/revo1/cylinder/validated.npz", allow_pickle=False) as data:
       for key, pose, command, measured in zip(
           data["candidate_ids"], data["object_from_tcp"],
           data["target_qpos"], data["measured_qpos"], strict=True,
       ):
           print(key, pose, command, measured)

See ``scripts/tutorials/grasp/dexterous_grasp_generator.py`` for the full
batching, replay and export workflow.

.. _revo1-cylinder-pickup:

Pick up a validated mesh with a UR10
------------------------------------

The Atomic Skill example samples multiple object-relative palm poses and
their joint targets before constructing the UR10 scene. Run it from the same
checkout with the right Revo1 hand and DexUni on CUDA. Select
``--robot ur5`` to use a UR5 with the same palm mount and motion settings.

.. code-block:: bash

   embodichain run-example sim/atomic_skill --skill pickup --gripper revo1
   embodichain run-example sim/atomic_skill --skill place --gripper revo1 \
       --object cube --grasp-count 96 --seed 19 --headless --renderer no-render

Choose ``--object cylinder`` (default), ``--object box``, ``--object cube`` or
``--mesh PATH``. Each run uses a fresh
``grasps-*`` directory under the output directory. The example starts the
same headless sampler and validator in a separate process to release the
validation world before creating the arm. Use ``--grasp-count`` for the
base draw count (called ``--count`` in the sampler). The same direction,
roll, clearance and candidate limit options apply. By default the validator
tests at most 32 rows in parallel. The arm uses one environment.

Only complete trials that passed lift, disturbance and hold without hand
contact with the table are eligible. The first passing row in cost order
supplies the palm pose, all three joint commands and the measured held pose.
An explicit ``--candidate-id`` must be in the passing set. An empty set or
invalid selection stops before PickUp and records a failure in ``result.json``.
No built-in pose is substituted. An eligible grasp can still fail on the arm.

On UR10 with Newton, Revo1 ``pickup`` uses the same physics settings for
all built-in objects, custom ``--mesh`` inputs and validated ``--grasps``
archives. The mounted hand uses damping 0.18 and armature 0.003 for the
six active finger joints.
The four passive PIP followers have armature 0.0003 and remain undriven.
VBD keeps contact history with ``rigid_contact_stick_freeze_translation_eps``
set to zero. These settings apply only to the mounted pickup. The hand-only
validator, ``place``, UR5 and PhysX retain their existing settings.

``pickup`` attempts a lift and a 1.2 second hold. ``place`` adds transport,
release, withdrawal and a 1.2 second settling check. Use
``--headless --renderer no-render`` for unattended runs.

The Python shortcut defaults to headless ``place``. Use ``--window`` to watch
the UR10 in the native viewer with real-time pacing. The window opens after
hand validation and arm planning. The first command attempts a lift
and hold. The second also attempts transport and placement.

.. code-block:: bash

   python scripts/tutorials/grasp/revo1_pick_place.py --window --skill pickup \
       --object cylinder --seed 19 --out outputs/revo1/cylinder_pickup
   python scripts/tutorials/grasp/revo1_pick_place.py --window --skill place \
       --robot ur10 --object cylinder --seed 19 --grasp-count 96 \
       --approach-direction 0 1 0 --approach-direction 0 0 -1 \
       --approach-direction 1 0 0 --approach-samples 3 --max-candidates 8 \
       --out outputs/revo1/cylinder_place

Changing the sampling options can change the poses associated with
candidate IDs. Compare IDs only within a single run. If the hand passes
validation but the object stays on
the table, check ``robot_table`` and ``robot_object`` in the arm trajectory's
``contacts`` array using ``contact_names``. The hand-only scene does not
check clearance for the UR10 links.

To reuse a validation, supply ``--grasps`` alone as the source. Keep
``trials.json`` and ``candidates.npz`` alongside ``validated.npz``. The loader
checks the mesh, hand URDF, joint order, selected command values and
hold measurement against the recorded trial. A geometry preview lacks
the required evidence. The scene centers the mesh over the support and
computes the initial height from the mesh minimum.

.. code-block:: bash

   embodichain run-example sim/atomic_skill --skill pickup --gripper revo1 \
       --grasps outputs/revo1/cube/validated.npz

In ``examples/sim/atomic_skill/revo1.py``, ``GraspGoal`` identifies the
settled object. ``PickUpOptions.fixed_object_to_eef`` takes the selected
``object_from_tcp`` transform. The IK tool frame is the palm root.
``revo1_gripper.py`` maps the six active joints by name to the ``eef``
control part. The validation stage and mounted hand use the same constraints
for the four passive followers. DexUni uses a 1 ms mimic time constant and
unit damping ratio, with two-way coupling and contact history. PhysX uses
hard mimic coupling. The URDF defines
the multipliers and offsets. A compliant follower can bend differently
under load even when the active joint targets match exactly.

.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * - Command
     - Archive field
     - Use
   * - ``open``
     - ``pregrasp_qpos``
     - Approach with this posture and return to it on release.
   * - ``contact``
     - ``contact_qpos``
     - Reach the FK contact posture in 32 steps.
   * - ``grasp``
     - ``target_qpos``
     - Apply preload over eight steps and keep this target during transport.

The hand approaches from 8 cm away. At a 10 ms control period, ``PickUp``
closes over 40 steps, holds the final command for 20 steps and lifts 10 cm.
For ``place``, the target lies 12 cm along world +Y. The example uses
``measured_object_from_tcp`` from the same validated row to account for
how the object settled in the hand. Multiplying the desired object pose
at the support height by this transform gives the palm target at release.
The open-hand approach margin does not raise the placement target. After opening,
``MoveEndEffector`` withdraws the hand while clearing the table.

The example compiles all requested skills before playback. Adaptive
interpolation allocates samples to the moving segments. The simulator
receives joint targets at 100 Hz and advances 20 DexUni or four PhysX
substeps per command. It records live contact measurements throughout playback.
Add ``--save-video`` with a renderer to capture the motion at up to 50 fps.
Use ``--record-size 2560 1440`` to increase the default 640 × 480 capture
resolution. The recorder reduces the frame rate when needed to fit the
whole motion in its 2 GiB frame buffer.
The separate 1.2 second hold or settling check appears in the measurements.

Look in ``/tmp/atomic-skill/pickup`` or ``/tmp/atomic-skill/place``, or set
``--output-dir``. Alongside the standard example files, ``result.json``
reports the physical checks. A failed physical check does not stop playback
or change the process exit code. Read ``success`` in ``result.json`` or
``measured_task_success`` in ``expansion_manifest.json`` for the task outcome.
Invalid grasp inputs, planning errors and simulation errors still stop the run.
``trajectory.npz`` stores per-step poses,
joint measurements, commands and contacts. Check for opposing finger
contact during lift and a stable, supported object after release.
For ``place``, ``checks.release_endpoint`` measures table support and hand
separation when opening ends. ``checks.release`` measures both conditions
throughout the 1.2 second settling period after withdrawal.
For ``place`` runs that reach the opening phase, ``result.json`` also
reports ``pre_release``. Compare ``opposing_contact_frames`` and
``carry_frames`` and inspect ``unsupported_loss_frames`` for any samples
with neither hand nor table contact. Check ``complete_evidence`` first.
The last transport frame supplies the horizontal error, tilt, support
contact and signed gap between the lowest mesh vertex and the table.
These measurements exclude opening, withdrawal and settling.

A successful hand-only trial can still fail on the arm if the TCP is out
of reach or the robot touches the table.

.. _revo1-coffee-cup:

Compare palm poses on a coffee cup
----------------------------------

The gallery uses ``CoffeeCup/cup.obj`` at its original scale. Its body
is about 160 mm across, wider than the hand's default sampling range.
The gallery also searches thinner surfaces away from the center. Each
candidate has its own palm transform and finger commands. The same UR10
pickup policy executes every grasp.

.. raw:: html

   <video controls playsinline preload="none" style="width: 100%;"
          poster="../_static/atomic_actions/revo1/coffee-cup.jpg"
          aria-label="Four UR10 and Revo1 grasps on the rim of the coffee cup">
     <source src="../_static/atomic_actions/revo1/coffee-cup.mp4" type="video/mp4">
   </video>

The video compares four simulated pickups in real time, then shows each
one at 0.6× speed. The lift label is the vertical displacement of the
object frame at the end of the lift. All four passed the subsequent
1.2 second hold check in this run.

Run from the project root on a CUDA machine with the hybrid renderer.
The script records each pickup at 2560 × 1440 and opens the gallery.

.. code-block:: bash

   python scripts/tutorials/grasp/revo1_grasp_gallery.py --poses 4

Use ``--mesh PATH`` for another object. The gallery uses these same
sampler settings for all mesh inputs. To inspect the hand trials
separately, run the sampler directly.

.. code-block:: bash

   python -m scripts.tutorials.grasp.dexterous_grasp_generator \
       --mesh CoffeeCup/cup.obj --headless --seed 19 --surface-samples 4096 \
       --count 768 --min-span 0.005 --allow-off-center --approach-samples 12 \
       --approach-angle-deg 180 --max-candidates 128 --num-envs 64 \
       --out outputs/revo1/cup

``--surface-samples`` controls the number of initial rays (default 1024).
``--min-span`` lowers the minimum pair separation to 5 mm here.
``--allow-off-center`` removes the 18 mm radius limit on pair midpoints.
The upper-half filter and collision checks still apply. This example
samples a full turn about each pair and validates up to 128 distinct
rows. The ordered set that passes physics can vary between runs.

Compare pickup videos across objects
------------------------------------

Use ``--objects`` to select built-in primitives with the standard sampler
settings. The gallery validates the hand once per object, then records a
separate UR10 pickup for each of the first passing rows in archive order.
Set ``--poses`` to limit the number of arm simulations per object (default 3).
Use ``--record-size WIDTH HEIGHT`` for a different recording resolution.

.. code-block:: bash

   python scripts/tutorials/grasp/revo1_grasp_gallery.py \
       --objects cylinder cube box --poses 3 --seed 19

The script opens a self-contained ``index.html`` in your browser. Copy just
this file to replay the videos offline. Select an object and a candidate ID
to inspect its lift height, palm transform and target joint angles. Use the
arrow buttons to move across objects or leave continuous playback on.
The pass indicator includes the hold check after the video ends. The
gallery shows missing recordings and failed pickups separately.

To reuse hand validations, including those from custom meshes, pass the
archives together. Keep the sibling evidence files mentioned above and use
descriptive parent directory names as the object labels. Add ``--no-open``
to print the page location without launching a browser.

.. code-block:: bash

   python scripts/tutorials/grasp/revo1_grasp_gallery.py --no-open \
       --grasps outputs/revo1/cylinder/validated.npz outputs/revo1/cube/validated.npz \
       --poses 2 --out outputs/revo1/gallery

Each invocation creates a fresh ``run-*`` directory. The numbered subdirectories
follow input order starting at ``00``. Each candidate directory holds the arm
run log, video and physical measurements when available.
