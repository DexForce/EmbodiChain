Dexterous grasp generation with Revo1
======================================

Use a mesh and the right BrainCo Revo1 URDF to generate paired hand poses
and finger joint positions. The geometric search runs without a physics
scene. The tutorial then mounts the independent hand on a translation stage
and tests each candidate with a dynamic object. The test covers retention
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

The script locates the right hand through the BrainCo preset. Use
``--urdf PATH`` for a local copy of the same hand with its collision assets.
The built-in cylinder is 44 mm in diameter and 140 mm tall. Choose
``--object box`` for a 40 × 35 × 140 mm box. Pass ``--mesh PATH`` for a
closed, outward-oriented mesh in metres with its long axis along Z. The
example preshape targets widths of 30–55 mm. Adapt it to other size ranges.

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

Use ``--geometry-only`` for a preview without physics. These rows are
unverified. Choose a separate output directory for this mode.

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
   hand = revo1_right_hand_cfg()
   urdf = BrainCoRevo1Cfg.from_dict({"side": "right"}).fpath
   generator = DexterousGraspPoseGenerator(
       hand_urdf=urdf,
       hand_cfg=hand,
       algorithm_cfg=DexterousGraspPoseGeneratorCfg(
           seed=19, proposal_count=96, max_candidates=96,
           side_axis=(0., 0., 1.), approach_tolerance_deg=180.,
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
The tutorial samples above the midpoint of the upright object and within
18 mm of its center. It checks an 8 cm approach and reserves 2 mm above
the table at the mesh minimum for settling.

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

Adapt the hand
--------------

Build a :class:`~embodichain.toolkits.graspkit.dex_grasp.DexterousHandCfg`
with a fixed URDF palm root, named active joints and the palm-local TCP and
contact frames. The contact frame origin locates the midpoint of an antipodal
pair. X spans opposing surfaces and Z points in the approach direction.
For side sampling set ``side_axis`` in the object frame. Other queries project
the world approach direction perpendicular to the contact pair.

Each ``DexterousPreshapeCfg`` maps every active joint to a pregrasp value
and signed closing direction. The stroke equals direction times group
travel. Zero holds a joint fixed, as for thumb opposition in this preset.
Use separate ``DexterousFingerCfg`` groups for independently moving fingers.
Include all moving collision links and identify the required tip and its
local pad region. The first obstruction stops a shared drive. A non-tip
obstruction that prevents tip contact rejects the proposal.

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

Pick up the cylinder with a UR5
--------------------------------

The Atomic Skill example includes the pose and finger commands for
validated cylinder grasp 57. You can run it directly with the right
Revo1 hand, a single environment and Default physics on CUDA.

.. code-block:: bash

   embodichain run-example sim/atomic_skill --skill pickup --gripper revo1
   embodichain run-example sim/atomic_skill --skill place --gripper revo1

``pickup`` lifts the cylinder and holds it for 1.2 seconds. ``place``
performs the full pick and place and observes the released cylinder for
1.2 seconds. Add ``--headless --renderer no-render`` to either command
to disable the viewer and rendering. From a source checkout,
``python -m scripts.tutorials.grasp.revo1_pick_place`` remains a shortcut
for the full task.

To try a grasp from your own cylinder validation, pass ``--grasps``.
The example uses the first successful row unless you specify the original
candidate ID. If your archive contains ID 57, run

.. code-block:: bash

   embodichain run-example sim/atomic_skill --skill pickup --gripper revo1 \
       --grasps outputs/revo1/cylinder/validated.npz --candidate-id 57

In ``examples/sim/atomic_skill/revo1.py``, ``GraspGoal`` identifies the
settled cylinder. ``PickUpOptions.fixed_object_to_eef`` takes the selected
``object_from_tcp`` transform. The IK tool frame is the palm root.
``revo1_gripper.py`` maps the six active joints by name to the ``eef``
control part. The four mimic joints follow passively.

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
how the cylinder settled in the hand. Multiplying the desired cylinder pose
by this transform gives the palm target at release. After opening,
``MoveEndEffector`` withdraws the hand while clearing the table.

The example compiles all requested skills before playback. Adaptive
interpolation allocates samples to the moving segments. The simulator
receives joint targets at 100 Hz and advances four physics substeps per
command. It checks lift and release using the live contact sensor.
Add ``--save-video`` with a renderer to capture the motion at 50 fps.
The separate 1.2 second hold or settling check appears in the measurements.

Look in ``/tmp/atomic-skill/pickup`` or ``/tmp/atomic-skill/place``, or set
``--output-dir``. Alongside the standard example files, ``result.json``
reports the physical checks. ``trajectory.npz`` stores per-step poses,
joint measurements, commands and contacts. Check for opposing finger
contact during lift and a stable, supported cylinder after release.
A successful hand-only trial can still fail on the arm if the TCP is out
of reach or the robot touches the table.
