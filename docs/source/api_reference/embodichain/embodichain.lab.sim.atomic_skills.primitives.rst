embodichain.lab.sim.atomic_skills.primitives
=============================================

.. automodule:: embodichain.lab.sim.atomic_skills.primitives
   :members:
   :no-index:

Overview
--------

Concrete implementations of the built-in atomic-action primitives. Each
primitive is an :class:`~embodichain.lab.sim.atomic_skills.AtomicSkill` that
accepts a :class:`~embodichain.lab.sim.atomic_skills.ResolvedSkillRequest` and a
:class:`~embodichain.lab.sim.atomic_skills.PlanningContext`. Planning returns a
side-effect-free :class:`~embodichain.lab.sim.atomic_skills.SkillPlan` with a
full-robot timed trajectory and uncommitted expected effects.

   .. rubric:: Built-in Primitive Actions

   .. autosummary::

      MoveEndEffector
      MoveEndEffectorOptions
      MoveJoints
      MoveJointsOptions
      ObservedCartesianControl
      PickUp
      DownstreamFeasibility
      PickUpOptions
      AxisAlign
      AxisAlignOptions
      MoveHeldObject
      MoveHeldObjectOptions
      Pour
      PourOptions
      PushObject
      PushObjectOptions
      PushObjectToolCalibration
      Place
      PlaceOptions
      Press
      PressOptions
      Slide
      SlideOptions
      OpenDoor
      OpenDoorOptions
      Twist
      TwistOptions
      CoordinatedPickment
      CoordinatedPickmentOptions
      CoordinatedPlacement
      CoordinatedPlacementOptions
      HandOver
      HandOverGoal
      HandOverOptions

   .. rubric:: Built-in Goal Contracts

   .. autosummary::

      EndEffectorPoseGoal
      JointPositionGoal
      ObservedCartesianGoal
      GraspGoal
      AxisAlignGoal
      HeldObjectPoseGoal
      PourGoal
      PushObjectGoal
      PlaceGoal
      AssembleGoal
      PressGoal
      SlideGoal
      OpenDoorGoal
      TwistGoal
      CoordinatedPickGoal
      CoordinatedPlacementGoal
      HandOverGoal

.. currentmodule:: embodichain.lab.sim.atomic_skills.primitives

MoveEndEffector
---------------

.. automodule:: embodichain.lab.sim.atomic_skills.primitives.move_end_effector
   :members:
   :show-inheritance:
   :exclude-members: __init__, copy, replace, to_dict

MoveJoints
----------

.. automodule:: embodichain.lab.sim.atomic_skills.primitives.move_joints
   :members:
   :show-inheritance:
   :exclude-members: __init__, copy, replace, to_dict

Observed Cartesian feedback
---------------------------

The episode-owned ``CartesianFeedbackSource`` supplies current arena-frame TCP
geometry, a semantic gripper command and an explicit availability mask. It does
not plan joints or advance physics. ``ObservedCartesianControl`` resolves the
bound motion/grasp endpoints and produces a bounded full-joint DLS command from
the supplied robot observation. A finite continuation cursor requests fresh
geometry after acknowledged control. No symbolic held-object relation is
inferred or committed; task acceptance remains independently measured.

This opt-in path currently requires one physical row. It rejects replay recovery
and requires explicit collision mode ``off``; these declarations do not qualify
contact reliability or arbitrary student-induced states. Control-grid feedback
also differs from an action term that recomputes DLS at every physics substep.

.. currentmodule:: embodichain.lab.sim.atomic_skills.primitives

.. autosummary::

   CartesianFeedbackSource
   ResolvedCartesianFeedback
   ObservedCartesianGoal
   ObservedCartesianControl

.. automodule:: embodichain.lab.sim.atomic_skills.primitives.observed_cartesian
   :members:
   :show-inheritance:

PickUp
------

.. automodule:: embodichain.lab.sim.atomic_skills.primitives.pick_up
   :members:
   :show-inheritance:
   :exclude-members: __init__, copy, replace, to_dict

AxisAlign
---------

.. automodule:: embodichain.lab.sim.atomic_skills.primitives.axis_align
   :members:
   :show-inheritance:
   :exclude-members: __init__, copy, replace, to_dict

MoveHeldObject
--------------

.. automodule:: embodichain.lab.sim.atomic_skills.primitives.move_held_object
   :members:
   :show-inheritance:
   :exclude-members: __init__, copy, replace, to_dict

Pour
----

.. automodule:: embodichain.lab.sim.atomic_skills.primitives.pour
   :members:
   :show-inheritance:
   :exclude-members: __init__, copy, replace, to_dict

PushObject
----------

.. automodule:: embodichain.lab.sim.atomic_skills.primitives.push_object
   :members:
   :show-inheritance:
   :exclude-members: __init__, copy, replace, to_dict

Place
-----

.. automodule:: embodichain.lab.sim.atomic_skills.primitives.place
   :members:
   :show-inheritance:
   :exclude-members: __init__, copy, replace, to_dict

Press
-----

.. automodule:: embodichain.lab.sim.atomic_skills.primitives.press
   :members:
   :show-inheritance:
   :exclude-members: __init__, copy, replace, to_dict

Slide
-----

.. automodule:: embodichain.lab.sim.atomic_skills.primitives.slide
   :members:
   :show-inheritance:
   :exclude-members: __init__, copy, replace, to_dict

OpenDoor
--------

.. automodule:: embodichain.lab.sim.atomic_skills.primitives.open_door
   :members:
   :show-inheritance:
   :exclude-members: __init__, copy, replace, to_dict

Twist
-----

.. automodule:: embodichain.lab.sim.atomic_skills.primitives.twist
   :members:
   :show-inheritance:
   :exclude-members: __init__, copy, replace, to_dict

CoordinatedPickment
-------------------

.. automodule:: embodichain.lab.sim.atomic_skills.primitives.coordinated_pickment
   :members:
   :show-inheritance:
   :exclude-members: __init__, copy, replace, to_dict

CoordinatedPlacement
--------------------

.. automodule:: embodichain.lab.sim.atomic_skills.primitives.coordinated_placement
   :members:
   :show-inheritance:
   :exclude-members: __init__, copy, replace, to_dict

HandOver
--------

.. automodule:: embodichain.lab.sim.atomic_skills.primitives.hand_over
   :members:
   :show-inheritance:
   :exclude-members: __init__, copy, replace, to_dict
