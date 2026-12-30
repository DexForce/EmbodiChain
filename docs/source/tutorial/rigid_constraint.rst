Rigid constraint tutorial
==========================

.. currentmodule:: embodichain.lab.sim

Grouping bodies gives you a way to address them together. How do you
keep their relative pose fixed while they move? Weld two falling cubes,
remove the weld, and compare the vertical separation in both phases.

This lesson runs on both Default and composed Newton/DexUni
(``--physics newton``). See `Backend requirements`_ below for composed DexUni
partition rules.

A *fixed constraint* (a weld) binds two dynamic bodies so that their relative
pose is held constant by the physics solver — they move as a single rigid
assembly until the constraint is removed. This is useful for grasping and
assembly tasks, where an object must be "held" to a gripper or two parts must
be joined temporarily.

.. tip::

   The :class:`SimulationManager` owns each constraint for the lifetime of its
   declaration. Gym provides on-demand event functors (``create_rigid_constraint``
   / ``remove_rigid_constraint`` in ``embodichain.lab.gym.envs.managers.events``)
   so a task environment can attach/detach mid-episode via
   ``env.event_manager.apply(mode="attach", env_ids=...)``.

The Code
~~~~~~~~

For an offscreen run, use either backend from the repository root.

.. code-block:: bash

   python scripts/tutorials/sim/create_rigid_constraint.py --headless --device cpu
   python scripts/tutorials/sim/create_rigid_constraint.py --physics newton --num-envs 3 --headless --renderer no-render

In one run, the vertical offset stayed near −0.20 m during the weld and
changed to about −0.16 m after release. Compare the change with
:doc:`managing independent objects <rigid_object_group>`.

.. dropdown:: Code for create_rigid_constraint.py
	:icon: code

	.. literalinclude:: ../../../scripts/tutorials/sim/create_rigid_constraint.py
		:language: python
		:linenos:


The Code Explained
~~~~~~~~~~~~~~~~~~


Adding two cubes
----------------

Two dynamic cubes are added with :meth:`SimulationManager.add_rigid_object`.
Each uses a :class:`CubeCfg` shape (a primitive cube, so no mesh asset file is
needed) and a :class:`RigidBodyPhysicsCfg` for mass and friction. ``cube_a``
is placed slightly higher than ``cube_b`` so that, once detached, the lower
cube lands first and the relative pose visibly changes.

.. literalinclude:: ../../../scripts/tutorials/sim/create_rigid_constraint.py
	:language: python
	:start-at: cube_a = sim.add_rigid_object(
	:end-before: # Declare the pair once


Declaring and activating a pair
-------------------------------

Use :meth:`SimulationManager.add_rigid_constraint` after declaring both
endpoints. The returned object has the same identity before and after
``prepare()``, across episodes, and after releasing every arena. A
:class:`~embodichain.lab.sim.cfg.BodyRefCfg` selects a rigid object by UID,
or one robot or articulation link by its owner's UID and exact ``link_name``.
The two endpoints must belong to distinct owners; rigid-to-rigid,
articulation-to-rigid, and articulation-to-articulation pairs are supported on
both Default and composed DexUni.

.. literalinclude:: ../../../scripts/tutorials/sim/create_rigid_constraint.py
    :language: python
    :start-at: constraint = sim.add_rigid_constraint(
    :end-at: assert constraint.data.active.all()

``attach()`` captures the current pose of each inactive pair. If frame A has
an offset, the corresponding B frame is ``inv(T_B) @ T_A @ local_frame_a``.
This matches both joint frames without pulling either body toward the other.
``enable()`` restores the target configured at preparation. Use it for a
known assembly pose. A local frame can be a shared 4 by 4 matrix or one
matrix per environment. When frame B is omitted its initial value is
captured at preparation. Both commands leave active rows unchanged.

The tutorial prints the difference in height between the two bodies.
``constraint.data.relative_pose`` gives B in A's coordinates.
``constraint.data.pose_error`` measures the displacement between the two
constraint frames, which should be near zero while welded.

Releasing and resetting selected arenas
---------------------------------------

In a separate three-environment scene with the same initially disabled
declaration, the following operations affect only the selected rows.

.. code-block:: python

    sim.prepare()
    constraint.attach(env_ids=[0, 2])
    constraint.detach(env_ids=[0])
    constraint.enable(env_ids=[1])
    sim.reset_objects_state(env_ids=[2])
    assert constraint.data.active.tolist() == [False, True, False]

    import torch
    constraint.set_enabled(torch.tensor([True, False, True], device=sim.device))

The boolean command uses selection order. With no selection it has one
entry per arena. A boolean tensor passed as ``env_ids`` selects the rows to
change. Read ``data.active`` for a dense device mask. The legacy query
methods skip inactive rows and return Python lists.

On **both Default and composed DexUni**, ``constraint.reset(env_ids)``
restores the declared frames and ``enabled`` flag without moving either body.
``sim.reset_objects_state(env_ids)`` also restores physical state. It resets
a constraint when at least one endpoint resets. Excluding both owners
preserves their connection. The default is ``enabled=False``. Set
``enabled=True`` for a connection that should start each episode attached.

.. important::

   Earlier Default releases kept temporary joints across object resets.
   Declare a persistent connection with ``enabled=True`` before preparation
   or explicitly reattach it after reset.

Existing applications can still pass ``name``, ``rigid_object_a_uid``,
``rigid_object_b_uid`` and optional ``link_name_a`` or ``link_name_b``.
``create_rigid_constraint(cfg, env_ids)`` activates only those arenas immediately
and rejects an already active selection. For a new pair, ``cfg.enabled``
sets the default for later resets, including arenas outside that selection.
``remove_rigid_constraint(name, env_ids)`` detaches the selected arenas.
After releasing every arena, a name first registered by ``create_rigid_constraint``
can be reused for different endpoints. This invalidates the old batch.
Explicit declarations keep their endpoints until deleted.

By default ``get_rigid_constraint()`` and
``get_rigid_constraint_uid_list()`` show only active batches. Pass
``include_inactive=True`` or use ``sim.rigid_constraints[uid]`` to find
a dormant declaration. Use ``constraint.destroy()`` or
``sim.delete_rigid_constraint(uid)`` for permanent removal.

.. literalinclude:: ../../../scripts/tutorials/sim/create_rigid_constraint.py
    :language: python
    :start-at: sim.remove_rigid_constraint("cube_weld")
    :end-at: assert sim.rigid_constraints["cube_weld"] is constraint

Backend requirements
--------------------

Default creates and releases native joints in the selected arenas.
Composed DexUni requires dynamic joints, gradients disabled and both bodies
in the MuJoCo partition. Static shapes without a Newton body, VBD endpoints,
CHA and material-point scenes are unsupported. Two-way contact feedback
cannot weld across partitions. On composed DexUni, optional
``newton_solref=(timeconst, dampratio)`` and
``newton_solimp=(dmin, dmax, width, midpoint, power)`` tune the MuJoCo
equality stiffness and impedance curve (for example
``newton_solref=(0.004, 1.0)`` to reduce transient elastic sag during rapid
transport); both fields are ignored on the Default backend.

Declare pairs before training. The first on-demand creation of an undeclared
DexUni pair in an already prepared rigid scene rebuilds the physics model.
Immutable scenes require advance declaration. Enabling, capturing, releasing
and resetting a declared pair reuse its rows. DexUni combines property
notifications before the next simulation step. A change can still require
CUDA graph recapture.


Using the constraint from a task environment
--------------------------------------------

Declare ``rigid_constraint`` alongside ``rigid_object`` in an inline Gym
configuration or under ``simulation`` in a physical component. The example
assumes both objects have already been provided.

.. code-block:: yaml

    rigid_constraint:
      - uid: cube_weld
        body_a: {uid: cube_a}
        body_b: {uid: cube_b}
        enabled: false

An event can then refer to this declaration by name. The older event form
with two explicit ``SceneEntityCfg`` arguments remains available.

.. code-block:: python

    from embodichain.lab.gym.envs.managers.cfg import EventCfg
    from embodichain.lab.gym.envs.managers.events import (
        create_rigid_constraint,
        remove_rigid_constraint,
    )
    from embodichain.utils import configclass

    @configclass
    class MyTaskEventsCfg:
        attach_objects: EventCfg = EventCfg(
            func=create_rigid_constraint,
            mode="attach",
            params={"name": "cube_weld"},
        )
        detach_objects: EventCfg = EventCfg(
            func=remove_rigid_constraint,
            mode="detach",
            params={"name": "cube_weld"},
        )

    # Triggered from the task's own step / reset logic:
    self.event_manager.apply(mode="attach", env_ids=gripping_env_ids)
    self.event_manager.apply(mode="detach", env_ids=released_env_ids)


Running the tutorial
~~~~~~~~~~~~~~~~~~~~

To run the script from the repository root:

.. code-block:: bash

	python scripts/tutorials/sim/create_rigid_constraint.py
	python scripts/tutorials/sim/create_rigid_constraint.py --physics newton --num-envs 3 --headless --renderer no-render

You can pass flags such as ``--headless``, ``--num_envs <n>``, and
``--device <cpu|cuda>`` to customize the run. With the default settings the
script prints the cubes' relative z-position every 20 steps, first while
attached (held constant) and then after removal (free to drift).
