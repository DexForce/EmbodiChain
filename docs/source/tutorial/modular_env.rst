.. _tutorial_modular_env:

Creating a Modular Environment
==============================

.. currentmodule:: embodichain.lab.gym

Use the official W1 preset, a stereo camera and a fork to compare
reset events with interval events. Install the official extensions and a
rendering runtime. The first run may download robot, tableware and texture
assets. The script performs five resets with 100 zero-action steps each.

.. code-block:: bash

   python scripts/tutorials/gym/modular_env.py --headless --seed 7

The Code
~~~~~~~~

The tutorial corresponds to the ``modular_env.py`` script in the ``scripts/tutorials/gym`` directory.

.. dropdown:: Code for modular_env.py
   :icon: code

   .. literalinclude:: ../../../scripts/tutorials/gym/modular_env.py
      :language: python
      :linenos:


The Code Explained
~~~~~~~~~~~~~~~~~~

This tutorial showcases EmbodiChain's most powerful environment creation approach using the :class:`envs.EmbodiedEnv` class. Unlike the basic environment tutorial, this approach uses declarative configuration classes and manager systems for maximum flexibility and reusability.

Event Configuration
-------------------

Events define automated behaviors that occur during simulation. There are three types of supported modes:

- `startup`: triggers once when the environment is initialized
- `reset`: triggers every time the environment is reset
- `interval`: triggers at fixed step intervals during simulation

The :class:`ExampleEventCfg` uses two reset events and one interval event:

.. literalinclude:: ../../../scripts/tutorials/gym/modular_env.py
   :language: python
   :pyobject: ExampleEventCfg

**Asset Replacement Event**

The ``replace_obj`` event demonstrates dynamic asset swapping:

- **Function**: :func:`envs.managers.events.replace_assets_from_group`
- **Mode**: ``"reset"`` - triggers at environment reset
- **Purpose**: Randomly selects different fork models from a folder

**Mass Randomization Event**

At reset, ``randomize_fork_mass`` samples a mass in the range 0.1–2.0 kg.
Keep the seed fixed and narrow that range to isolate the effect of mass.

**Material Randomization Event**

The ``randomize_table_mat`` event varies visual appearance:

- **Function**: :func:`envs.managers.randomization.rendering.randomize_visual_material`
- **Mode**: ``"interval"`` - triggers every 25 steps
- **Features**: Random textures from COCO dataset and base color variations

For more randomization events, please refer to :doc:`/overview/gym/event_functors`.

Observation Configuration
-------------------------

The observation manager adds a named value to the standard observation dictionary.
Here the term reads the fork pose on every step.

.. literalinclude:: ../../../scripts/tutorials/gym/modular_env.py
   :language: python
   :pyobject: ObsCfg

This configuration:

- **Function**: :func:`envs.managers.observations.get_rigid_object_pose`
- **Mode**: ``"add"`` - appends data to observation dictionary
- **Name**: Custom key for the observation data
- **Target**: Tracks the fork object's pose in the scene

For details documentation, see :class:`envs.managers.cfg.ObservationCfg`.

Environment Configuration
-------------------------

The main environment configuration inherits from :class:`envs.EmbodiedEnvCfg` and defines all scene components:

**Robot Configuration**

.. currentmodule:: embodichain.extensions.robots

.. literalinclude:: ../../../scripts/tutorials/gym/modular_env.py
   :language: python
   :start-at: robot: RobotCfg = DexforceW1Cfg.from_dict(
   :end-at: )

Uses the pre-configured :class:`DexforceW1Cfg` with customizations:

- **Version**: Specific robot variant (v021)
- **Position**: Initial placement in the scene

**Sensor Configuration**

.. literalinclude:: ../../../scripts/tutorials/gym/modular_env.py
   :language: python
   :start-at: sensor: List[SensorCfg]
   :end-before: background: List[RigidObjectCfg]

.. currentmodule:: embodichain.lab.sim.sensors

Configures a stereo camera system using :class:`StereoCameraCfg`:

- **Resolution**: 960x540 pixels for realistic visual input
- **Features**: Depth sensing and segmentation masks enabled
- **Stereo Setup**: 6cm baseline between left and right cameras
- **Mounting**: Attached to robot's "eyes" frame

**Rigid Objects**

.. literalinclude:: ../../../scripts/tutorials/gym/modular_env.py
   :language: python
   :start-at: background: List[RigidObjectCfg]
   :end-before: articulation_cfg:

Multiple objects demonstrate different physics properties:

*Table Configuration:*

- **Shape**: Custom PLY mesh with UV mapping
- **Physics**: Kinematic body (movable but not affected by forces)  
- **Material**: Friction and restitution properties for realistic contact

*Fork Configuration:*

- **Shape**: Detailed mesh from asset library
- **Scale**: Proportionally scaled for scene consistency
- **Physics**: Dynamic body affected by gravity and collisions

**Articulated Objects**

.. literalinclude:: ../../../scripts/tutorials/gym/modular_env.py
   :language: python
   :start-at: articulation_cfg:
   :end-before: events = ExampleEventCfg()

Demonstrates complex mechanisms with moving parts:

- **URDF**: Sliding drawer with joints and constraints
- **Positioning**: Placed on table surface for interaction

Environment Implementation
--------------------------

The environment preselects the first fork before the base class builds the scene.
Inspect how the reset event reuses that choice.

.. literalinclude:: ../../../scripts/tutorials/gym/modular_env.py
   :language: python
   :start-at: @register_env("ModularEnv-v1", max_episode_steps=100, override=True)
   :end-at: super().__init__(cfg, **kwargs)

The :class:`envs.EmbodiedEnv` base class automatically:

- Loads all configured scene components
- Sets up observation and action spaces
- Initializes event and observation managers
- Handles environment lifecycle (reset, step, etc.)

Try it yourself
~~~~~~~~~~~~~~~

Print ``obs["fork_pose"]`` after reset and after the first control step.
Where is the key name set? Rename it in ``ObsCfg`` and change the readout
to match. The robot and object identifiers should stay unchanged.

For a second experiment, change the material interval from 25 to 50.
Predict how often the event runs in 100 steps, then log the event calls.
Inspect the reset events separately.

Next Steps
~~~~~~~~~~

- :doc:`task_program` — Compose a modular environment with a declarative Task
  Program, embodiment, scene binding, and execution policy.
- :doc:`data_expansion` — Record expert demonstrations from modular
  environments.
