Robot catalogs and configurations
=================================

Install :ref:`the official extensions <official-task-environments>` to use
``embodichain.extensions.robots`` with the matching SDK version.
Concrete robot defaults and W1 hardware specifications
live in that import package; generic simulation, solver, and dual-arm APIs
remain in the core.

Gym robot selectors, workspace analysis, and dual-arm base selection share a
catalog resolver. Catalog entry points advertise robot IDs, configuration class
import paths, optional defaults, classification, and control/variant summaries.
``embodichain list-robot`` reads these summaries to display independent control
DOFs, default control parts, mimic followers, vendor, morphology, and arm count. Listing defers robot class
imports and simulation initialization; resolution validates the selected class
and isolates its default/override fields. See :doc:`/guides/robot_catalog` for
the CLI, variant selection, and provider registration.

Official configurations provide the existing ``RobotCfg.from_dict()`` and
``build_pk_serial_chain()`` contracts. Import concrete configurations from
``embodichain.extensions.robots`` and generic dual-arm helpers from
``embodichain.lab.sim.robots``. Concrete configuration modules follow vendor/model ownership. Former flat
robot configuration modules and historical selector aliases have been removed.
Use ``Franka`` for FR3 and Panda assemblies. The compatibility ID
``FrankaPanda`` selects a bare FR3. See :ref:`robot-franka`
for the available combinations.
Shared runtime fields remain documented on ``RobotCfg``; the class declarations
below identify canonical imports without re-expanding inherited configuration
fields or generated constructors.

.. toctree::
   :maxdepth: 1

   agibot_g1
   data/eef_assets
   locomotion_robots


embodichain.robot_registry
--------------------------

Discover installed robot IDs or construct the selected configuration with caller overrides.
An explicit ``variant`` selects its catalog profile defaults before caller
overrides are applied. Omitting it preserves existing resolution defaults.
The profile's display-only ``default_variant`` does not implicitly select a
variant. All merges preserve the catalog and caller mappings.

.. autofunction:: embodichain.robot_registry.list_robot_cfgs

.. autofunction:: embodichain.robot_registry.resolve_robot_cfg


embodichain.extensions.robots
-----------------------------

Concrete robot configurations, exposed lazily from the bundled robot package.

.. py:class:: embodichain.extensions.robots.YamI2rtCfg

   Configure the source-aligned YAM dual-arm assembly with sixteen independent
   arm/finger joints. ``from_dict()`` applies caller overrides and supports a
   local URDF through ``fpath``. ``build_pk_serial_chain()`` returns each
   six-joint arm's base-to-TCP chain from the same simulation URDF.
   See :ref:`robot-i2rt-yam`.

.. py:class:: embodichain.extensions.robots.BrainCoRevo1Cfg

   Standalone fixed-base left/right BrainCo Revo 1 hand. Construct with
   ``from_dict({"side": "left"})`` or select catalog ID ``BrainCoRevo1`` with
   variant ``left`` / ``right``; right is the default. ``eef`` has six active
   joint commands and four additional source mimic followers. The default
   solver and serial-chain mappings are empty. Drive defaults are simulation
   values, not manufacturer specifications.
   See :ref:`robot-brainco-revo-1`.

.. py:class:: embodichain.extensions.robots.ARX5Cfg

   Configure the X5A arm and its two independently actuated parallel fingers.
   Construct with ``from_dict()``; ``build_pk_serial_chain()`` returns the
   six-joint flange chain. Its separate numerical-solver TCP aligns jaw
   opening and approach for parallel-jaw grasp generation.
   The default ready pose unfolds the elbow and wrist, and self-collision is
   enabled. Task-specific IK branch limits belong to the caller's scene.
   An explicit SSIK CPU reference can use the prepared actual-model artifact;
   see :doc:`/overview/sim/motion/solvers/ssik_solver`.

.. py:class:: embodichain.extensions.robots.AlohaMiniCfg
   :no-index:

   Configure Aloha Mini 2 Pro from its complete, source-named URDF.

   Construct with ``from_dict()``; ``build_pk_serial_chain()`` provides
   the robot-specific differentiable kinematic chains. Generic runtime
   fields and backend selection follow ``RobotCfg``.

.. py:class:: embodichain.extensions.robots.TianjiMarvinCfg

   Configure Tianji Marvin with or without its parallel-jaw grippers.

   Construct with ``from_dict()``; ``build_pk_serial_chain()`` provides
   the robot-specific differentiable kinematic chains. Generic runtime
   fields and backend selection follow ``RobotCfg``.

   .. py:classmethod:: left_arm_policy_bindings()

      Return fresh scene bindings for both stock arms to share a left-arm
      policy using ``base_link``, ``left_ee`` and J1–J7 in model order.

.. py:class:: embodichain.extensions.robots.DexforceH1Cfg

   Configure the 31-joint H1 with native joint control and numerical wrist FK/IK.
   Construct the preset with ``from_dict()``. See the
   :ref:`model page <robot-dexforce-h1>` for asset setup and control parts.

.. py:class:: embodichain.extensions.robots.DexforceW1Cfg

   DexforceW1 specific configuration, inherits from RobotCfg and allows custom parameters.

   Construct with ``from_dict()``; ``build_pk_serial_chain()`` provides
   the robot-specific differentiable kinematic chains. Generic runtime
   fields and backend selection follow ``RobotCfg``.

.. py:class:: embodichain.extensions.robots.CobotMagicCfg

   Dual-arm CobotMagic with source arm limits and calibrated gripper drives.

   Construct with ``from_dict()``; ``build_pk_serial_chain()`` provides
   the robot-specific differentiable kinematic chains. Generic runtime
   fields and backend selection follow ``RobotCfg``.

   .. py:attribute:: arm_variant
      :type: Literal["legacy", "new"]
      :value: "legacy"

      Select the PiPER J6 position limits for simulation and inverse kinematics.
      Pass the value to ``from_dict()`` or set it in the task embodiment YAML.
      See :ref:`robot-cobotmagic` for the two ranges.

.. py:class:: embodichain.extensions.robots.AgilexPiperXCfg

   Fixed-base PiPER-X bare arm with six joints in the ``arm`` control group.
   Construct with ``from_dict()`` to apply the catalog defaults.
   ``build_pk_serial_chain()`` builds the arm chain through the tool flange.
   The AGX gripper embodiment supplies the mount, gripper control and TCP.

.. py:class:: embodichain.extensions.robots.FrankaPandaCfg

   Legacy selector for the historical bare seven-DOF FR3 arm.

   Compatibility entry retaining the historical FR3 model and legacy
   ``robot_type`` selector. Mount tools explicitly; new model selections use
   :class:`embodichain.extensions.robots.FrankaCfg`.

.. py:class:: embodichain.extensions.robots.FrankaCfg

   Bare seven-DOF Franka configuration selected by ``arm_model``:
   ``fr3`` (default) or ``panda``. End effectors use ordinary URDF component,
   control-group, drive and solver-TCP overrides in the embodiment.

   Construct with ``from_dict()``; ``build_pk_serial_chain()`` provides
   the robot-specific differentiable kinematic chains. Generic runtime
   fields and backend selection follow ``RobotCfg``.

.. py:class:: embodichain.extensions.robots.URRobotCfg

   Configuration for the UR family of robots.

   Construct with ``from_dict()``; ``build_pk_serial_chain()`` provides
   the robot-specific differentiable kinematic chains. Generic runtime
   fields and backend selection follow ``RobotCfg``.

.. py:class:: embodichain.extensions.robots.SO101FollowerCfg

   SO101 follower with five arm joints, one actuated jaw, official CAD inertials
   and published STS3215 simulation drives. Both serial chains use the same
   source URDF as simulation; arm IK constrains position.
   See :ref:`robot-so101` for frames, units and source limitations.

.. automethod:: embodichain.extensions.robots.SO101FollowerCfg.from_dict

.. automethod:: embodichain.extensions.robots.SO101FollowerCfg.build_pk_serial_chain

.. py:class:: embodichain.extensions.robots.FlexivRizon4SCfg

   Seven-axis bare Rizon 4S arm with published Flexiv dynamics, tuned simulation
   damping and a Warp RR flange IK solver on CPU/CUDA. Construct with ``from_dict()`` and use
   ``build_pk_serial_chain()`` for the matching differentiable flange chain.
   Source inertials are preserved; public dynamics are manufacturer-blurred.
   See :ref:`robot-flexiv-rizon4s` for units and pinned provenance.


embodichain.extensions.robots.alohamini.aloha_mini.cfg
------------------------------------------------------

Concrete robot configurations, exposed lazily from the bundled robot package.

.. py:class:: embodichain.extensions.robots.alohamini.aloha_mini.cfg.AlohaMiniCfg
   :no-index:

   Configure Aloha Mini 2 Pro from its complete, source-named URDF.

   Construct with ``from_dict()``; ``build_pk_serial_chain()`` provides
   the robot-specific differentiable kinematic chains. Generic runtime
   fields and backend selection follow ``RobotCfg``.


embodichain.extensions.robots.arx.arx5.cfg
------------------------------------------

.. py:class:: embodichain.extensions.robots.arx.arx5.cfg.ARX5Cfg
   :no-index:

   Implementation of :class:`embodichain.extensions.robots.ARX5Cfg`, using the bundled
   X5A asset and a six-joint numerical kinematic chain.


embodichain.extensions.robots.agilex.cobotmagic.cfg
---------------------------------------------------

Concrete robot configurations, exposed lazily from the bundled robot package.

.. py:class:: embodichain.extensions.robots.agilex.cobotmagic.cfg.CobotMagicCfg
   :no-index:

   Dual-arm CobotMagic with source arm limits and calibrated gripper drives.

   Construct with ``from_dict()``; ``build_pk_serial_chain()`` provides
   the robot-specific differentiable kinematic chains. Generic runtime
   fields and backend selection follow ``RobotCfg``.


embodichain.extensions.robots.brainco.revo1
-------------------------------------------

.. py:class:: embodichain.extensions.robots.brainco.revo1.BrainCoRevo1Cfg
   :no-index:

   Model-local lazy export of :class:`embodichain.extensions.robots.BrainCoRevo1Cfg`.
   Importing its asset module does not load the configuration class.


embodichain.extensions.robots.brainco.revo1.cfg
-----------------------------------------------

.. py:class:: embodichain.extensions.robots.brainco.revo1.cfg.BrainCoRevo1Cfg
   :no-index:

   Implementation of :class:`embodichain.extensions.robots.BrainCoRevo1Cfg`; native model
   information is shared with the W1 mounting adapter.

.. automethod:: embodichain.extensions.robots.brainco.revo1.cfg.BrainCoRevo1Cfg.from_dict

.. automethod:: embodichain.extensions.robots.brainco.revo1.cfg.BrainCoRevo1Cfg.build_pk_serial_chain


embodichain.extensions.robots.brainco.revo1.grasp
-------------------------------------------------

Side-grasp calibration and finger groups for the standalone right hand.

.. currentmodule:: embodichain.extensions.robots.brainco.revo1.grasp

.. autosummary::
   :nosignatures:

   revo1_right_hand_cfg

.. autofunction:: revo1_right_hand_cfg

embodichain.extensions.robots.dexforce.h1
-----------------------------------------

.. py:class:: embodichain.extensions.robots.dexforce.h1.DexforceH1Cfg
   :no-index:

   Model package export of :class:`embodichain.extensions.robots.DexforceH1Cfg`.

.. py:class:: embodichain.extensions.robots.dexforce.h1.cfg.DexforceH1Cfg
   :no-index:

   Source of the H1 joint groups, simulation drives and wrist kinematic chains.

.. py:class:: embodichain.extensions.robots.dexforce.h1.assets.DexforceH1(data_root=None)

   Resolve the H1 URDF and its GLB dependencies through the registered asset cache.
   Set ``data_root`` to place the download and extracted files in a custom cache.

.. autofunction:: embodichain.extensions.robots.dexforce.h1.motion.h1_motion_robot_cfg

.. autofunction:: embodichain.extensions.robots.dexforce.h1.retargeting.retarget_g1_library


embodichain.extensions.robots.dexforce.w1
-----------------------------------------

W1 configuration, hardware revisions, calibrated transforms, hand specifications, and assembly helpers.

.. py:class:: embodichain.extensions.robots.dexforce.w1.DexforceW1Cfg
   :no-index:

   DexforceW1 specific configuration, inherits from RobotCfg and allows custom parameters.

   Construct with ``from_dict()``; ``build_pk_serial_chain()`` provides
   the robot-specific differentiable kinematic chains. Generic runtime
   fields and backend selection follow ``RobotCfg``.


embodichain.extensions.robots.dexforce.w1.cfg
---------------------------------------------

W1 configuration, hardware revisions, calibrated transforms, hand specifications, and assembly helpers.

.. py:class:: embodichain.extensions.robots.dexforce.w1.cfg.DexforceW1Cfg
   :no-index:

   DexforceW1 specific configuration, inherits from RobotCfg and allows custom parameters.

   Construct with ``from_dict()``; ``build_pk_serial_chain()`` provides
   the robot-specific differentiable kinematic chains. Generic runtime
   fields and backend selection follow ``RobotCfg``.


embodichain.extensions.robots.dexforce.w1.hand_specs
----------------------------------------------------

W1 configuration, hardware revisions, calibrated transforms, hand specifications, and assembly helpers.

.. py:class:: embodichain.extensions.robots.dexforce.w1.hand_specs.W1HandSideSpec

   Side-specific asset metadata for one hand release.

.. py:class:: embodichain.extensions.robots.dexforce.w1.hand_specs.W1HandSpec

   A hand release independent of the W1 body/arm version.

.. autofunction:: embodichain.extensions.robots.dexforce.w1.hand_specs.get_default_w1_hand_version

.. autofunction:: embodichain.extensions.robots.dexforce.w1.hand_specs.get_w1_hand_spec

.. autofunction:: embodichain.extensions.robots.dexforce.w1.hand_specs.normalize_w1_hand_mappings


embodichain.extensions.robots.dexforce.w1.params
------------------------------------------------

W1 configuration, hardware revisions, calibrated transforms, hand specifications, and assembly helpers.

.. py:class:: embodichain.extensions.robots.dexforce.w1.params.W1ArmKineParams

   Kinematics parameters for a W1 arm.


embodichain.extensions.robots.dexforce.w1.specs
-----------------------------------------------

W1 configuration, hardware revisions, calibrated transforms, hand specifications, and assembly helpers.

.. py:class:: embodichain.extensions.robots.dexforce.w1.specs.W1VersionSpec

   Asset layout and calibrated defaults belonging to one W1 revision.

.. autofunction:: embodichain.extensions.robots.dexforce.w1.specs.get_w1_version_spec


embodichain.extensions.robots.dexforce.w1.types
-----------------------------------------------

W1 configuration, hardware revisions, calibrated transforms, hand specifications, and assembly helpers.

.. py:class:: embodichain.extensions.robots.dexforce.w1.types.DexforceW1Version

   Released W1 body revision identifiers.

.. py:class:: embodichain.extensions.robots.dexforce.w1.types.DexforceW1HandVersion

   W1 end-effector revision identifiers, independent of the body revision.

.. py:class:: embodichain.extensions.robots.dexforce.w1.types.DexforceW1ArmSide

   Left/right side identifiers for W1 assembly and calibration.

.. py:class:: embodichain.extensions.robots.dexforce.w1.types.DexforceW1Type

   Physical W1 component identifiers used by the assembly helpers.

.. py:class:: embodichain.extensions.robots.dexforce.w1.types.DexforceW1HandBrand

   Supported W1 end-effector model identifiers.


embodichain.extensions.robots.dexforce.w1.utils
-----------------------------------------------

W1 configuration, hardware revisions, calibrated transforms, hand specifications, and assembly helpers.

.. py:class:: embodichain.extensions.robots.dexforce.w1.utils.ChassisManager

   Robot hardware configuration and assembly helper.

.. py:class:: embodichain.extensions.robots.dexforce.w1.utils.TorsoManager

   Robot hardware configuration and assembly helper.

.. py:class:: embodichain.extensions.robots.dexforce.w1.utils.HeadManager

   Robot hardware configuration and assembly helper.

.. py:class:: embodichain.extensions.robots.dexforce.w1.utils.ArmManager

   Robot hardware configuration and assembly helper.

.. py:class:: embodichain.extensions.robots.dexforce.w1.utils.HandManager

   Robot hardware configuration and assembly helper.

.. py:class:: embodichain.extensions.robots.dexforce.w1.utils.EyesManager

   Robot hardware configuration and assembly helper.

.. autofunction:: embodichain.extensions.robots.dexforce.w1.utils.build_dexforce_w1_assembly_urdf_cfg


embodichain.extensions.robots.flexiv.rizon4s.cfg
------------------------------------------------

.. py:class:: embodichain.extensions.robots.flexiv.rizon4s.cfg.FlexivRizon4SCfg
   :no-index:

   Implementation of :class:`embodichain.extensions.robots.FlexivRizon4SCfg`.
   An explicit URDF ``fpath`` is shared by simulation and serial-chain FK/IK.


embodichain.extensions.robots.franka.cfg
----------------------------------------

.. py:class:: embodichain.extensions.robots.franka.cfg.FrankaCfg
   :no-index:

   Implementation of :class:`embodichain.extensions.robots.FrankaCfg`.
   ``from_dict()`` selects the bare arm model before applying ordinary
   robot overrides. ``build_pk_serial_chain()`` shares that arm's source URDF;
   the solver applies the configured mounted-tool TCP once.
   See :ref:`robot-franka` for selections and calibration.


embodichain.extensions.robots.franka.panda
------------------------------------------

Concrete robot configurations, exposed lazily from the bundled robot package.

.. py:class:: embodichain.extensions.robots.franka.panda.FrankaPandaCfg

   Legacy selector for the historical bare seven-DOF FR3 arm.

   Construct with ``from_dict()``; ``build_pk_serial_chain()`` provides
   the robot-specific differentiable kinematic chains. Generic runtime
   fields and backend selection follow ``RobotCfg``.

.. autofunction:: embodichain.extensions.robots.franka.panda.create_franka_native_hand_cfg


embodichain.extensions.robots.the_robot_studio.so101.cfg
--------------------------------------------------------

.. py:class:: embodichain.extensions.robots.the_robot_studio.so101.cfg.SO101FollowerCfg
   :no-index:

   Implementation of :class:`embodichain.extensions.robots.SO101FollowerCfg`.


embodichain.extensions.robots.tianji.marvin.cfg
-----------------------------------------------

Concrete robot configurations, exposed lazily from the bundled robot package.

.. py:class:: embodichain.extensions.robots.tianji.marvin.cfg.TianjiMarvinCfg
   :no-index:

   Configure Tianji Marvin with or without its parallel-jaw grippers.

   Construct with ``from_dict()``; ``build_pk_serial_chain()`` provides
   the robot-specific differentiable kinematic chains. Generic runtime
   fields and backend selection follow ``RobotCfg``.


embodichain.extensions.robots.universal_robots.ur_robot
-------------------------------------------------------

Concrete robot configurations, exposed lazily from the bundled robot package.

.. py:class:: embodichain.extensions.robots.universal_robots.ur_robot.URRobotCfg
   :no-index:

   Configuration for the UR family of robots.

   Construct with ``from_dict()``; ``build_pk_serial_chain()`` provides
   the robot-specific differentiable kinematic chains. Generic runtime
   fields and backend selection follow ``RobotCfg``.


embodichain.extensions.robots.agilex.cobotmagic
-----------------------------------------------

The model package exposes its configuration lazily; accessing asset definitions
does not import this configuration implementation.

.. py:class:: embodichain.extensions.robots.agilex.cobotmagic.CobotMagicCfg
   :no-index:

   Lazy model-level export of :class:`embodichain.extensions.robots.CobotMagicCfg`.


embodichain.extensions.robots.agilex.cobotmagic.assets
------------------------------------------------------

Model-owned download definitions preserve their asset IDs, archive checksums
and cache prefixes while using the shared core download and locking services.

.. py:class:: embodichain.extensions.robots.agilex.cobotmagic.assets.CobotMagicArm
   :no-index:

   Dataset class for the Cobot Magic Arm robot.


embodichain.extensions.robots.agilex.piper_x
--------------------------------------------

.. py:class:: embodichain.extensions.robots.agilex.piper_x.AgilexPiperXCfg
   :no-index:

   Lazy model-level export of :class:`embodichain.extensions.robots.AgilexPiperXCfg`.


embodichain.extensions.robots.agilex.piper_x.cfg
------------------------------------------------

.. py:class:: embodichain.extensions.robots.agilex.piper_x.cfg.AgilexPiperXCfg
   :no-index:

   Implementation of :class:`embodichain.extensions.robots.AgilexPiperXCfg`. The arm
   solver uses the same portable URDF as simulation.


embodichain.extensions.robots.agilex.piper_x.assets
---------------------------------------------------

.. py:class:: embodichain.extensions.robots.agilex.piper_x.assets.AgilexPiperX(data_root=None)
   :no-index:

   Resolve the official bare-arm meshes and portable URDF, including the
   fixed mounting flange from the AgileX tool Xacro. The dataset verifies
   the source files by SHA-256 and exposes ``piper_x.urdf`` under ``extract_dir``.


embodichain.extensions.robots.alohamini.aloha_mini
--------------------------------------------------

The model package exposes its configuration lazily; accessing asset definitions
does not import this configuration implementation.

.. py:class:: embodichain.extensions.robots.alohamini.aloha_mini.AlohaMiniCfg
   :no-index:

   Lazy model-level export of :class:`embodichain.extensions.robots.AlohaMiniCfg`.


embodichain.extensions.robots.alohamini.aloha_mini.assets
---------------------------------------------------------

Model-owned download definitions preserve their asset IDs, archive checksums
and cache prefixes while using the shared core download and locking services.

.. py:class:: embodichain.extensions.robots.alohamini.aloha_mini.assets.AlohaMini
   :no-index:

   Dataset class for the Aloha Mini robot.


embodichain.extensions.robots.arx.arx5
--------------------------------------

The model package exposes its configuration lazily; accessing asset definitions
does not import this configuration implementation.

.. py:class:: embodichain.extensions.robots.arx.arx5.ARX5Cfg
   :no-index:

   Lazy model-level export of :class:`embodichain.extensions.robots.ARX5Cfg`.


embodichain.extensions.robots.arx.arx5.assets
---------------------------------------------

Model-owned download definitions preserve their asset IDs, archive checksums
and cache prefixes while using the shared core download and locking services.

.. py:class:: embodichain.extensions.robots.arx.arx5.assets.ARX5
   :no-index:

   Dataset class for the ARX5 robot.


embodichain.extensions.robots.dexforce.w1.assets
------------------------------------------------

Model-owned download definitions preserve their asset IDs, archive checksums
and cache prefixes while using the shared core download and locking services.

.. py:class:: embodichain.extensions.robots.dexforce.w1.assets.DexforceW1V021
   :no-index:

   Dataset class for the Dexforce W1 V021.

.. py:class:: embodichain.extensions.robots.dexforce.w1.assets.DexforceW1V022
   :no-index:

   Dataset class for the unified Dexforce W1 V022 release archive.

.. py:class:: embodichain.extensions.robots.dexforce.w1.assets.DexforceW1V025
   :no-index:

   Dataset class for the unified Dexforce W1 V025 release archive.

.. py:class:: embodichain.extensions.robots.dexforce.w1.assets.DexforceW1V030
   :no-index:

   Standard V030 body archive, excluding detachable end effectors.

.. py:class:: embodichain.extensions.robots.dexforce.w1.assets.DexforceW1ChassisV021
   :no-index:

   Resolve the DexforceW1ChassisV021 resource bundle through the shared data cache.

.. py:class:: embodichain.extensions.robots.dexforce.w1.assets.DexforceW1TorsoV021
   :no-index:

   Resolve the DexforceW1TorsoV021 resource bundle through the shared data cache.

.. py:class:: embodichain.extensions.robots.dexforce.w1.assets.DexforceW1EyesV021
   :no-index:

   Resolve the DexforceW1EyesV021 resource bundle through the shared data cache.

.. py:class:: embodichain.extensions.robots.dexforce.w1.assets.DexforceW1HeadV021
   :no-index:

   Resolve the DexforceW1HeadV021 resource bundle through the shared data cache.

.. py:class:: embodichain.extensions.robots.dexforce.w1.assets.DexforceW1LeftArmV021
   :no-index:

   Resolve the DexforceW1LeftArmV021 resource bundle through the shared data cache.

.. py:class:: embodichain.extensions.robots.dexforce.w1.assets.DexforceW1RightArmV021
   :no-index:

   Resolve the DexforceW1RightArmV021 resource bundle through the shared data cache.


embodichain.extensions.robots.flexiv.rizon4s
--------------------------------------------

The model package exposes its configuration lazily; accessing asset definitions
does not import this configuration implementation.

.. py:class:: embodichain.extensions.robots.flexiv.rizon4s.FlexivRizon4SCfg
   :no-index:

   Lazy model-level export of :class:`embodichain.extensions.robots.FlexivRizon4SCfg`.


embodichain.extensions.robots.flexiv.rizon4s.assets
---------------------------------------------------

Model-owned download definitions preserve their asset IDs, archive checksums
and cache prefixes while using the shared core download and locking services.

.. py:class:: embodichain.extensions.robots.flexiv.rizon4s.assets.FlexivRizon4S
   :no-index:

   Download the Apache-2.0 Flexiv Rizon 4S description from Hugging Face.


embodichain.extensions.robots.franka.assets
-------------------------------------------

Model-owned download definitions preserve their asset IDs, archive checksums
and cache prefixes while using the shared core download and locking services.

.. py:class:: embodichain.extensions.robots.franka.assets.Franka
   :no-index:

   Dataset class for the Franka robots.

.. autoclass:: embodichain.extensions.robots.franka.assets.FrankaPandaArm

.. autoclass:: embodichain.extensions.robots.franka.assets.FrankaRopePads

   The cable-wrap embodiment resolves the flat-pad model through
   ``FrankaRopePads/Panda/Fr3RopePadsV1.urdf``.

.. autofunction:: embodichain.extensions.robots.franka.rope_pads.apply_rope_pads

.. autofunction:: embodichain.extensions.robots.robotiq.two_finger.robotiq85_joint_positions


embodichain.extensions.robots.franka.rj45_assets
------------------------------------------------

Both replay backends use the same derived Franka, plug and socket models.
The Franka derivative retains the original joints and inertias and replaces
the finger geometry with the narrow jaws calibrated for the RJ45 cycle.
The fixture archive supplies the prepared GLB appearance and fixed socket
mount while preserving the plug's passive latch and collision geometry.
The fixture class is available from
:class:`embodichain.data.assets.task_assets.Rj45Fixture` and through the import
below.

.. currentmodule:: embodichain.extensions.robots.franka.rj45_assets

.. autosummary::

   FrankaRj45
   Rj45Fixture
   get_rj45_models

.. autoclass:: FrankaRj45

.. autoclass:: Rj45Fixture

.. autofunction:: get_rj45_models

.. currentmodule:: None


embodichain.extensions.robots.i2rt.yam
--------------------------------------

.. py:class:: embodichain.extensions.robots.i2rt.yam.YamI2rtCfg
   :no-index:

   Lazy model-level export of :class:`embodichain.extensions.robots.YamI2rtCfg`.

.. py:class:: embodichain.extensions.robots.i2rt.yam.cfg.YamI2rtCfg
   :no-index:

   Implementation of the dual-arm preset with source joint names and numerical
   arm solvers. Shared runtime fields follow ``RobotCfg``.

.. automethod:: embodichain.extensions.robots.i2rt.yam.cfg.YamI2rtCfg.from_dict

.. automethod:: embodichain.extensions.robots.i2rt.yam.cfg.YamI2rtCfg.build_pk_serial_chain


embodichain.extensions.robots.i2rt.yam.assets
---------------------------------------------

.. py:class:: embodichain.extensions.robots.i2rt.yam.assets.YamI2rt
   :no-index:

   Download the checked ``YamI2rtV1`` archive through the shared download/cache
   services, preserving its MIT license and conversion provenance.


embodichain.extensions.robots.the_robot_studio.so101
----------------------------------------------------

The model package exposes its configuration lazily; accessing asset definitions
does not import this configuration implementation.

.. py:class:: embodichain.extensions.robots.the_robot_studio.so101.SO101FollowerCfg
   :no-index:

   Lazy model-level export of :class:`embodichain.extensions.robots.SO101FollowerCfg`.


embodichain.extensions.robots.the_robot_studio.so101.assets
-----------------------------------------------------------

Model-owned download definitions preserve their asset IDs, archive checksums
and cache prefixes while using the shared core download and locking services.

.. py:class:: embodichain.extensions.robots.the_robot_studio.so101.assets.SO101FollowerAssets
   :no-index:

   Download the official follower URDF and its dependencies at a fixed revision.


.. py:class:: embodichain.extensions.robots.the_robot_studio.so101.assets.SO101FollowerVis
   :no-index:

   Download the SO101 follower with eight VisACD collision hulls for the fixed
   jaw and housing. The servo retains its own collider. Resolve the URDF with
   ``get_data_path("SO101FollowerVis/so101_new_calib.urdf")``.


embodichain.extensions.robots.tianji.marvin
-------------------------------------------

The model package exposes its configuration lazily; accessing asset definitions
does not import this configuration implementation.

.. py:class:: embodichain.extensions.robots.tianji.marvin.TianjiMarvinCfg
   :no-index:

   Lazy model-level export of :class:`embodichain.extensions.robots.TianjiMarvinCfg`.


embodichain.extensions.robots.tianji.marvin.assets
--------------------------------------------------

Model-owned download definitions preserve their asset IDs, archive checksums
and cache prefixes while using the shared core download and locking services.

.. py:class:: embodichain.extensions.robots.tianji.marvin.assets.TianjiMarvin
   :no-index:

   Dataset class for the Tianji Marvin robot.


embodichain.extensions.robots.universal_robots.assets
-----------------------------------------------------

Model-owned download definitions preserve their asset IDs, archive checksums
and cache prefixes while using the shared core download and locking services.

.. py:class:: embodichain.extensions.robots.universal_robots.assets.UniversalRobots
   :no-index:

   Dataset class for the Universal Robots.


embodichain.extensions.robots.sharpa.wave
-----------------------------------------

.. py:class:: embodichain.extensions.robots.SharpaWaveCfg
   :no-index:

   Standalone fixed-base Sharpa Wave 01, with left/right variants and 22
   independent joint commands. No serial-chain solver or single TCP is declared.

.. py:class:: embodichain.extensions.robots.sharpa.wave.SharpaWaveCfg
   :no-index:

   Model-local lazy export of :class:`embodichain.extensions.robots.SharpaWaveCfg`.

.. py:class:: embodichain.extensions.robots.sharpa.wave.cfg.SharpaWaveCfg
   :no-index:

   Implementation of the source-preserving standalone hand configuration.

.. automethod:: embodichain.extensions.robots.sharpa.wave.cfg.SharpaWaveCfg.from_dict

.. automethod:: embodichain.extensions.robots.sharpa.wave.cfg.SharpaWaveCfg.build_pk_serial_chain


embodichain.extensions.robots.wuji.hand
---------------------------------------

.. py:class:: embodichain.extensions.robots.WujiHandCfg
   :no-index:

   Standalone fixed-base Wuji Hand, with left/right variants and 20
   independent joint commands. No serial-chain solver or single TCP is declared.

.. py:class:: embodichain.extensions.robots.wuji.hand.WujiHandCfg
   :no-index:

   Model-local lazy export of :class:`embodichain.extensions.robots.WujiHandCfg`.

.. py:class:: embodichain.extensions.robots.wuji.hand.cfg.WujiHandCfg
   :no-index:

   Implementation of the source-preserving standalone hand configuration.

.. automethod:: embodichain.extensions.robots.wuji.hand.cfg.WujiHandCfg.from_dict

.. automethod:: embodichain.extensions.robots.wuji.hand.cfg.WujiHandCfg.build_pk_serial_chain


RoboParty presets and assets
----------------------------

The RoboParty presets use source joint names and position drives. See
:ref:`robot-roboto-origin`, :ref:`robot-roboparty-rp1` and
:ref:`robot-roboparty-rp-hand` for variant IDs and control groups.

.. py:class:: embodichain.extensions.robots.RoboPartyRPOCfg
   :no-index:

   Lazy public export of the 23-joint Roboto Origin configuration.

.. py:class:: embodichain.extensions.robots.RoboPartyRP1Cfg
   :no-index:

   Lazy public export of the RP1 configuration with four source variants.

.. py:class:: embodichain.extensions.robots.RoboPartyRPHandCfg
   :no-index:

   Lazy public export of the fixed-base RP Hand configuration.

.. py:class:: embodichain.extensions.robots.roboparty.rpo.RoboPartyRPOCfg
   :no-index:

   Model-local export of the Roboto Origin preset.

.. py:class:: embodichain.extensions.robots.roboparty.rp1.RoboPartyRP1Cfg
   :no-index:

   Model-local export of the RP1 preset.

.. py:class:: embodichain.extensions.robots.roboparty.rp_hand.RoboPartyRPHandCfg
   :no-index:

   Model-local export of the standalone RP Hand preset.

.. py:class:: embodichain.extensions.robots.roboparty.rpo.cfg.RoboPartyRPOCfg

   Floating-base RPO with 23 joints in the ``locomotion`` group and source
   effort and velocity limits.

.. py:class:: embodichain.extensions.robots.roboparty.rp1.cfg.RoboPartyRP1Cfg

   Floating-base RP1. The ``model`` field selects ``28dof``, ``24dof``,
   ``hand``, or ``hand_fixed``.

.. autofunction:: embodichain.extensions.robots.roboparty.rp1.retargeting.retarget_g1_library

.. py:class:: embodichain.extensions.robots.roboparty.rp_hand.cfg.RoboPartyRPHandCfg

   Fixed-base RP Hand. The ``side`` field selects ``left`` or ``right``.
   The ``eef`` group contains the six independent finger commands.

.. autoclass:: embodichain.extensions.robots.roboparty.rpo.assets.RoboPartyRPO

.. autoclass:: embodichain.extensions.robots.roboparty.rp1.assets.RoboPartyRP1

.. autoclass:: embodichain.extensions.robots.roboparty.rp_hand.assets.RoboPartyRPHand

X-Humanoid
----------

See :ref:`robot-tiangong3` and :ref:`robot-tianyi2-pro`
for the published PBR archives and default control parts.

.. py:class:: embodichain.extensions.robots.XHumanoidTianyi2ProCfg

.. py:class:: embodichain.extensions.robots.x_humanoid.tianyi2_pro.XHumanoidTianyi2ProCfg

.. py:class:: embodichain.extensions.robots.x_humanoid.tianyi2_pro.cfg.XHumanoidTianyi2ProCfg

   Tianyi 2.0 Pro preset with a fixed wheeled base and native wrist FK/IK.
   Call ``from_dict({})`` to load the published archive and build the defaults.

.. py:class:: embodichain.extensions.robots.XHumanoidTiangong3Cfg

.. py:class:: embodichain.extensions.robots.x_humanoid.tiangong3.XHumanoidTiangong3Cfg

.. py:class:: embodichain.extensions.robots.x_humanoid.tiangong3.cfg.XHumanoidTiangong3Cfg

   Tiangong 3.0 V3 preset with a fixed pelvis and per-arm FK/IK at the
   native TCP frames. Call ``from_dict({})`` to build the defaults.

.. autoclass:: embodichain.extensions.robots.x_humanoid.tianyi2_pro.assets.XHumanoidTianyi2Pro

.. autoclass:: embodichain.extensions.robots.x_humanoid.tiangong3.assets.XHumanoidTiangong3


Industrial and collaborative arms
---------------------------------

Each configuration exposes an ``arm`` control group and a numerical kinematic
chain.

.. py:class:: embodichain.extensions.robots.ABBIRB1200Cfg

.. py:class:: embodichain.extensions.robots.abb.irb.ABBIRB1200Cfg

   See :ref:`ABB IRB 1200-5/0.9 <robot-abb-irb-1200>` for the
   ``ABBIRB1200`` preset and preview command.

.. py:class:: embodichain.extensions.robots.ABBIRB2600Cfg

.. py:class:: embodichain.extensions.robots.abb.irb.ABBIRB2600Cfg

   See :ref:`ABB IRB 2600-12/1.65 <robot-abb-irb-2600>` for the
   ``ABBIRB2600`` preset and preview command.

.. py:class:: embodichain.extensions.robots.Diana7Cfg

.. py:class:: embodichain.extensions.robots.agile_robots.diana7.Diana7Cfg

   See :ref:`Agile Robots Diana 7 <robot-agile-diana-7>` for the
   ``Diana7`` preset and preview command.

.. py:class:: embodichain.extensions.robots.AuboI5Cfg

.. py:class:: embodichain.extensions.robots.aubo.i5.AuboI5Cfg

   See :ref:`AUBO i5 <robot-aubo-i5>` for the
   ``AuboI5`` preset and preview command.

.. py:class:: embodichain.extensions.robots.FanucM20iACfg

.. py:class:: embodichain.extensions.robots.fanuc.arms.FanucM20iACfg

   See :ref:`FANUC M-20iA <robot-fanuc-m20ia>` for the
   ``FanucM20iA`` preset and preview command.

.. py:class:: embodichain.extensions.robots.FanucR2000iCCfg

.. py:class:: embodichain.extensions.robots.fanuc.arms.FanucR2000iCCfg

   See :ref:`FANUC R-2000iC/165F <robot-fanuc-r2000ic>` for the
   ``FanucR2000iC`` preset and preview command.

.. py:class:: embodichain.extensions.robots.HansE05Cfg

.. py:class:: embodichain.extensions.robots.hans_robot.elfin.HansE05Cfg

   See :ref:`Han's Robot Elfin E05 <robot-elfin>` for the
   ``HansE05`` preset and preview command.

.. py:class:: embodichain.extensions.robots.HansE10Cfg

.. py:class:: embodichain.extensions.robots.hans_robot.elfin.HansE10Cfg

   See :ref:`Han's Robot Elfin E10 <robot-elfin>` for the
   ``HansE10`` preset and preview command.

.. py:class:: embodichain.extensions.robots.KukaKR6R700Cfg

.. py:class:: embodichain.extensions.robots.kuka.kr6.KukaKR6R700Cfg

   See :ref:`KUKA KR 6 R700 sixx <robot-kuka-kr6>` for the
   ``KukaKR6R700`` preset and preview command.

.. py:class:: embodichain.extensions.robots.KukaKR6R900Cfg

.. py:class:: embodichain.extensions.robots.kuka.kr6.KukaKR6R900Cfg

   See :ref:`KUKA KR 6 R900 sixx <robot-kuka-kr6>` for the
   ``KukaKR6R900`` preset and preview command.

.. py:class:: embodichain.extensions.robots.RokaeSR3Cfg

.. py:class:: embodichain.extensions.robots.rokae.sr.RokaeSR3Cfg

   See :ref:`ROKAE SR3 <robot-rokae-sr>` for the
   ``RokaeSR3`` preset and preview command.

.. py:class:: embodichain.extensions.robots.RokaeSR5Cfg

.. py:class:: embodichain.extensions.robots.rokae.sr.RokaeSR5Cfg

   See :ref:`ROKAE SR5 <robot-rokae-sr>` for the
   ``RokaeSR5`` preset and preview command.

.. py:class:: embodichain.extensions.robots.MotomanGP7Cfg

.. py:class:: embodichain.extensions.robots.yaskawa_motoman.gp.MotomanGP7Cfg

   See :ref:`Yaskawa Motoman GP7 <robot-motoman-gp>` for the
   ``MotomanGP7`` preset and preview command.

.. py:class:: embodichain.extensions.robots.MotomanGP12Cfg

.. py:class:: embodichain.extensions.robots.yaskawa_motoman.gp.MotomanGP12Cfg

   See :ref:`Yaskawa Motoman GP12 <robot-motoman-gp>` for the
   ``MotomanGP12`` preset and preview command.


Humanoids and mobile bases
--------------------------

.. py:class:: embodichain.extensions.robots.UnitreeH1Cfg

.. py:class:: embodichain.extensions.robots.unitree.h1.UnitreeH1Cfg

   Load the 19-joint H1 with a fixed pelvis. For the floating-base H1-2, select
   ``UnitreeH1_2``.
   See :ref:`Unitree H1 <robot-unitree-h1>` for the
   ``UnitreeH1`` preset and preview command.

.. py:class:: embodichain.extensions.robots.RainbowY1Cfg

.. py:class:: embodichain.extensions.robots.rainbow_robotics.y1.RainbowY1Cfg

   Control the torso, head, arms and grippers of the RB-Y1 with a fixed chassis.
   See :ref:`Rainbow Robotics RB-Y1 <robot-rainbow-y1>` for the
   ``RainbowY1`` preset and preview command.

.. py:class:: embodichain.extensions.robots.RidgeBackCfg

.. py:class:: embodichain.extensions.robots.clearpath.ridgeback.RidgeBackCfg

   Load the Ridgeback chassis as a root body. The source model has no actuated
   wheels.
   See :ref:`Clearpath Robotics Ridgeback <robot-ridgeback>` for the
   ``RidgeBack`` preset and preview command.


Standalone dexterous hands
--------------------------

Use the ``eef`` control group to command the fingers.

.. py:class:: embodichain.extensions.robots.InspireHandCfg

.. py:class:: embodichain.extensions.robots.inspire.hand.cfg.InspireHandCfg

   Select the right hand by default or request the ``left`` variant. Each hand
   exposes 12 independent commands.
   See :ref:`INSPIRE Hand <robot-inspire-hand>` for the
   ``InspireHand`` preset and preview command.

.. py:class:: embodichain.extensions.robots.LeapHandCfg

.. py:class:: embodichain.extensions.robots.leap_hand.hand.LeapHandCfg

   Load the 16-joint LEAP hand from the cube face-turn asset bundle.
   See :ref:`LEAP Hand <robot-leap-hand>` for the
   ``LeapHand`` preset and preview command.

.. py:class:: embodichain.extensions.robots.ShadowHandCfg

.. py:class:: embodichain.extensions.robots.shadow_robot.hand.ShadowHandCfg

   Load the 24-joint Shadow Hand from the pen manipulation asset bundle.
   See :ref:`Shadow Robot Dexterous Hand <robot-shadow-hand>` for the
   ``ShadowHand`` preset and preview command.


Joint-controlled parallel grippers
----------------------------------

Use the ``eef`` control group for joint commands. For calibrated jaw widths and
mounting transforms, see :doc:`/guides/parallel_jaw_grippers`.

.. py:class:: embodichain.extensions.robots.AgxGripperCfg

.. py:class:: embodichain.extensions.robots.agilex.agx_gripper.cfg.AgxGripperCfg

   See :ref:`AgileX AGX Gripper <robot-agilex-agx-gripper>` for the
   ``AgxGripper`` preset and preview command.

.. py:class:: embodichain.extensions.robots.CobotMagicV70Cfg

.. py:class:: embodichain.extensions.robots.agilex.cobotmagic.gripper.v70.CobotMagicV70Cfg

   See :ref:`AgileX CobotMagic V70 <robot-cobotmagic-v70>` for the
   ``CobotMagicV70`` preset and preview command.

.. py:class:: embodichain.extensions.robots.ChangingTekCTM2F110Cfg

.. py:class:: embodichain.extensions.robots.changingtek.ctm2f110.cfg.ChangingTekCTM2F110Cfg

   See :ref:`ChangingTek CTM2F110 <robot-changingtek-ctm2f110>` for the
   ``ZH_CTM2F110`` preset and preview command.

.. py:class:: embodichain.extensions.robots.DHAG95Cfg

.. py:class:: embodichain.extensions.robots.dh_robotics.ag95.cfg.DHAG95Cfg

   See :ref:`DH-Robotics AG95 <robot-dh-ag95>` for the
   ``DH_AG95`` preset and preview command.

.. py:class:: embodichain.extensions.robots.DHPGC14050Cfg

.. py:class:: embodichain.extensions.robots.dh_robotics.pgc_140_50.cfg.DHPGC14050Cfg

   See :ref:`DH-Robotics PGC-140-50 <robot-dh-pgc-140-50>` for the
   ``DH_PGC_140_50`` preset and preview command.

.. py:class:: embodichain.extensions.robots.DHPGC14050MCfg

.. py:class:: embodichain.extensions.robots.dh_robotics.pgc_140_50.cfg.DHPGC14050MCfg

   See :ref:`DH-Robotics PGC-140-50-M <robot-dh-pgc-140-50-m>` for the
   ``DH_PGC_140_50_M`` preset and preview command.

.. py:class:: embodichain.extensions.robots.WheelTecFA2FCfg

.. py:class:: embodichain.extensions.robots.wheeltec.fa2f.cfg.WheelTecFA2FCfg

   See :ref:`WHEELTEC FA2F <robot-wheeltec-fa2f>` for the
   ``WheelTecFA2F`` preset and preview command.
