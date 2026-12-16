# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

"""Built-in atomic skill primitive implementations."""

from __future__ import annotations

from ..core import AtomicSkill
from .execute_demo_skill import DemoSkillGoal, ExecuteDemoSkill
from .axis_align import AxisAlign, AxisAlignGoal, AxisAlignOptions
from .coordinated_pickment import (
    CoordinatedPickGoal,
    CoordinatedPickment,
    CoordinatedPickmentOptions,
)
from .coordinated_placement import (
    CoordinatedPlacement,
    CoordinatedPlacementGoal,
    CoordinatedPlacementOptions,
)
from .hand_over import HandOver, HandOverGoal, HandOverMotionGoal, HandOverOptions
from .move_end_effector import (
    EndEffectorPoseGoal,
    MoveEndEffector,
    MoveEndEffectorOptions,
)
from .move_held_object import (
    HeldObjectPoseGoal,
    MoveHeldObject,
    MoveHeldObjectOptions,
)
from .observed_cartesian import (
    ObservedCartesianControl,
    ObservedCartesianGoal,
    ResolvedCartesianFeedback,
    CartesianFeedbackSource,
)
from .move_joints import (
    JointPositionGoal,
    MoveJoints,
    MoveJointsOptions,
    ObservedJointTrajectory,
    ObservedJointTrajectorySource,
)
from .open_door import OpenDoor, OpenDoorGoal, OpenDoorOptions
from .pick_up import (
    ContactPickUpGoal,
    ContactGraspGoal,
    GraspGoal,
    PickUp,
    PickUpMotionGoal,
    PickUpOptions,
)
from .place import ContactPlaceGoal, AssembleGoal, Place, PlaceGoal, PlaceOptions
from .press import (
    Press,
    PressGoal,
    PressOptions,
    PressPlanningRecovery,
    validate_press_extra_distance,
)
from .push_object import (
    PushObject,
    PushObjectGoal,
    PushObjectOptions,
    PushObjectToolCalibration,
)
from .pour import Pour, PourGoal, PourOptions, PourTarget
from .slide import (
    Slide,
    SlideGoal,
    SlideMotionGoal,
    SlideJointTarget,
    SlideOptions,
)
from .twist import Twist, TwistGoal, TwistMotionGoal, TwistOptions

BUILTIN_SKILL_TYPES: tuple[type[AtomicSkill], ...] = (
    ExecuteDemoSkill,
    ObservedCartesianControl,
    MoveEndEffector,
    MoveJoints,
    PickUp,
    AxisAlign,
    MoveHeldObject,
    Place,
    Pour,
    PushObject,
    Press,
    Slide,
    OpenDoor,
    Twist,
    CoordinatedPickment,
    CoordinatedPlacement,
    HandOver,
)
"""Built-in action implementations instantiated once per action engine."""

__all__ = [
    "ObservedCartesianControl",
    "ObservedCartesianGoal",
    "ResolvedCartesianFeedback",
    "CartesianFeedbackSource",
    "DemoSkillGoal",
    "ExecuteDemoSkill",
    "AssembleGoal",
    "AxisAlign",
    "AxisAlignGoal",
    "AxisAlignOptions",
    "BUILTIN_SKILL_TYPES",
    "CoordinatedPickGoal",
    "CoordinatedPickment",
    "CoordinatedPickmentOptions",
    "CoordinatedPlacement",
    "CoordinatedPlacementGoal",
    "CoordinatedPlacementOptions",
    "EndEffectorPoseGoal",
    "ContactGraspGoal",
    "ContactPickUpGoal",
    "ContactPlaceGoal",
    "GraspGoal",
    "PickUpMotionGoal",
    "HandOver",
    "HandOverGoal",
    "HandOverMotionGoal",
    "HandOverOptions",
    "HeldObjectPoseGoal",
    "JointPositionGoal",
    "MoveEndEffector",
    "MoveEndEffectorOptions",
    "MoveHeldObject",
    "MoveHeldObjectOptions",
    "MoveJoints",
    "MoveJointsOptions",
    "ObservedJointTrajectory",
    "ObservedJointTrajectorySource",
    "OpenDoor",
    "OpenDoorGoal",
    "OpenDoorOptions",
    "PickUp",
    "PickUpOptions",
    "Place",
    "PlaceGoal",
    "PlaceOptions",
    "Pour",
    "PourGoal",
    "PourOptions",
    "PourTarget",
    "Press",
    "PressGoal",
    "PressOptions",
    "PressPlanningRecovery",
    "validate_press_extra_distance",
    "PushObject",
    "PushObjectGoal",
    "PushObjectOptions",
    "PushObjectToolCalibration",
    "Slide",
    "SlideGoal",
    "SlideMotionGoal",
    "SlideJointTarget",
    "SlideOptions",
    "Twist",
    "TwistGoal",
    "TwistMotionGoal",
    "TwistOptions",
]
