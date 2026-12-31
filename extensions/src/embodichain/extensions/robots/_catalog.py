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

"""Official robot IDs and UR variant presets; no runtime imports."""

from __future__ import annotations

from itertools import product

_CONFIG_CLASSES = {
    "AgibotG2": "embodichain.extensions.robots.agibot.g2:AgibotG2Cfg",
    "AgibotG1": "embodichain.extensions.robots.agibot.g1:AgibotG1Cfg",
    "YamI2rt": "embodichain.extensions.robots.i2rt.yam:YamI2rtCfg",
    "UnitreeGo1": "embodichain.extensions.robots.unitree.go1:UnitreeGo1Cfg",
    "UnitreeGo2": "embodichain.extensions.robots.unitree.go2:UnitreeGo2Cfg",
    "UnitreeG1": "embodichain.extensions.robots.unitree.g1:UnitreeG1Cfg",
    "UnitreeH1_2": "embodichain.extensions.robots.unitree.h1_2:UnitreeH12Cfg",
    "ANYmalC": "embodichain.extensions.robots.anybotics.anymal_c:ANYmalCCfg",
    "MicroDuck": "embodichain.extensions.robots.pollen_robotics.microduck:MicroDuckCfg",
    "RoboPartyRPO": "embodichain.extensions.robots.roboparty.rpo:RoboPartyRPOCfg",
    "RoboPartyRP1": "embodichain.extensions.robots.roboparty.rp1:RoboPartyRP1Cfg",
    "RoboPartyRPHand": "embodichain.extensions.robots.roboparty.rp_hand:RoboPartyRPHandCfg",
    "XHumanoidTianyi2Pro": "embodichain.extensions.robots.x_humanoid.tianyi2_pro:XHumanoidTianyi2ProCfg",
    "XHumanoidTiangong3": "embodichain.extensions.robots.x_humanoid.tiangong3:XHumanoidTiangong3Cfg",
    "ARX5": "embodichain.extensions.robots.arx.arx5:ARX5Cfg",
    "AlohaMini": "embodichain.extensions.robots.alohamini.aloha_mini:AlohaMiniCfg",
    "TianjiMarvin": "embodichain.extensions.robots.tianji.marvin:TianjiMarvinCfg",
    "DexforceH1": "embodichain.extensions.robots.dexforce.h1:DexforceH1Cfg",
    "DexforceW1": "embodichain.extensions.robots.dexforce.w1:DexforceW1Cfg",
    "CobotMagic": "embodichain.extensions.robots.agilex.cobotmagic:CobotMagicCfg",
    "AgilexPiperX": "embodichain.extensions.robots.agilex.piper_x:AgilexPiperXCfg",
    "AgilexNero": "embodichain.extensions.robots.agilex.nero:AgilexNeroCfg",
    "Franka": "embodichain.extensions.robots.franka.cfg:FrankaCfg",
    "FrankaPanda": "embodichain.extensions.robots.franka.panda:FrankaPandaCfg",
    "FlexivRizon4S": "embodichain.extensions.robots.flexiv.rizon4s:FlexivRizon4SCfg",
    "URRobot": "embodichain.extensions.robots.universal_robots.ur_robot:URRobotCfg",
    "SO101Follower": "embodichain.extensions.robots.the_robot_studio.so101:SO101FollowerCfg",
    "BrainCoRevo1": "embodichain.extensions.robots.brainco.revo1:BrainCoRevo1Cfg",
    "SharpaWave": "embodichain.extensions.robots.sharpa.wave:SharpaWaveCfg",
    "WujiHand": "embodichain.extensions.robots.wuji.hand:WujiHandCfg",
}

_DEFAULT_CONTROL_INFO = {
    "AgibotG2": {
        "dof": 32,
        "control_parts": {
            "torso": 5,
            "head": 3,
            "chassis_steering": 4,
            "chassis_wheels": 4,
            "left_arm": 7,
            "right_arm": 7,
            "left_eef": 8,
            "right_eef": 8,
        },
    },
    "AgibotG1": {
        "dof": 20,
        "control_parts": {
            "torso": 2,
            "head": 2,
            "left_arm": 7,
            "right_arm": 7,
            "left_eef": 1,
            "right_eef": 1,
        },
    },
    "YamI2rt": {
        "dof": 16,
        "control_parts": {"right_arm": 6, "left_arm": 6, "right_eef": 2, "left_eef": 2},
    },
    "UnitreeGo1": {"dof": 12, "control_parts": {"locomotion": 12}},
    "UnitreeGo2": {"dof": 12, "control_parts": {"locomotion": 12}},
    "UnitreeG1": {"dof": 29, "control_parts": {"locomotion": 29}},
    "UnitreeH1_2": {"dof": 27, "control_parts": {"locomotion": 27}},
    "RoboPartyRPO": {"dof": 23, "control_parts": {"locomotion": 23}},
    "RoboPartyRP1": {"dof": 28, "control_parts": {"locomotion": 28}},
    "RoboPartyRPHand": {"dof": 6, "control_parts": {"eef": 6}},
    "XHumanoidTianyi2Pro": {
        "dof": 21,
        "control_parts": {"torso": 4, "head": 3, "left_arm": 7, "right_arm": 7},
    },
    "XHumanoidTiangong3": {
        "dof": 31,
        "control_parts": {
            "left_leg": 6,
            "right_leg": 6,
            "waist": 3,
            "head": 2,
            "left_arm": 7,
            "right_arm": 7,
        },
    },
    "ANYmalC": {"dof": 12, "control_parts": {"locomotion": 12}},
    "MicroDuck": {"dof": 14, "control_parts": {"locomotion": 14}},
    "ARX5": {"dof": 8, "control_parts": {"arm": 6, "eef": 2}},
    "AlohaMini": {
        "dof": 15,
        "control_parts": {
            "left_arm": 6,
            "right_arm": 6,
            "left_eef": 1,
            "right_eef": 1,
            "torso": 1,
        },
    },
    "TianjiMarvin": {
        "dof": 16,
        "control_parts": {
            "left_arm": 7,
            "right_arm": 7,
            "left_eef": 2,
            "right_eef": 2,
        },
    },
    "DexforceH1": {
        "dof": 31,
        "control_parts": {
            "waist": 3,
            "left_leg": 6,
            "right_leg": 6,
            "left_arm": 7,
            "right_arm": 7,
            "head": 2,
        },
    },
    "DexforceW1": {
        "dof": 32,
        "control_parts": {
            "torso": 4,
            "head": 2,
            "left_arm": 7,
            "right_arm": 7,
            "dual_arm": 14,
            "left_eef": 6,
            "right_eef": 6,
            "full_body": 20,
        },
    },
    "CobotMagic": {
        "dof": 14,
        "control_parts": {
            "left_arm": 6,
            "left_eef": 2,
            "right_arm": 6,
            "right_eef": 2,
        },
    },
    "AgilexPiperX": {"dof": 6, "control_parts": {"arm": 6}},
    "AgilexNero": {"dof": 7, "control_parts": {"arm": 7}},
    "Franka": {"dof": 7, "control_parts": {"arm": 7}},
    "FrankaPanda": {"dof": 7, "control_parts": {"arm": 7}},
    "URRobot": {"dof": 6, "control_parts": {"arm": 6}},
    "SO101Follower": {"dof": 6, "control_parts": {"arm": 5, "eef": 1}},
    "FlexivRizon4S": {"dof": 7, "control_parts": {"arm": 7}},
    "BrainCoRevo1": {"dof": 6, "control_parts": {"eef": 6}},
    "SharpaWave": {"dof": 22, "control_parts": {"eef": 22}},
    "WujiHand": {"dof": 20, "control_parts": {"eef": 20}},
}

_RP_HAND_MIMICS = {
    side: {
        f"{prefix}_finger{follower}": f"{prefix}_finger{leader}"
        for follower, leader in ((13, 12), (22, 21), (32, 31), (42, 41), (52, 51))
    }
    for side, prefix in (("left", "lh"), ("right", "rh"))
}

_MIMIC_JOINTS = {
    "RoboPartyRPO": {},
    "RoboPartyRP1": {},
    "RoboPartyRPHand": _RP_HAND_MIMICS["right"],
    "XHumanoidTianyi2Pro": {},
    "XHumanoidTiangong3": {},
    "AgibotG2": {
        f"idx{offset+index}_gripper_{side}_{name}": f"idx{offset+1}_gripper_{side}_inner_joint1"
        for side, offset in (("l", 30), ("r", 70))
        for index, name in (
            (2, "inner_joint3"),
            (3, "inner_joint4"),
            (9, "inner_joint0"),
            (11, "outer_joint1"),
            (12, "outer_joint3"),
            (13, "outer_joint4"),
            (19, "outer_joint0"),
        )
    },
    "AgibotG1": {
        "idx31_gripper_l_inner_joint1": "idx41_gripper_l_outer_joint1",
        "idx33_gripper_l_inner_joint4": "idx31_gripper_l_inner_joint1",
        "idx43_gripper_l_outer_joint4": "idx41_gripper_l_outer_joint1",
        "idx71_gripper_r_inner_joint1": "idx81_gripper_r_outer_joint1",
        "idx73_gripper_r_inner_joint4": "idx71_gripper_r_inner_joint1",
        "idx83_gripper_r_outer_joint4": "idx81_gripper_r_outer_joint1",
    },
    "AlohaMini": {},
    "TianjiMarvin": {
        "LEFT_HAND_FINGER_2": "LEFT_HAND_FINGER_1",
        "RIGHT_HAND_FINGER_2": "RIGHT_HAND_FINGER_1",
    },
    "DexforceW1": {
        f"{side}_{finger}_PIP": f"{side}_HAND_{finger}"
        for side in ("LEFT", "RIGHT")
        for finger in ("INDEX", "MIDDLE", "RING", "PINKY")
    },
    "CobotMagic": {
        "left_joint8": "left_joint7",
        "right_joint8": "right_joint7",
    },
    "Franka": {},
    "FrankaPanda": {},
    "URRobot": {},
}
_CONTROL_PART_MIMICS = {
    "AgibotG2": {
        f"{side}_eef": tuple(
            joint for joint in _MIMIC_JOINTS["AgibotG2"] if f"gripper_{label}_" in joint
        )
        for side, label in (("left", "l"), ("right", "r"))
    },
    "TianjiMarvin": {
        "left_eef": ("LEFT_HAND_FINGER_2",),
        "right_eef": ("RIGHT_HAND_FINGER_2",),
    },
    "CobotMagic": {"left_eef": ("left_joint8",), "right_eef": ("right_joint8",)},
    "Franka": {},
    "FrankaPanda": {},
}

_CLASSIFICATION = {
    "AgibotG2": ("agibot", "wheeled_humanoid", 2),
    "AgibotG1": ("agibot", "wheeled_humanoid", 2),
    "YamI2rt": ("i2rt", "fixed_manipulator", 2),
    "UnitreeGo1": ("unitree", "quadruped", 0),
    "UnitreeGo2": ("unitree", "quadruped", 0),
    "UnitreeG1": ("unitree", "bipedal_humanoid", 2),
    "UnitreeH1_2": ("unitree", "bipedal_humanoid", 2),
    "ANYmalC": ("anybotics", "quadruped", 0),
    "MicroDuck": ("pollen_robotics", "biped", 0),
    "RoboPartyRPO": ("roboparty", "bipedal_humanoid", 2),
    "RoboPartyRP1": ("roboparty", "bipedal_humanoid", 2),
    "RoboPartyRPHand": ("roboparty", "dexterous_hand", 0),
    "XHumanoidTianyi2Pro": ("x_humanoid", "wheeled_humanoid", 2),
    "XHumanoidTiangong3": ("x_humanoid", "bipedal_humanoid", 2),
    "ARX5": ("arx", "fixed_manipulator", 1),
    "AlohaMini": (None, "wheeled_manipulator", 2),
    "TianjiMarvin": ("tianji", "fixed_manipulator", 2),
    "DexforceH1": ("dexforce", "bipedal_humanoid", 2),
    "DexforceW1": ("dexforce", "wheeled_humanoid", 2),
    "CobotMagic": ("agilex", "fixed_manipulator", 2),
    "AgilexPiperX": ("agilex", "fixed_manipulator", 1),
    "AgilexNero": ("agilex", "fixed_manipulator", 1),
    "Franka": ("franka", "fixed_manipulator", 1),
    "FrankaPanda": ("franka", "fixed_manipulator", 1),
    "FlexivRizon4S": ("flexiv", "fixed_manipulator", 1),
    "URRobot": ("universal_robots", "fixed_manipulator", 1),
    "SO101Follower": ("the_robot_studio", "fixed_manipulator", 1),
    "BrainCoRevo1": ("BrainCo", "dexterous_hand", 0),
    "SharpaWave": ("sharpa", "dexterous_hand", 0),
    "WujiHand": ("wuji", "dexterous_hand", 0),
}

ROBOT_CONFIGS = {
    name: {
        "class_path": class_path,
        **dict(zip(("vendor", "morphology", "arm_count"), _CLASSIFICATION[name])),
        **_DEFAULT_CONTROL_INFO.get(name, {}),
        "mimic_joints": _MIMIC_JOINTS.get(name, {}),
        "control_part_mimics": _CONTROL_PART_MIMICS.get(name, {}),
        "supports_dual_arm": name in ("Franka", "FrankaPanda", "URRobot"),
    }
    for name, class_path in _CONFIG_CLASSES.items()
}

ROBOT_CONFIGS["DexforceH1"].update(
    variants={
        appearance: {
            **_DEFAULT_CONTROL_INFO["DexforceH1"],
            "defaults": {"appearance": appearance},
        }
        for appearance in ("yellow", "white")
    },
    default_variant="yellow",
)


_W1_VERSIONS = ("v021", "v022", "v025", "v030")
_W1_HANDS = {
    "BRAINCO_HAND": ("BrainCo", 6, 6),
    "DH_PGC_GRIPPER": ("DH_PGC", 2, 1),
    "DH_PGC_GRIPPER_M": ("DH_PGC_M", 2, 1),
}


def _w1_variant_profile(
    version: str, hands: tuple[str, str] | None
) -> dict[str, object]:
    """Describe W1 body/hand defaults without loading configuration classes."""
    parts: dict[str, int] = {
        name: count
        for name, count in _DEFAULT_CONTROL_INFO["DexforceW1"]["control_parts"].items()
        if name not in ("left_eef", "right_eef")
    }
    defaults: dict[str, object] = {"version": version}
    dof = 20
    mimics: dict[str, str] = {}
    part_mimics: dict[str, tuple[str, ...]] = {}
    if hands is None:
        defaults["with_default_eef"] = False
    else:
        defaults["hand_types"] = dict(zip(("left", "right"), hands))
        defaults["hand_versions"] = {"left": "v021", "right": "v021"}
        for side, brand in zip(("left", "right"), hands):
            _label, count, independent = _W1_HANDS[brand]
            parts[f"{side}_eef"] = count
            dof += independent
            prefix = side.upper()
            if brand == "BRAINCO_HAND":
                mimics.update(
                    {
                        f"{prefix}_{finger}_PIP": f"{prefix}_HAND_{finger}"
                        for finger in ("INDEX", "MIDDLE", "RING", "PINKY")
                    }
                )
            else:
                suffix = "_JOINT" if brand == "DH_PGC_GRIPPER" else ""
                follower = f"{prefix}_FINGER2{suffix}"
                mimics[follower] = f"{prefix}_FINGER1{suffix}"
                part_mimics[f"{side}_eef"] = (follower,)
    return {
        "dof": dof,
        "control_parts": parts,
        "mimic_joints": mimics,
        "control_part_mimics": part_mimics,
        "defaults": defaults,
    }


_W1_VARIANTS: dict[str, dict[str, object]] = {}
for _version in _W1_VERSIONS:
    if _version == "v030":
        _W1_VARIANTS[f"{_version}/bare"] = _w1_variant_profile(_version, None)
        continue
    for _left, _right in product(_W1_HANDS, repeat=2):
        if (_left == "BRAINCO_HAND") != (_right == "BRAINCO_HAND"):
            continue
        _left_label = _W1_HANDS[_left][0]
        _right_label = _W1_HANDS[_right][0]
        _label = _left_label if _left == _right else f"L={_left_label},R={_right_label}"
        _W1_VARIANTS[f"{_version}/{_label}"] = _w1_variant_profile(
            _version, (_left, _right)
        )
    _W1_VARIANTS[f"{_version}/bare"] = _w1_variant_profile(_version, None)
ROBOT_CONFIGS["DexforceW1"].update(
    variants=_W1_VARIANTS, default_variant="v021/BrainCo"
)

_UR_VARIANTS = {
    variant: {
        **_DEFAULT_CONTROL_INFO["URRobot"],
        "mimic_joints": {},
        "control_part_mimics": {},
        "supports_dual_arm": True,
        "defaults": {"robot_type": variant},
    }
    for variant in ("ur3", "ur3e", "ur5", "ur5e", "ur10", "ur10e")
}
ROBOT_CONFIGS["URRobot"].update(variants=_UR_VARIANTS, default_variant="ur10")

# Native side-specific metadata remains cheap to enumerate without loading cfg.
_REVO1_VARIANTS = {
    side: {
        **_DEFAULT_CONTROL_INFO["BrainCoRevo1"],
        "defaults": {"side": side},
        "control_part_mimics": {},
        "supports_dual_arm": False,
        "mimic_joints": {
            f"{side.upper()}_{finger}_PIP": f"{side.upper()}_HAND_{finger}"
            for finger in ("INDEX", "MIDDLE", "RING", "PINKY")
        },
    }
    for side in ("left", "right")
}
ROBOT_CONFIGS["BrainCoRevo1"].update(
    defaults={"side": "right"},
    mimic_joints=_REVO1_VARIANTS["right"]["mimic_joints"],
    variants=_REVO1_VARIANTS,
    default_variant="right",
)
for _variant, _profile in _UR_VARIANTS.items():
    ROBOT_CONFIGS[_variant] = {
        "class_path": _CONFIG_CLASSES["URRobot"],
        **_profile,
        **dict(zip(("vendor", "morphology", "arm_count"), _CLASSIFICATION["URRobot"])),
        "variant_of": "URRobot",
    }


ROBOT_CONFIGS["Franka"].update(
    variants={
        model: {
            **_DEFAULT_CONTROL_INFO["Franka"],
            "defaults": {"arm_model": model},
            "supports_dual_arm": model == "fr3",
        }
        for model in ("fr3", "panda")
    },
    default_variant="fr3",
)
ROBOT_CONFIGS["FrankaPanda"]["variant_of"] = "Franka"


ROBOT_CONFIGS["SharpaWave"].update(
    defaults={"side": "right"},
    default_variant="right",
    variants={
        side: {
            **_DEFAULT_CONTROL_INFO["SharpaWave"],
            "defaults": {"side": side},
            "supports_dual_arm": False,
        }
        for side in ("left", "right")
    },
)


ROBOT_CONFIGS["WujiHand"].update(
    defaults={"side": "right"},
    default_variant="right",
    variants={
        side: {
            **_DEFAULT_CONTROL_INFO["WujiHand"],
            "defaults": {"side": side},
            "supports_dual_arm": False,
        }
        for side in ("left", "right")
    },
)

ROBOT_CONFIGS["RoboPartyRP1"].update(
    defaults={"model": "28dof"},
    default_variant="28dof",
    variants={
        "28dof": {
            **_DEFAULT_CONTROL_INFO["RoboPartyRP1"],
            "defaults": {"model": "28dof"},
        },
        "24dof": {
            "dof": 24,
            "control_parts": {"locomotion": 24},
            "defaults": {"model": "24dof"},
        },
        "hand": {
            "dof": 40,
            "control_parts": {"locomotion": 28, "left_eef": 6, "right_eef": 6},
            "mimic_joints": {**_RP_HAND_MIMICS["left"], **_RP_HAND_MIMICS["right"]},
            "defaults": {"model": "hand"},
        },
        "hand_fixed": {
            **_DEFAULT_CONTROL_INFO["RoboPartyRP1"],
            "defaults": {"model": "hand_fixed"},
        },
    },
)

ROBOT_CONFIGS["RoboPartyRPHand"].update(
    defaults={"side": "right"},
    default_variant="right",
    variants={
        side: {
            **_DEFAULT_CONTROL_INFO["RoboPartyRPHand"],
            "mimic_joints": mimics,
            "defaults": {"side": side},
        }
        for side, mimics in _RP_HAND_MIMICS.items()
    },
)


# Concrete hand defaults share the existing robot entry-point catalog.
ROBOT_CONFIGS["SO101Follower"][
    "description_path"
] = "embodichain.extensions.robots.the_robot_studio.so101._gripper_defaults:get_gripper_defaults"
ROBOT_CONFIGS["FrankaPandaHand"] = {
    "class_path": "embodichain.extensions.robots.franka.hand.cfg:FrankaPandaHandCfg",
    "description_path": "embodichain.extensions.robots.franka.hand._gripper_defaults:get_gripper_defaults",
    "vendor": "franka",
    "morphology": "parallel_gripper",
    "arm_count": 0,
    "control_parts": {"eef": 2},
    "supports_dual_arm": False,
}
ROBOT_CONFIGS["DHPGI14080"] = {
    "class_path": "embodichain.extensions.robots.dh_robotics.pgi_140_80.cfg:DHPGI14080Cfg",
    "description_path": "embodichain.extensions.robots.dh_robotics.pgi_140_80._gripper_defaults:get_gripper_defaults",
    "vendor": "dh_robotics",
    "morphology": "parallel_gripper",
    "arm_count": 0,
    "control_parts": {"eef": 2},
    "supports_dual_arm": False,
}
ROBOT_CONFIGS["CobotMagicV100Gripper"] = {
    "class_path": "embodichain.extensions.robots.agilex.cobotmagic.gripper.cfg:CobotMagicV100GripperCfg",
    "description_path": "embodichain.extensions.robots.agilex.cobotmagic.gripper._gripper_defaults:get_gripper_defaults",
    "vendor": "agilex",
    "morphology": "parallel_gripper",
    "arm_count": 0,
    "control_parts": {"eef": 2},
    "supports_dual_arm": False,
}
ROBOT_CONFIGS["PikaGripper"] = {
    "class_path": "embodichain.extensions.robots.agilex.pika.cfg:PikaGripperCfg",
    "description_path": "embodichain.extensions.robots.agilex.pika._gripper_defaults:get_gripper_defaults",
    "vendor": "agilex",
    "morphology": "parallel_gripper",
    "arm_count": 0,
    "control_parts": {"eef": 2},
    "supports_dual_arm": False,
}
ROBOT_CONFIGS["TianjiMarvinGripper"] = {
    "class_path": "embodichain.extensions.robots.tianji.marvin.gripper.cfg:TianjiMarvinGripperCfg",
    "description_path": "embodichain.extensions.robots.tianji.marvin.gripper._gripper_defaults:get_gripper_defaults",
    "vendor": "tianji",
    "morphology": "parallel_gripper",
    "arm_count": 0,
    "control_parts": {"eef": 2},
    "supports_dual_arm": False,
    "variants": {
        "left": {"defaults": {"variant": "left"}},
        "right": {"defaults": {"variant": "right"}},
    },
}
ROBOT_CONFIGS["RobotiqArg2F85"] = {
    "class_path": "embodichain.extensions.robots.robotiq.arg2f85.cfg:RobotiqArg2F85Cfg",
    "description_path": "embodichain.extensions.robots.robotiq.arg2f85._gripper_defaults:get_gripper_defaults",
    "vendor": "robotiq",
    "morphology": "parallel_gripper",
    "arm_count": 0,
    "control_parts": {"eef": 6},
    "supports_dual_arm": False,
}
ROBOT_CONFIGS["RobotiqArg2F140"] = {
    "class_path": "embodichain.extensions.robots.robotiq.arg2f140.cfg:RobotiqArg2F140Cfg",
    "description_path": "embodichain.extensions.robots.robotiq.arg2f140._gripper_defaults:get_gripper_defaults",
    "vendor": "robotiq",
    "morphology": "parallel_gripper",
    "arm_count": 0,
    "control_parts": {"eef": 6},
    "supports_dual_arm": False,
}

ROBOT_CONFIGS["DHPGI14080"].update(
    {
        "dof": 1,
        "mimic_joints": {"gripper_finger2_joint_1": "gripper_finger1_joint_1"},
        "control_part_mimics": {"eef": ["gripper_finger2_joint_1"]},
        "control_parts": {"eef": 2},
    }
)

ROBOT_CONFIGS["TianjiMarvinGripper"]["variants"]["left"].update(
    {
        "dof": 1,
        "mimic_joints": {"LEFT_HAND_FINGER_2": "LEFT_HAND_FINGER_1"},
        "control_part_mimics": {"eef": ["LEFT_HAND_FINGER_2"]},
        "control_parts": {"eef": 2},
    }
)

ROBOT_CONFIGS["TianjiMarvinGripper"]["variants"]["right"].update(
    {
        "dof": 1,
        "mimic_joints": {"RIGHT_HAND_FINGER_2": "RIGHT_HAND_FINGER_1"},
        "control_part_mimics": {"eef": ["RIGHT_HAND_FINGER_2"]},
        "control_parts": {"eef": 2},
    }
)

ROBOT_CONFIGS["CobotMagicV100Gripper"].update(
    {
        "dof": 1,
        "mimic_joints": {"joint8": "joint7"},
        "control_part_mimics": {"eef": ["joint8"]},
        "control_parts": {"eef": 2},
    }
)

ROBOT_CONFIGS["PikaGripper"].update(
    {
        "dof": 1,
        "mimic_joints": {"FINGER2_JOINT": "FINGER1_JOINT"},
        "control_part_mimics": {"eef": ["FINGER2_JOINT"]},
        "control_parts": {"eef": 2},
    }
)

ROBOT_CONFIGS["FrankaPandaHand"].update(
    {
        "dof": 1,
        "mimic_joints": {"fr3_finger_joint2": "fr3_finger_joint1"},
        "control_part_mimics": {"eef": ["fr3_finger_joint2"]},
        "control_parts": {"eef": 2},
    }
)

ROBOT_CONFIGS["RobotiqArg2F140"].update(
    {
        "dof": 1,
        "mimic_joints": {
            "left_inner_knuckle_joint": "finger_joint",
            "left_inner_finger_joint": "finger_joint",
            "right_outer_knuckle_joint": "finger_joint",
            "right_inner_knuckle_joint": "finger_joint",
            "right_inner_finger_joint": "finger_joint",
        },
        "control_part_mimics": {
            "eef": [
                "left_inner_knuckle_joint",
                "left_inner_finger_joint",
                "right_outer_knuckle_joint",
                "right_inner_knuckle_joint",
                "right_inner_finger_joint",
            ]
        },
        "control_parts": {"eef": 6},
    }
)

ROBOT_CONFIGS["RobotiqArg2F85"].update(
    {
        "dof": 1,
        "mimic_joints": {
            "left_inner_knuckle_joint": "finger_joint",
            "left_inner_finger_joint": "finger_joint",
            "right_outer_knuckle_joint": "finger_joint",
            "right_inner_knuckle_joint": "finger_joint",
            "right_inner_finger_joint": "finger_joint",
        },
        "control_part_mimics": {
            "eef": [
                "left_inner_knuckle_joint",
                "left_inner_finger_joint",
                "right_outer_knuckle_joint",
                "right_inner_knuckle_joint",
                "right_inner_finger_joint",
            ]
        },
        "control_parts": {"eef": 6},
    }
)


_PGC_140_50_M_CONTROL = {
    "dof": 1,
    "control_parts": {"eef": 2},
    "mimic_joints": {"FINGER2": "FINGER1"},
    "control_part_mimics": {"eef": ["FINGER2"]},
}

# Native presets for the existing robot and end-effector assets.
ROBOT_CONFIGS.update(
    {
        "ABBIRB1200": {
            "class_path": "embodichain.extensions.robots.abb.irb:ABBIRB1200Cfg",
            "vendor": "abb",
            "morphology": "fixed_manipulator",
            "arm_count": 1,
            "dof": 6,
            "control_parts": {"arm": 6},
            "supports_dual_arm": False,
        },
        "ABBIRB2600": {
            "class_path": "embodichain.extensions.robots.abb.irb:ABBIRB2600Cfg",
            "vendor": "abb",
            "morphology": "fixed_manipulator",
            "arm_count": 1,
            "dof": 6,
            "control_parts": {"arm": 6},
            "supports_dual_arm": False,
        },
        "MotomanGP7": {
            "class_path": "embodichain.extensions.robots.yaskawa_motoman.gp:MotomanGP7Cfg",
            "vendor": "yaskawa_motoman",
            "morphology": "fixed_manipulator",
            "arm_count": 1,
            "dof": 6,
            "control_parts": {"arm": 6},
            "supports_dual_arm": False,
        },
        "MotomanGP12": {
            "class_path": "embodichain.extensions.robots.yaskawa_motoman.gp:MotomanGP12Cfg",
            "vendor": "yaskawa_motoman",
            "morphology": "fixed_manipulator",
            "arm_count": 1,
            "dof": 6,
            "control_parts": {"arm": 6},
            "supports_dual_arm": False,
        },
        "KukaKR6R700": {
            "class_path": "embodichain.extensions.robots.kuka.kr6:KukaKR6R700Cfg",
            "vendor": "kuka",
            "morphology": "fixed_manipulator",
            "arm_count": 1,
            "dof": 6,
            "control_parts": {"arm": 6},
            "supports_dual_arm": False,
        },
        "KukaKR6R900": {
            "class_path": "embodichain.extensions.robots.kuka.kr6:KukaKR6R900Cfg",
            "vendor": "kuka",
            "morphology": "fixed_manipulator",
            "arm_count": 1,
            "dof": 6,
            "control_parts": {"arm": 6},
            "supports_dual_arm": False,
        },
        "FanucM20iA": {
            "class_path": "embodichain.extensions.robots.fanuc.arms:FanucM20iACfg",
            "vendor": "fanuc",
            "morphology": "fixed_manipulator",
            "arm_count": 1,
            "dof": 6,
            "control_parts": {"arm": 6},
            "supports_dual_arm": False,
        },
        "FanucR2000iC": {
            "class_path": "embodichain.extensions.robots.fanuc.arms:FanucR2000iCCfg",
            "vendor": "fanuc",
            "morphology": "fixed_manipulator",
            "arm_count": 1,
            "dof": 6,
            "control_parts": {"arm": 6},
            "supports_dual_arm": False,
        },
        "RokaeSR3": {
            "class_path": "embodichain.extensions.robots.rokae.sr:RokaeSR3Cfg",
            "vendor": "rokae",
            "morphology": "fixed_manipulator",
            "arm_count": 1,
            "dof": 6,
            "control_parts": {"arm": 6},
            "supports_dual_arm": False,
        },
        "RokaeSR5": {
            "class_path": "embodichain.extensions.robots.rokae.sr:RokaeSR5Cfg",
            "vendor": "rokae",
            "morphology": "fixed_manipulator",
            "arm_count": 1,
            "dof": 6,
            "control_parts": {"arm": 6},
            "supports_dual_arm": False,
        },
        "HansE05": {
            "class_path": "embodichain.extensions.robots.hans_robot.elfin:HansE05Cfg",
            "vendor": "hans_robot",
            "morphology": "fixed_manipulator",
            "arm_count": 1,
            "dof": 6,
            "control_parts": {"arm": 6},
            "supports_dual_arm": False,
        },
        "HansE10": {
            "class_path": "embodichain.extensions.robots.hans_robot.elfin:HansE10Cfg",
            "vendor": "hans_robot",
            "morphology": "fixed_manipulator",
            "arm_count": 1,
            "dof": 6,
            "control_parts": {"arm": 6},
            "supports_dual_arm": False,
        },
        "Diana7": {
            "class_path": "embodichain.extensions.robots.agile_robots.diana7:Diana7Cfg",
            "vendor": "agile_robots",
            "morphology": "fixed_manipulator",
            "arm_count": 1,
            "dof": 7,
            "control_parts": {"arm": 7},
            "supports_dual_arm": False,
        },
        "AuboI5": {
            "class_path": "embodichain.extensions.robots.aubo.i5:AuboI5Cfg",
            "vendor": "aubo",
            "morphology": "fixed_manipulator",
            "arm_count": 1,
            "dof": 6,
            "control_parts": {"arm": 6},
            "supports_dual_arm": False,
        },
        "RainbowY1": {
            "class_path": "embodichain.extensions.robots.rainbow_robotics.y1:RainbowY1Cfg",
            "vendor": "rainbow_robotics",
            "morphology": "wheeled_humanoid",
            "arm_count": 2,
            "dof": 26,
            "control_parts": {
                "torso": 6,
                "head": 2,
                "left_arm": 7,
                "right_arm": 7,
                "left_eef": 2,
                "right_eef": 2,
            },
            "supports_dual_arm": False,
        },
        "RidgeBack": {
            "class_path": "embodichain.extensions.robots.clearpath.ridgeback:RidgeBackCfg",
            "vendor": "clearpath",
            "morphology": "mobile_base",
            "arm_count": 0,
            "dof": 0,
            "control_parts": {},
            "supports_dual_arm": False,
        },
        "UnitreeH1": {
            "class_path": "embodichain.extensions.robots.unitree.h1:UnitreeH1Cfg",
            "vendor": "unitree",
            "morphology": "bipedal_humanoid",
            "arm_count": 2,
            "dof": 19,
            "control_parts": {
                "waist": 1,
                "left_leg": 5,
                "right_leg": 5,
                "left_arm": 4,
                "right_arm": 4,
            },
            "supports_dual_arm": False,
        },
        "InspireHand": {
            "class_path": "embodichain.extensions.robots.inspire.hand.cfg:InspireHandCfg",
            "vendor": "inspire",
            "morphology": "dexterous_hand",
            "arm_count": 0,
            "dof": 12,
            "control_parts": {"eef": 12},
            "supports_dual_arm": False,
            "variants": {
                "left": {"defaults": {"side": "left"}},
                "right": {"defaults": {"side": "right"}},
            },
            "default_variant": "right",
        },
        "LeapHand": {
            "class_path": "embodichain.extensions.robots.leap_hand.hand:LeapHandCfg",
            "vendor": "leap_hand",
            "morphology": "dexterous_hand",
            "arm_count": 0,
            "dof": 16,
            "control_parts": {"eef": 16},
            "supports_dual_arm": False,
        },
        "ShadowHand": {
            "class_path": "embodichain.extensions.robots.shadow_robot.hand:ShadowHandCfg",
            "vendor": "shadow_robot",
            "morphology": "dexterous_hand",
            "arm_count": 0,
            "dof": 24,
            "control_parts": {"eef": 24},
            "supports_dual_arm": False,
        },
        "CobotMagicV70": {
            "class_path": "embodichain.extensions.robots.agilex.cobotmagic.gripper.v70:CobotMagicV70Cfg",
            "vendor": "agilex",
            "morphology": "parallel_gripper",
            "arm_count": 0,
            "dof": 1,
            "control_parts": {"eef": 2},
            "supports_dual_arm": False,
            "description_path": "embodichain.extensions.robots.agilex.cobotmagic.gripper._v70_defaults:get_gripper_defaults",
            "mimic_joints": {"joint8": "joint7"},
            "control_part_mimics": {"eef": ["joint8"]},
        },
        "AgxGripper": {
            "class_path": "embodichain.extensions.robots.agilex.agx_gripper.cfg:AgxGripperCfg",
            "vendor": "agilex",
            "morphology": "parallel_gripper",
            "arm_count": 0,
            "dof": 1,
            "control_parts": {"eef": 3},
            "supports_dual_arm": False,
            "description_path": "embodichain.extensions.robots.agilex.agx_gripper._gripper_defaults:get_gripper_defaults",
            "mimic_joints": {"gripper_joint1": "gripper", "gripper_joint2": "gripper"},
            "control_part_mimics": {"eef": ["gripper_joint1", "gripper_joint2"]},
        },
        "DH_AG95": {
            "class_path": "embodichain.extensions.robots.dh_robotics.ag95.cfg:DHAG95Cfg",
            "vendor": "dh_robotics",
            "morphology": "parallel_gripper",
            "arm_count": 0,
            "dof": 1,
            "control_parts": {"eef": 6},
            "supports_dual_arm": False,
            "description_path": "embodichain.extensions.robots.dh_robotics.ag95._gripper_defaults:get_gripper_defaults",
            "mimic_joints": {
                "left_finger_joint": "left_outer_knuckle_joint",
                "left_inner_knuckle_joint": "left_outer_knuckle_joint",
                "right_finger_joint": "left_outer_knuckle_joint",
                "right_inner_knuckle_joint": "left_outer_knuckle_joint",
                "right_outer_knuckle_joint": "left_outer_knuckle_joint",
            },
            "control_part_mimics": {
                "eef": [
                    "left_finger_joint",
                    "left_inner_knuckle_joint",
                    "right_finger_joint",
                    "right_inner_knuckle_joint",
                    "right_outer_knuckle_joint",
                ]
            },
        },
        "DH_PGC_140_50": {
            "class_path": "embodichain.extensions.robots.dh_robotics.pgc_140_50.cfg:DHPGC14050Cfg",
            "vendor": "dh_robotics",
            "morphology": "parallel_gripper",
            "arm_count": 0,
            "dof": 1,
            "control_parts": {"eef": 2},
            "supports_dual_arm": False,
            "description_path": "embodichain.extensions.robots.dh_robotics.pgc_140_50._gripper_defaults:get_gripper_defaults",
            "mimic_joints": {"finger2_joint": "finger1_joint"},
            "control_part_mimics": {"eef": ["finger2_joint"]},
        },
        "DH_PGC_140_50_M": {
            "class_path": "embodichain.extensions.robots.dh_robotics.pgc_140_50.cfg:DHPGC14050MCfg",
            "vendor": "dh_robotics",
            "morphology": "parallel_gripper",
            "arm_count": 0,
            **_PGC_140_50_M_CONTROL,
            "supports_dual_arm": False,
            "description_path": "embodichain.extensions.robots.dh_robotics.pgc_140_50._gripper_defaults:get_pgc_140_50_m_defaults",
            "default_variant": "default",
            "variants": {
                name: {**_PGC_140_50_M_CONTROL, "defaults": {"variant": name}}
                for name in ("default", "antipodal")
            },
        },
        "WheelTecFA2F": {
            "class_path": "embodichain.extensions.robots.wheeltec.fa2f.cfg:WheelTecFA2FCfg",
            "vendor": "wheeltec",
            "morphology": "parallel_gripper",
            "arm_count": 0,
            "dof": 1,
            "control_parts": {"eef": 2},
            "supports_dual_arm": False,
            "description_path": "embodichain.extensions.robots.wheeltec.fa2f._gripper_defaults:get_gripper_defaults",
            "mimic_joints": {"right_joint": "left_joint"},
            "control_part_mimics": {"eef": ["right_joint"]},
        },
        "ZH_CTM2F110": {
            "class_path": "embodichain.extensions.robots.changingtek.ctm2f110.cfg:ChangingTekCTM2F110Cfg",
            "vendor": "changingtek",
            "morphology": "parallel_gripper",
            "arm_count": 0,
            "dof": 2,
            "control_parts": {"eef": 6},
            "supports_dual_arm": False,
            "description_path": "embodichain.extensions.robots.changingtek.ctm2f110._gripper_defaults:get_gripper_defaults",
            "mimic_joints": {
                "leftinn_joint": "leftfinger_joint",
                "left_kckle_joint": "leftfinger_joint",
                "rightinn_joint": "rightfinger_joint",
                "right_kckle_joint": "rightfinger_joint",
            },
            "control_part_mimics": {
                "eef": [
                    "leftinn_joint",
                    "left_kckle_joint",
                    "rightinn_joint",
                    "right_kckle_joint",
                ]
            },
        },
    }
)
