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

"""Official robot configurations bundled with the EmbodiChain distribution.

Configuration classes are imported on first access. Importing the package or
its catalog does not initialize the simulation package or load every robot.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "AgibotG1Cfg",
    "YamI2rtCfg",
    "UnitreeGo1Cfg",
    "UnitreeGo2Cfg",
    "UnitreeG1Cfg",
    "UnitreeH12Cfg",
    "ANYmalCCfg",
    "MicroDuckCfg",
    "ARX5Cfg",
    "AlohaMiniCfg",
    "TianjiMarvinCfg",
    "AgibotG2Cfg",
    "DexforceH1Cfg",
    "DexforceW1Cfg",
    "CobotMagicCfg",
    "AgilexPiperXCfg",
    "AgilexNeroCfg",
    "FrankaCfg",
    "FrankaPandaCfg",
    "FlexivRizon4SCfg",
    "URRobotCfg",
    "SO101FollowerCfg",
    "BrainCoRevo1Cfg",
    "SharpaWaveCfg",
    "WujiHandCfg",
    "RoboPartyRPOCfg",
    "RoboPartyRP1Cfg",
    "RoboPartyRPHandCfg",
    "XHumanoidTianyi2ProCfg",
    "XHumanoidTiangong3Cfg",
    "FrankaPandaHandCfg",
    "DHPGI14080Cfg",
    "CobotMagicV100GripperCfg",
    "PikaGripperCfg",
    "TianjiMarvinGripperCfg",
    "RobotiqArg2F85Cfg",
    "RobotiqArg2F140Cfg",
    "ABBIRB1200Cfg",
    "ABBIRB2600Cfg",
    "MotomanGP7Cfg",
    "MotomanGP12Cfg",
    "KukaKR6R700Cfg",
    "KukaKR6R900Cfg",
    "FanucM20iACfg",
    "FanucR2000iCCfg",
    "RokaeSR3Cfg",
    "RokaeSR5Cfg",
    "HansE05Cfg",
    "HansE10Cfg",
    "Diana7Cfg",
    "AuboI5Cfg",
    "RainbowY1Cfg",
    "RidgeBackCfg",
    "UnitreeH1Cfg",
    "InspireHandCfg",
    "LeapHandCfg",
    "ShadowHandCfg",
    "CobotMagicV70Cfg",
    "AgxGripperCfg",
    "DHAG95Cfg",
    "DHPGC14050Cfg",
    "DHPGC14050MCfg",
    "WheelTecFA2FCfg",
    "ChangingTekCTM2F110Cfg",
]

_EXPORTS = {
    "AgibotG1Cfg": ".agibot.g1",
    "YamI2rtCfg": ".i2rt.yam",
    "UnitreeGo1Cfg": ".unitree.go1",
    "UnitreeGo2Cfg": ".unitree.go2",
    "UnitreeG1Cfg": ".unitree.g1",
    "UnitreeH12Cfg": ".unitree.h1_2",
    "ANYmalCCfg": ".anybotics.anymal_c",
    "MicroDuckCfg": ".pollen_robotics.microduck",
    "ARX5Cfg": ".arx.arx5",
    "AlohaMiniCfg": ".alohamini.aloha_mini",
    "TianjiMarvinCfg": ".tianji.marvin",
    "AgibotG2Cfg": ".agibot.g2",
    "DexforceH1Cfg": ".dexforce.h1",
    "DexforceW1Cfg": ".dexforce.w1",
    "CobotMagicCfg": ".agilex.cobotmagic",
    "AgilexPiperXCfg": ".agilex.piper_x",
    "AgilexNeroCfg": ".agilex.nero",
    "FrankaCfg": ".franka.cfg",
    "FrankaPandaCfg": ".franka.panda",
    "FlexivRizon4SCfg": ".flexiv.rizon4s",
    "URRobotCfg": ".universal_robots.ur_robot",
    "SO101FollowerCfg": ".the_robot_studio.so101",
    "BrainCoRevo1Cfg": ".brainco.revo1",
    "SharpaWaveCfg": ".sharpa.wave",
    "WujiHandCfg": ".wuji.hand",
    "RoboPartyRPOCfg": ".roboparty.rpo",
    "RoboPartyRP1Cfg": ".roboparty.rp1",
    "RoboPartyRPHandCfg": ".roboparty.rp_hand",
    "XHumanoidTianyi2ProCfg": ".x_humanoid.tianyi2_pro",
    "XHumanoidTiangong3Cfg": ".x_humanoid.tiangong3",
    "FrankaPandaHandCfg": ".franka.hand.cfg",
    "DHPGI14080Cfg": ".dh_robotics.pgi_140_80.cfg",
    "CobotMagicV100GripperCfg": ".agilex.cobotmagic.gripper.cfg",
    "PikaGripperCfg": ".agilex.pika.cfg",
    "TianjiMarvinGripperCfg": ".tianji.marvin.gripper.cfg",
    "RobotiqArg2F85Cfg": ".robotiq.arg2f85.cfg",
    "RobotiqArg2F140Cfg": ".robotiq.arg2f140.cfg",
    "ABBIRB1200Cfg": ".abb.irb",
    "ABBIRB2600Cfg": ".abb.irb",
    "MotomanGP7Cfg": ".yaskawa_motoman.gp",
    "MotomanGP12Cfg": ".yaskawa_motoman.gp",
    "KukaKR6R700Cfg": ".kuka.kr6",
    "KukaKR6R900Cfg": ".kuka.kr6",
    "FanucM20iACfg": ".fanuc.arms",
    "FanucR2000iCCfg": ".fanuc.arms",
    "RokaeSR3Cfg": ".rokae.sr",
    "RokaeSR5Cfg": ".rokae.sr",
    "HansE05Cfg": ".hans_robot.elfin",
    "HansE10Cfg": ".hans_robot.elfin",
    "Diana7Cfg": ".agile_robots.diana7",
    "AuboI5Cfg": ".aubo.i5",
    "RainbowY1Cfg": ".rainbow_robotics.y1",
    "RidgeBackCfg": ".clearpath.ridgeback",
    "UnitreeH1Cfg": ".unitree.h1",
    "InspireHandCfg": ".inspire.hand.cfg",
    "LeapHandCfg": ".leap_hand.hand",
    "ShadowHandCfg": ".shadow_robot.hand",
    "CobotMagicV70Cfg": ".agilex.cobotmagic.gripper.v70",
    "AgxGripperCfg": ".agilex.agx_gripper.cfg",
    "DHAG95Cfg": ".dh_robotics.ag95.cfg",
    "DHPGC14050Cfg": ".dh_robotics.pgc_140_50.cfg",
    "DHPGC14050MCfg": ".dh_robotics.pgc_140_50.cfg",
    "WheelTecFA2FCfg": ".wheeltec.fa2f.cfg",
    "ChangingTekCTM2F110Cfg": ".changingtek.ctm2f110.cfg",
}


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
