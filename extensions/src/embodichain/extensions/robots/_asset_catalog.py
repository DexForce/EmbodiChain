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

"""Official robot and end-effector asset IDs; metadata only, with no implementation imports."""

from __future__ import annotations

ROBOT_ASSETS = {
    "XHumanoidTianyi2Pro": {
        "class_path": "embodichain.extensions.robots.x_humanoid.tianyi2_pro.assets:XHumanoidTianyi2Pro",
        "category": "robot",
    },
    "XHumanoidTiangong3": {
        "class_path": "embodichain.extensions.robots.x_humanoid.tiangong3.assets:XHumanoidTiangong3",
        "category": "robot",
    },
    "FlexivRizon4SMenagerie": {
        "class_path": "embodichain.extensions.robots.flexiv.rizon4s._menagerie_assets:FlexivRizon4SMenagerie",
        "category": "robot",
    },
    "AgibotG2": {
        "class_path": "embodichain.extensions.robots.agibot.g2.assets:AgibotG2",
        "category": "robot",
    },
    "AgibotG1": {
        "class_path": "embodichain.extensions.robots.agibot.g1.assets:AgibotG1",
        "category": "robot",
    },
    "YamI2rt": {
        "class_path": "embodichain.extensions.robots.i2rt.yam.assets:YamI2rt",
        "category": "robot",
    },
    "UnitreeGo1Locomotion": {
        "class_path": "embodichain.extensions.robots.unitree.go1.assets:UnitreeGo1Locomotion",
        "category": "robot",
    },
    "UnitreeGo2Locomotion": {
        "class_path": "embodichain.extensions.robots.unitree.go2.assets:UnitreeGo2Locomotion",
        "category": "robot",
    },
    "UnitreeG1Motion": {
        "class_path": "embodichain.extensions.robots.unitree.g1.assets:UnitreeG1Motion",
        "category": "robot",
    },
    "UnitreeG1Locomotion": {
        "class_path": "embodichain.extensions.robots.unitree.g1.assets:UnitreeG1Locomotion",
        "category": "robot",
    },
    "UnitreeH1_2Locomotion": {
        "class_path": "embodichain.extensions.robots.unitree.h1_2.assets:UnitreeH1_2Locomotion",
        "category": "robot",
    },
    "ANYmalCLocomotion": {
        "class_path": "embodichain.extensions.robots.anybotics.anymal_c.assets:ANYmalCLocomotion",
        "category": "robot",
    },
    "MicroDuckLocomotion": {
        "class_path": "embodichain.extensions.robots.pollen_robotics.microduck.assets:MicroDuckLocomotion",
        "category": "robot",
    },
    "RoboPartyRPO": {
        "class_path": "embodichain.extensions.robots.roboparty.rpo.assets:RoboPartyRPO",
        "category": "robot",
    },
    "RoboPartyRP1": {
        "class_path": "embodichain.extensions.robots.roboparty.rp1.assets:RoboPartyRP1",
        "category": "robot",
    },
    "AgilexPiperX": {
        "class_path": "embodichain.extensions.robots.agilex.piper_x.assets:AgilexPiperX",
        "category": "robot",
    },
    "AgilexNero": {
        "class_path": "embodichain.extensions.robots.agilex.nero.assets:AgilexNero",
        "category": "robot",
    },
    "CobotMagicArm": {
        "class_path": "embodichain.extensions.robots.agilex.cobotmagic.assets:CobotMagicArm",
        "category": "robot",
    },
    "ARX5": {
        "class_path": "embodichain.extensions.robots.arx.arx5.assets:ARX5",
        "category": "robot",
    },
    "AlohaMini": {
        "class_path": "embodichain.extensions.robots.alohamini.aloha_mini.assets:AlohaMini",
        "category": "robot",
    },
    "TianjiMarvin": {
        "class_path": "embodichain.extensions.robots.tianji.marvin.assets:TianjiMarvin",
        "category": "robot",
    },
    "FlexivRizon4S": {
        "class_path": "embodichain.extensions.robots.flexiv.rizon4s.assets:FlexivRizon4S",
        "category": "robot",
    },
    "FrankaPandaArm": {
        "class_path": "embodichain.extensions.robots.franka.assets:FrankaPandaArm",
        "category": "robot",
    },
    "FrankaRopePads": {
        "class_path": "embodichain.extensions.robots.franka.assets:FrankaRopePads",
        "category": "robot",
    },
    "FrankaRj45": {
        "class_path": "embodichain.extensions.robots.franka.rj45_assets:FrankaRj45",
        "category": "robot",
    },
    "Franka": {
        "class_path": "embodichain.extensions.robots.franka.assets:Franka",
        "category": "robot",
    },
    "UniversalRobots": {
        "class_path": "embodichain.extensions.robots.universal_robots.assets:UniversalRobots",
        "category": "robot",
    },
    "DexforceH1": {
        "class_path": "embodichain.extensions.robots.dexforce.h1.assets:DexforceH1",
        "category": "robot",
    },
    "DexforceW1V021": {
        "class_path": "embodichain.extensions.robots.dexforce.w1.assets:DexforceW1V021",
        "category": "w1",
    },
    "DexforceW1V022": {
        "class_path": "embodichain.extensions.robots.dexforce.w1.assets:DexforceW1V022",
        "category": "w1",
    },
    "DexforceW1V025": {
        "class_path": "embodichain.extensions.robots.dexforce.w1.assets:DexforceW1V025",
        "category": "w1",
    },
    "DexforceW1V030": {
        "class_path": "embodichain.extensions.robots.dexforce.w1.assets:DexforceW1V030",
        "category": "w1",
    },
    "DexforceW1ChassisV021": {
        "class_path": "embodichain.extensions.robots.dexforce.w1.assets:DexforceW1ChassisV021",
        "category": "w1",
    },
    "DexforceW1TorsoV021": {
        "class_path": "embodichain.extensions.robots.dexforce.w1.assets:DexforceW1TorsoV021",
        "category": "w1",
    },
    "DexforceW1EyesV021": {
        "class_path": "embodichain.extensions.robots.dexforce.w1.assets:DexforceW1EyesV021",
        "category": "w1",
    },
    "DexforceW1HeadV021": {
        "class_path": "embodichain.extensions.robots.dexforce.w1.assets:DexforceW1HeadV021",
        "category": "w1",
    },
    "DexforceW1LeftArmV021": {
        "class_path": "embodichain.extensions.robots.dexforce.w1.assets:DexforceW1LeftArmV021",
        "category": "w1",
    },
    "DexforceW1RightArmV021": {
        "class_path": "embodichain.extensions.robots.dexforce.w1.assets:DexforceW1RightArmV021",
        "category": "w1",
    },
    "SO101FollowerAssets": {
        "class_path": "embodichain.extensions.robots.the_robot_studio.so101.assets:SO101FollowerAssets",
        "category": "robot",
    },
    "SO101FollowerVis": {
        "class_path": "embodichain.extensions.robots.the_robot_studio.so101.assets:SO101FollowerVis",
        "category": "robot",
    },
    "DH_PGC_140_50": {
        "class_path": "embodichain.extensions.robots.dh_robotics.pgc_140_50.assets:DH_PGC_140_50",
        "category": "eef",
    },
    "DH_PGC_140_50_M": {
        "class_path": "embodichain.extensions.robots.dh_robotics.pgc_140_50.assets:DH_PGC_140_50_M",
        "category": "eef",
    },
    "DH_PGI_140_80": {
        "class_path": "embodichain.extensions.robots.dh_robotics.pgi_140_80.assets:DH_PGI_140_80",
        "category": "eef",
    },
    "DH_AG95": {
        "class_path": "embodichain.extensions.robots.dh_robotics.ag95.assets:DH_AG95",
        "category": "eef",
    },
    "ZH_CTM2F110": {
        "class_path": "embodichain.extensions.robots.changingtek.ctm2f110.assets:ZH_CTM2F110",
        "category": "eef",
    },
    "BrainCoHandRevo1": {
        "class_path": "embodichain.extensions.robots.brainco.revo1.assets:BrainCoHandRevo1",
        "category": "eef",
    },
    "InspireHand": {
        "class_path": "embodichain.extensions.robots.inspire.hand.assets:InspireHand",
        "category": "eef",
    },
    "Robotiq": {
        "class_path": "embodichain.extensions.robots.robotiq.assets:Robotiq",
        "category": "eef",
    },
    "Robotiq2F85": {
        "class_path": "embodichain.extensions.robots.robotiq.robotiq_2f85.assets:Robotiq2F85",
        "category": "eef",
    },
    "WheelTecFA2F": {
        "class_path": "embodichain.extensions.robots.wheeltec.fa2f.assets:WheelTecFA2F",
        "category": "eef",
    },
    "WujiHand": {
        "class_path": "embodichain.extensions.robots.wuji.hand.assets:WujiHand",
        "category": "eef",
    },
    "RoboPartyRPHand": {
        "class_path": "embodichain.extensions.robots.roboparty.rp_hand.assets:RoboPartyRPHand",
        "category": "eef",
    },
    "SharpaWave": {
        "class_path": "embodichain.extensions.robots.sharpa.wave.assets:SharpaWave",
        "category": "eef",
    },
    "AgxGripper": {
        "class_path": "embodichain.extensions.robots.agilex.agx_gripper.assets:AgxGripper",
        "category": "eef",
    },
    "PikaGripper": {
        "class_path": "embodichain.extensions.robots.agilex.pika.assets:PikaGripper",
        "category": "eef",
    },
}
