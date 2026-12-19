`AgxGripper` (`AgxGripperCfg`) exposes the
`eef` group with `open` and `grasp` joint commands. Contact geometry and
opening width require [separate calibration](../../guides/parallel_jaw_grippers.md#joint-space-presets).

Download the `AgxGripper` asset separately with
`embodichain data download --name AgxGripper`. Its portable URDF is
`AgxGripper/agx_gripper.urdf`, rooted at `gripper_base`. The active
`gripper` joint commands jaw opening from 0 to 0.1 m and drives two
mimic joints.

Select `configs/components/embodiments/piper_x_agx_gripper.yaml` from the
`embodichain.extensions.tasks` extension as a deployment's embodiment component.
It places the tool 4.5 mm along flange Z with a +90° rotation about that
axis, following the [official assembly Xacro](https://github.com/agilexrobotics/agx_arm_urdf/blob/680fa925cd00db7e2628563d2edc5540963045de/piper_x/urdf/piper_x_with_gripper_description.xacro#L49-L53).
The embodiment configures the `eef` control group and locates the arm TCP
at the midpoint of the fingertip reference frames, 142.5 mm along flange Z.
