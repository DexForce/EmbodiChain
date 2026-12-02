# Complete manipulation deployment matrix

Config reference: `60d987a3192e97415e6ecd03650dd00c2ee8f77f`. Adapter source and per-process hashes are retained in JSON. All authored runnable configs, including development/acceptance configs, are included. Static admission is not physical qualification.

`completed` means the program and its configured segment validators completed. A final physical acceptance rule is a separate field. `failed`, `step_limit`, `timeout`, and static errors remain in the denominator; no learned policy was evaluated.

| Deployment | Backend | Static | Nominal trial | Feedback trial | Feedback admission / gap |
|---|---|---|---|---|---|
| assembly/gear_meshing/task.fullrange.nominal.yaml | newton | not_applicable | not run | not run | no_task_program_expert |
| assembly/gear_meshing/task.fullrange.yaml | newton | not_applicable | not run | not run | no_task_program_expert |
| assembly/gear_meshing/task.study.default_assets.dexuni.yaml | newton | not_applicable | not run | not run | no_task_program_expert |
| assembly/gear_meshing/task.study.nominal.dexuni.yaml | newton | not_applicable | not run | not run | no_task_program_expert |
| assembly/gear_meshing/task.study.nominal.yaml | newton | not_applicable | not run | not run | no_task_program_expert |
| assembly/gear_meshing/task.study.yaml | newton | not_applicable | not run | not run | no_task_program_expert |
| assembly/nut_threading/task.fullrange.nominal.yaml | newton | not_applicable | not run | not run | no_task_program_expert |
| assembly/nut_threading/task.fullrange.yaml | newton | not_applicable | not run | not run | no_task_program_expert |
| assembly/nut_threading/task.study.default_assets.dexuni.yaml | newton | not_applicable | not run | not run | no_task_program_expert |
| assembly/nut_threading/task.study.nominal.dexuni.yaml | newton | not_applicable | not run | not run | no_task_program_expert |
| assembly/nut_threading/task.study.nominal.yaml | newton | not_applicable | not run | not run | no_task_program_expert |
| assembly/nut_threading/task.study.yaml | newton | not_applicable | not run | not run | no_task_program_expert |
| assembly/peg_insertion/task.fullrange.nominal.yaml | newton | not_applicable | not run | not run | no_task_program_expert |
| assembly/peg_insertion/task.fullrange.yaml | newton | not_applicable | not run | not run | no_task_program_expert |
| assembly/peg_insertion/task.study.default_assets.dexuni.yaml | newton | not_applicable | not run | not run | no_task_program_expert |
| assembly/peg_insertion/task.study.default_assets.yaml | newton | not_applicable | not run | not run | no_task_program_expert |
| assembly/peg_insertion/task.study.nominal.dev.yaml | newton | not_applicable | not run | not run | no_task_program_expert |
| assembly/peg_insertion/task.study.nominal.dexuni.yaml | newton | not_applicable | not run | not run | no_task_program_expert |
| assembly/peg_insertion/task.study.nominal.yaml | newton | not_applicable | not run | not run | no_task_program_expert |
| assembly/peg_insertion/task.study.yaml | newton | not_applicable | not run | not run | no_task_program_expert |
| cable/franka_rj45_cycle/task.franka.yaml | newton | unavailable | not run | not run | ValueError: integration.robot_profile.presets[0].skill_options.simulation.joint_trajectory_phase contains unsupported fields: ['preserve_velocity_samples']. |
| cable/franka_rope_wrap/task.franka.yaml | None | unavailable | not run | not run | AttributeError: Dataset class 'FrankaRopePads' not found in any module. |
| cable/route_the_cable/task.yam.yaml | newton | passed | timeout | not run | projected_effects, no_in_flight_feedback, registered_call_feedback_unqualified |
| carton_stocking/task.panda.rgbd.yaml | default | passed | completed (832 steps) | not run | no_in_flight_feedback, registered_call_feedback_unqualified |
| carton_stocking/task.panda.yaml | default | passed | failed (0 steps) | not run | no_in_flight_feedback, fixed_nominal_source, registered_call_feedback_unqualified |
| carton_stocking/task.ur5.dexuni.yaml | newton | unavailable | not run | not run | ValueError: Unknown predicate 'corner_containment_in_object' in 'carton_front_aligned'. |
| cloth_fold/task.w1.yaml | newton | passed | failed (0 steps) | not run | projected_effects, no_in_flight_feedback, registered_call_feedback_unqualified |
| dexterous/leap_cube_face_turn/env.yaml | newton | not_applicable | not run | not run | no_task_program_expert |
| dexterous/leap_cube_reorient/env.yaml | newton | not_applicable | not run | not run | no_task_program_expert |
| dexterous/leap_cube_rotate_z/env.yaml | newton | not_applicable | not run | not run | no_task_program_expert |
| dexterous/shadow_pen_continuous/env.yaml | newton | not_applicable | not run | not run | no_task_program_expert |
| dexterous/shadow_pen_fixed/env.yaml | newton | not_applicable | not run | not run | no_task_program_expert |
| drawer_storage/task.franka.yaml | default | passed | step_limit (3000 steps) | not run | projected_effects, no_in_flight_feedback, registered_call_feedback_unqualified |
| drawer_storage/task.ur5.dexuni.yaml | newton | not_applicable | not run | not run | no_task_program_expert |
| drawer_storage/task.ur5.long_horizon.yaml | default | unavailable | not run | not run | ValueError: integration.robot_profile.presets[0].skill_options.place contains unsupported fields: ['approach_lift_height']. |
| drawer_storage/task.ur5.yaml | default | passed | step_limit (3000 steps) | not run | projected_effects, no_in_flight_feedback, registered_call_feedback_unqualified |
| gaussian_pick_place/task.discoverse.yaml | default | passed | completed (284 steps) | not run | no_in_flight_feedback |
| gaussian_pick_place/task.office.dexuni.yaml | newton | passed | failed (0 steps) | not run | projected_effects, no_in_flight_feedback |
| gaussian_pick_place/task.office.yaml | default | passed | completed (284 steps) | not run | no_in_flight_feedback |
| gaussian_pick_place/task.robosimgs.yaml | default | passed | completed (283 steps) | not run | no_in_flight_feedback |
| hand_over/task.dexforce_w1_030_pika.yaml | default | passed | failed (64 steps) | failed (64 steps) | runtime_check_required |
| hand_over/task.dual_franka_robotiq_arg2f_140.yaml | default | passed | completed (971 steps) | completed (971 steps) | runtime_check_required |
| hand_over/task.dual_ur5.yaml | default | passed | failed (0 steps) | failed (0 steps) | runtime_check_required |
| hand_over/task.dual_ur5_dh_pgi_140_80.dexuni.yaml | newton | unavailable | not run | not run | ValueError: integration.runtime_services.grasp_pose_generator_overrides.left_eef contains unsupported fields: ['max_candidates']. |
| hand_over/task.dual_ur5_dh_pgi_140_80.yaml | default | unavailable | not run | not run | ValueError: integration.runtime_services.grasp_pose_generator_overrides.left_eef contains unsupported fields: ['max_candidates']. |
| hand_over/task.dual_ur5_robotiq_arg2f_140.yaml | default | unavailable | not run | not run | ValueError: integration.runtime_services.grasp_pose_generator_overrides.left_eef contains unsupported fields: ['max_candidates']. |
| hand_over/task.tianji_marvin.yaml | default | passed | completed (982 steps) | failed (982 steps) | runtime_check_required |
| open_drawer/task.franka.yaml | default | passed | failed (0 steps) | not run | projected_effects, no_in_flight_feedback, registered_call_feedback_unqualified |
| open_drawer/task.franka.yaml | newton | passed | failed (0 steps) | not run | projected_effects, no_in_flight_feedback, registered_call_feedback_unqualified |
| open_drawer/task.ur5.yaml | default | passed | completed (300 steps) | not run | projected_effects, no_in_flight_feedback, registered_call_feedback_unqualified |
| open_drawer/task.ur5.yaml | newton | passed | completed (285 steps) | not run | projected_effects, no_in_flight_feedback, registered_call_feedback_unqualified |
| push_cube/env.configured_rl.yaml | default | not_applicable | not run | not run | no_task_program_expert |
| push_cube/env.dexuni.json | newton | not_applicable | not run | not run | no_task_program_expert |
| push_cube/env.json | default | not_applicable | not run | not run | no_task_program_expert |
| push_cube/task.franka.visual.dexuni.yaml | newton | not_applicable | not run | not run | no_task_program_expert |
| push_cube/task.franka.visual.yaml | default | not_applicable | not run | not run | no_task_program_expert |
| repeated_pick_place/task.dexforce_w1_030_pika.yaml | default | passed | completed (2349 steps) | completed (2347 steps) | runtime_check_required |
| repeated_pick_place/task.dual_franka_robotiq_arg2f_140.yaml | default | passed | completed (2336 steps) | completed (2335 steps) | runtime_check_required |
| repeated_pick_place/task.dual_franka_robotiq_arg2f_140_gensim.yaml | default | passed | completed (2185 steps) | completed (2189 steps) | runtime_check_required |
| repeated_pick_place/task.dual_ur10_robotiq_arg2f_140.yaml | default | passed | completed (1817 steps) | completed (1816 steps) | runtime_check_required |
| repeated_pick_place/task.dual_ur10_robotiq_arg2f_140_gensim.yaml | default | passed | completed (1817 steps) | completed (1816 steps) | runtime_check_required |
| repeated_pick_place/task.dual_ur5_dh_pgi_140_80.yaml | default | passed | completed (1223 steps) | completed (1222 steps) | runtime_check_required |
| repeated_pick_place/task.franka.yaml | default | passed | timeout | not run | projected_effects, no_in_flight_feedback |
| repeated_pick_place/task.franka.yaml | newton | passed | timeout | not run | projected_effects, no_in_flight_feedback |
| repeated_pick_place/task.tianji_marvin.yaml | default | passed | completed (2473 steps) | completed (2463 steps) | runtime_check_required |
| repeated_pick_place/task.ur5.objective.yaml | default | passed | completed (1143 steps) | not run | projected_effects, no_in_flight_feedback |
| repeated_pick_place/task.ur5.yaml | default | passed | completed (1008 steps) | not run | projected_effects, no_in_flight_feedback |
| repeated_pick_place/task.ur5.yaml | newton | passed | completed (1071 steps) | not run | projected_effects, no_in_flight_feedback |
| rubiks_cube_pick_place/task.ur5.yaml | default | passed | completed (1109 steps) | not run | projected_effects, no_in_flight_feedback |
| tableware/blocks_ranking_rgb/acceptance/scene_first/task.yaml | default | passed | completed (930 steps) | not run | projected_effects, no_in_flight_feedback |
| tableware/blocks_ranking_rgb/task.cobotmagic.yaml | default | passed | completed (1228 steps) | not run | projected_effects, no_in_flight_feedback |
| tableware/blocks_ranking_rgb/task.dexforce_w1_030_pika.yaml | default | passed | completed (1047 steps) | not run | projected_effects, no_in_flight_feedback |
| tableware/blocks_ranking_rgb/task.dual_ur5_dh_pgi_140_80.yaml | default | passed | completed (942 steps) | not run | projected_effects, no_in_flight_feedback |
| tableware/blocks_ranking_rgb/task.tianji_marvin.yaml | default | passed | completed (993 steps) | not run | projected_effects, no_in_flight_feedback |
| tableware/blocks_ranking_rgb/task.ur5.dexuni.yaml | newton | passed | failed (0 steps) | not run | projected_effects, no_in_flight_feedback |
| tableware/blocks_ranking_size/env.json | default | not_applicable | not run | not run | no_task_program_expert |
| tableware/blocks_ranking_size/task.dexforce_w1_030_pika.yaml | default | not_applicable | not run | not run | no_task_program_expert |
| tableware/blocks_ranking_size/task.dual_ur5_dh_pgi_140_80.yaml | default | not_applicable | not run | not run | no_task_program_expert |
| tableware/blocks_ranking_size/task.tianji_marvin.yaml | default | not_applicable | not run | not run | no_task_program_expert |
| tableware/blocks_ranking_size/task.ur5.dexuni.yaml | newton | passed | failed (0 steps) | not run | projected_effects, no_in_flight_feedback |
| tableware/match_object_container/env.json | default | not_applicable | not run | not run | no_task_program_expert |
| tableware/match_object_container/task.dexforce_w1_030_pika.yaml | default | not_applicable | not run | not run | no_task_program_expert |
| tableware/match_object_container/task.dual_ur5_dh_pgi_140_80.yaml | default | not_applicable | not run | not run | no_task_program_expert |
| tableware/match_object_container/task.tianji_marvin.yaml | default | not_applicable | not run | not run | no_task_program_expert |
| tableware/match_object_container/task.ur5.dexuni.yaml | newton | passed | failed (0 steps) | not run | projected_effects, no_in_flight_feedback |
| tableware/place_object_drawer/env.json | default | not_applicable | not run | not run | no_task_program_expert |
| tableware/place_object_drawer/task.dexforce_w1_030_pika.yaml | default | not_applicable | not run | not run | no_task_program_expert |
| tableware/place_object_drawer/task.dual_ur5_dh_pgi_140_80.yaml | default | not_applicable | not run | not run | no_task_program_expert |
| tableware/place_object_drawer/task.tianji_marvin.yaml | default | not_applicable | not run | not run | no_task_program_expert |
| tableware/place_object_drawer/task.ur5.dexuni.yaml | newton | not_applicable | not run | not run | no_task_program_expert |
| tableware/pour_cup/task.franka.fluid.yaml | newton | unavailable | not run | not run | ValueError: Unresolved evaluation field 'fluids/water/receiver/received_volume'. |
| tableware/pour_water/task.cobotmagic.fluid.yaml | None | unavailable | not run | not run | ValueError: embodiment.overrides contains unsupported fields: ['root_props']. |
| tableware/pour_water/task.cobotmagic.yaml | default | passed | completed (2972 steps) | not run | projected_effects, no_in_flight_feedback, registered_call_feedback_unqualified |
| tableware/pour_water/task.dexforce_w1_030_pika.yaml | default | passed | completed (2661 steps) | not run | projected_effects, registered_call_feedback_unqualified |
| tableware/pour_water/task.dual_ur5_dh_pgi_140_80.yaml | default | passed | completed (2886 steps) | not run | projected_effects, no_in_flight_feedback, registered_call_feedback_unqualified |
| tableware/pour_water/task.tianji_marvin.yaml | default | passed | completed (2504 steps) | not run | projected_effects, no_in_flight_feedback, registered_call_feedback_unqualified |
| tableware/stack_blocks_two/acceptance/scene_first/task.yaml | default | passed | completed (480 steps) | not run | projected_effects, no_in_flight_feedback |
| tableware/stack_blocks_two/task.cobotmagic.yaml | default | passed | completed (978 steps) | not run | projected_effects, no_in_flight_feedback |
| tableware/stack_blocks_two/task.dexforce_w1_030_pika.yaml | default | passed | failed (0 steps) | not run | projected_effects |
| tableware/stack_blocks_two/task.dual_ur5_dh_pgi_140_80.yaml | default | passed | completed (425 steps) | not run | projected_effects, no_in_flight_feedback |
| tableware/stack_blocks_two/task.policy.cobotmagic.yaml | default | not_applicable | not run | not run | policy_owned_program |
| tableware/stack_blocks_two/task.tianji_marvin.yaml | default | passed | completed (1033 steps) | not run | projected_effects |
| tableware/stack_blocks_two/task.ur5.dexuni.yaml | newton | passed | failed (0 steps) | not run | projected_effects, no_in_flight_feedback |
| tableware/stack_cups/env.json | default | not_applicable | not run | not run | no_task_program_expert |
| tableware/stack_cups/task.dexforce_w1_030_pika.yaml | default | not_applicable | not run | not run | no_task_program_expert |
| tableware/stack_cups/task.dual_ur5_dh_pgi_140_80.yaml | default | not_applicable | not run | not run | no_task_program_expert |
| tableware/stack_cups/task.tianji_marvin.yaml | default | not_applicable | not run | not run | no_task_program_expert |
| tableware/stack_cups/task.ur5.dexuni.yaml | newton | passed | failed (0 steps) | not run | projected_effects, no_in_flight_feedback |
| workspace_pose_pick_place/acceptance/scene_first/task.yaml | default | passed | completed (407 steps) | not run | projected_effects, no_in_flight_feedback |
| workspace_pose_pick_place/task.obstacle.ur5.yaml | default | passed | completed (407 steps) | not run | projected_effects, no_in_flight_feedback |
| workspace_pose_pick_place/task.ur5.dexuni.yaml | newton | passed | failed (0 steps) | not run | projected_effects, no_in_flight_feedback |
| workspace_pose_pick_place/task.ur5.yaml | default | passed | completed (407 steps) | not run | projected_effects, no_in_flight_feedback |
