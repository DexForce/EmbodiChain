# Task06: Open drawer and place tomato

The intended outcome is open drawer, tomato inside, and both arms home. The drawer
stays open; closing it is not part of the original task.

Both deployments reuse the pinned scene and robot assets with separate
vertical tomato grasps and placement routes. The old runner's
handle-specific grasp generator and return override are expressed as stock
Cartesian and joint goals with geometry-derived keyframes, not recorded motion.

- Franka: segmented closure uses a 0.12 rad tracking tolerance because contact
  prevents reaching the free-space gripper target. The pull target is 205 mm
  rather than 198 mm to compensate for the measured shortfall; the physical
  joint limit remains 200 mm. The tomato grasp uses a 26 mm vertical TCP
  offset and a 0.46 rad finger command on the left gripper only. This
  limits slip during the lift without widening the 20 mm attachment gate.
  On main `c7a128a9`, the measured lifts were 102.46 mm (Conda) and
  103.01 mm (Docker), against the 60 mm requirement.
- Tianji: the X installation offset is 75 mm. The grasp approaches vertically,
  lifts by 75 mm and uses a separate release approach inside the open drawer.
  The scene and terminal physical gates are unchanged.

The historical runs used a verified derived tomato collision mesh. The
current asset preparation starts without that cache; the SDK derives its
collision data from the source mesh. Historical results do not qualify a
cold rerun.

## Historical stock-CLI results (059f59f)

Both embodiments passed 15/15 segments and all four final evaluation rules in
independent seed-0 runs from reset, including a live-camera run.

| Embodiment | Control steps | Simulation seconds | Final rail (mm) | Tomato lift (mm) | Return steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Franka native / live recording | 935 / 935 | 37.40 / 37.40 | 199.90 / 199.90 | 124.51 / 124.51 | 157 / 157 |
| Tianji native / live recording | 905 / 908 | 36.20 / 36.32 | 199.96 / 199.30 | 128.37 / 128.42 | 143 / 144 |

All runs measured zero tomato drift during arm return. The measured rail window
remains 195--201 mm, the tomato lift at least 60 mm, the tomato's conservative
mesh corners inside the moving tray and both arms within 0.035 rad of home.
The original 120-control return budget is exceeded and full native-substep
contact, support and unintended-collision witnesses have not been reacquired.
This is a reproduced demonstration, not full original qualification.

Use the [suite preparation and run instructions](../README.md) with
`task=6`, `name=drawer_open_place`.
