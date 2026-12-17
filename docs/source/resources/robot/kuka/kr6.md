These are fixed-base bare-arm presets. The `arm` control part follows the published URDF joint order. Numerical FK and IK use the native end frame `ee_link`. Positive authored drive limits are kept; where the archive leaves effort or velocity at zero, a simulation-only cap supplies a usable preview default.

The `KUKA_v2.zip` archive stores the R900 origins as roll, pitch and yaw
in the URDF. Simulation and the arm solver read the same rotations directly,
including the 90-degree end-frame rotation. The meshes and joint limits are unchanged.
