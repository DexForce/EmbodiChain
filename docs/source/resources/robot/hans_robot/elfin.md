These are fixed-base bare-arm presets. The `arm` control part follows the published URDF joint order. Numerical FK and IK use the native end frame `ee_link`. Positive authored drive limits are kept; where the archive leaves effort or velocity at zero, a simulation-only cap supplies a usable preview default.

The `Hans_v2.zip` archive corrects the E05 Joint6 offset in the URDF.
The 156.5 mm dimension is taken from the E05 side view in the
[Elfin technical specifications](https://aniro.home.pl/files/23%20ROBOTY/Karta%20katalogowa%20roboty%20Elfin%20HANs.pdf#page=2).
Simulation and the arm solver read the same URDF directly.
