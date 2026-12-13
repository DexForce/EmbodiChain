# GS-World contact gradient prototypes

The private adapters under `embodichain/lab/sim/diff` use the contact pairs
selected by Newton. They add pose gradients for contact points and normals
on a fixed feature of the current contact.

| Pair | Geometry used for gradients |
| --- | --- |
| Sphere–sphere and sphere–box | Newton's analytic primitive queries |
| Sphere–convex hull | A GJK query from the sphere center to the hull, followed by projection onto the selected feature |
| Convex hull–convex hull | The selected GJK simplex for separation or a valid MPR portal for penetration |

Enable sphere–hull replay with `include_convex_hull=True` in
`_newton_primitive_contacts`. This mode requires an exterior sphere-center
query. GS-World uses Newton's native contact kinematics for the gap adjoint.
`_newton_convex_contacts` preserves the Newton forward contact values and uses
the same native gap adjoint directly. A contact row receives a replay gradient
when its captured feature reproduces the native point and normal. Other rows
use the native gradient.

## Reproduce the convex-pair checks

Use a separate Newton checkout at
`25298aea1691e060c86f95e8d2b773c898c006d3`. The
[trace patch](newton-trace.patch) adds optional support-vertex callbacks to the
GJK and MPR factories. Apply it in that Newton checkout, then run the following
from the EmbodiChain checkout with its development dependencies installed.

```bash
export GSWORLD_NEWTON_CHECKOUT=/path/to/newton
git -C "$GSWORLD_NEWTON_CHECKOUT" apply \
  "$PWD/examples/sim/gs_world/convex_contact_gradients/newton-trace.patch"

PYTHONPATH="$GSWORLD_NEWTON_CHECKOUT:$PWD${PYTHONPATH:+:$PYTHONPATH}" \
  python -m pytest -q -s tests/sim/diff/test_newton_contacts.py \
  tests/sim/diff/test_newton_convex_contacts.py
```

The convex-pair tests exercise separation and penetration for vertex–face
and edge–edge contacts. They perturb each body's translations and rotations,
rerun the native collision query for central differences, and compare with
equal-size analytic box–box contacts. They also check the gap adjoint against
a direct call to Newton's `eval_rigid_contact_kinematics`.
