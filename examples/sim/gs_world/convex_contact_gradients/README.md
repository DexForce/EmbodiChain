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
`_newton_convex_contacts` preserves the Newton forward contact values. Single
contacts use a GJK simplex (method 1) or an MPR portal (2) for witness and
normal gradients, with Newton's native gap adjoint.

Multi-point replay is disabled by default, even with the CUDA backend.
Pass `include_manifold=True` to `_newton_convex_contacts` for a single query,
or set `EMBODICHAIN_CONTACT_MANIFOLD=1` before running the application.
An explicit boolean overrides the environment, so callers can compare both
paths on the same Newton contacts. The toggle is captured during the forward
call. It does not change the collision query, the single-contact backend,
or the MuJoCo solver's normal mode. An explicit request on CPU, Warp or
an SDK without the required CUDA ops raises an error.

For repeated hull pairs, the opt-in CUDA path matches each emitted row against the
sampled support polygons. Methods 3 and 4 identify a surviving vertex on A
or B projected onto the other face. Method 5 identifies two clipped edges.
DexSim differentiates the intersection constraints for both witnesses,
the normal and the gap. Rows with ambiguous vertex coincidences, degenerate
features or unreliable matches retain the single-point path when validated,
or Newton's native tangent-plane response (0).

Exactly parallel faces can change the active normal under a small tilt.
The CUDA adjoint uses the symmetric limit of the two extreme features along
each world rotation axis. This convention can differ from a solver that
selects one reference face at a tie. Check central differences at several
step sizes and match the perturbed rows by both witnesses. A changed row
count or ambiguous matching prevents a per-row comparison.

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

## Compare contact adjoints

The adapters also accept DexSim's native CUDA bindings from the
`_newton_adjoint_native` module, either standalone on `PYTHONPATH` or
packaged with DexSim. With the matching SDK installed, use the patched
Newton checkout above and run both implementations on the same GPU.

```bash
for backend in warp cuda; do
  EMBODICHAIN_CONTACT_VJP="$backend" \
  PYTHONPATH="$GSWORLD_NEWTON_CHECKOUT:$PWD${PYTHONPATH:+:$PYTHONPATH}" \
    python -m pytest -q --run-gpu tests/sim/diff/test_newton*contacts.py
done
```

The default `auto` route uses CUDA for supported geometry when the binding
is present. The native backend consumes Newton's selected rows, including
the support features for hulls. Use the same environment variable for NDM's
shared bank-shot adapter and the cloth-over-rod example. A straight static
cylinder uses the point and normal VJPs directly. A barrel profile uses
Newton's Warp kernel. The rigid pose gradients use unit-quaternion tangents.
