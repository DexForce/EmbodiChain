# Reproducing the 22 seed-11 comparisons

Use this directory from the repository checkout linked in the experiment
report. The report distributes **seed11-results.zip** (weights, continuation
starts, per-scene scoring inputs and a standalone verifier) and
**seed11-contact.zip** (derived contact data). Extract into a fresh directory.
Keep the repository copy of `seed11.json` as the trusted checksum reference.
No model downloads happen when importing the package.

## Recount the published endpoints on CPU

Run from the checkout root. Python 3.11 and NumPy suffice for verification.
No Torch, engine, device, robot assets or network are needed.

```bash
unzip -q seed11-results.zip
python examples/learning/diff_mujoco_rl/reproduce.py verify all
python examples/learning/diff_mujoco_rl/reproduce.py verify forge_nut
```

Each verified record checks SHA-256 for the policy, its scoring arrays and
any required starting checkpoint. A mismatch fails the run. The verifier
counts passes from archived per-episode conditions or measurements. Some
conditions such as the original geometric gate and mesh veto are recorded
booleans. This operation does not simulate contacts. Values called `joint`
apply additional safety and retention checks independently of the primary
`hits` column. All counts include failures in the denominator.

| Family | Task keys | Evaluation |
|---|---|---|
| Gear | `gear`, `ur10e_140`, `ur10e_85`, `rizon4s` | Original terminal gate including geometry and penetration |
| Force-limited gear | `forge_gear` | C0, continuous steps 143–250, load limits and five release checks over a 1 s rollout |
| Insertion | `pin`, `forge_pin` | Pin uses 1.2× friction at step 149, with step 150 and pad safety in the joint column. FORGE pin uses terminal retention and full-run load limits |
| Nuts | `nut`, `forge_nut` | 256 nominal then 256 each for entry, axial and torsional disturbances. Only the last 768 count. Ordinary uses steps 443–600. FORGE uses step 449, then also 450, continuous retention and full load safety for the joint column |
| CAD parts | `automate`, `disassemble`, `nist` | AutoMate includes a separate OBJ audit. Disassembly adds lateral carry. NIST scores all 256 scenes across 12 parts |
| Native lift | `cube`, `cable` | First valid episode, including terminal sample. Distance below 5 cm to the cube or segment index 6, and cube height above 4 cm |
| Historical lift | `openarm`, `sheet`, `cable_camera`, `soft`, `soft_camera`, `soft_volume`, `cloth`, `cloth_camera` | Lifted and at goal with opposed contacts throughout the last 25 steps for OpenArm or 15 otherwise. The historical material models retain their original simplifications |

## Prepare a simulation environment

Use a CUDA installation of EmbodiChain with its learning dependencies and
a matching developer build of DexSim. Check the `engine`, `variant` and
`stream` fields of each record. The `source` field, when present, is an
original source tree digest, not a Git commit. A manifest engine suffix
identifies the original build. Hardware, solver version, contact ordering
and batch shape can affect the trajectories and learning updates.

| Tasks | Engine family and assets |
|---|---|
| Early gear, FORGE pin, OpenArm and historical state lifts | 53a62e47 with ordered contacts |
| Soft and cloth cameras | 69b5f3b4, ordered contacts, paired initial states from the archive |
| Cable camera | 16ac4a5b with the fadb1504 adjoint |
| Other CAD and pin studies | 16ac4a5b with the SAT feature adjoint and per-link orientation normalization. The reference build is 2c7023c6, or a81dfa2e on the FORGE nut host |
| Cube and state cable | Follow [native lift setup](NATIVE_CABLE.md). Cube uses the bundled MJCF, SAT overlay and legacy_resolve drive. Cable needs the coupled solver from DexVerse !1846 and the Newton 1.6.1 geometry namespace. Continuation uses rsl-rl-lib 5.5.1 and PyYAML |

Use the [ordered contact setup](MANIPULATION.md#reproduce-a-run) for the
non-native tasks. The ordering script takes a clean MuJoCo Warp 3.17.0
tree. For SAT runs, apply the corresponding DexSim box-feature overlay to
the isolated copy and use the matching compiled adjoint. These external
engine builds and third-party asset originals are separate dependencies.
For a fresh run use only one visible GPU per process.

```bash
export DEXSIM_NEWTON_ARTIFACT_MODE=jit
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python scripts/benchmark/assembly/prepare_contact_order.py outputs/order
export PYTHONPATH="$PWD/outputs/order:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export LIFT_ASSETS="$PWD/assets"
mkdir -p "$LIFT_ASSETS"
base=https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/c78175e250ba36b0c131b8886bdce64eb77bb22a
for file in franka_emika_panda/panda.xml universal_robots_ur10e/ur10e.xml flexiv_rizon4s/flexiv_rizon4s.xml
do
    curl -fsSL "$base/$file" -o "$LIFT_ASSETS/${file##*/}"
done
curl -fsSL https://raw.githubusercontent.com/enactic/openarm_description/1717c4fa8948cb8156fb1eea48307f5634a269e2/assets/robot/openarm_v1.0/urdf/example/v1.urdf -o "$LIFT_ASSETS/v1.urdf"
(cd "$LIFT_ASSETS" && sha256sum -c - <<'SHA256'
c047a49f3c770ff2393e2a74f7e0fbd9d99080a305407254f8ff53ac053cde3b  panda.xml
b70f04e189cf97ca635657bb972cad3afaef5d04aa93074a21cffb019799ba69  v1.urdf
50775329294a1ad999c663600ac57979bc23ee64f3f09e541ea3298341625658  ur10e.xml
5bd33931cca3ecff96c8c6a7cc3a44d58472e78fe8483c564613e34a5b508a37  flexiv_rizon4s.xml
SHA256
)
unzip -q seed11-contact.zip
(cd "$LIFT_ASSETS" && sha256sum -c --quiet contact.sha256)
```

The contact archive is needed only for CAD scenes. AutoMate also needs
`$LIFT_ASSETS/automate/<part>/{plug,socket}.obj` for the independent
mesh check. Use the [original asset layout and builders](MANIPULATION.md#additional-assets)
to regenerate the packs from licensed assets in a separate tree.
Build the AutoMate supplements with `prepare_p0_automate` then
`prepare_p1_surface`. Keep the base files and supplements together.
Install Open3D 0.20.0, trimesh 4.12.2 and SciPy for the CPU audit.
An evaluation runs `audit_automate` on the new poses and writes per-scene
results in a sibling `mesh` directory. Archived vetoes apply only to
the exact archived trajectory.

## Evaluate a policy or repeat training

Replace `forge_nut` with any key above. Omit `--method` for both APG and
PPO. Omit `--control` for the two controllers on pin and FORGE nut.
Use `--dry-run` to verify inputs and print the expanded commands.
GPU jobs run sequentially and require a fresh output directory.

```bash
tool=examples/learning/diff_mujoco_rl/reproduce.py
python "$tool" evaluate forge_nut --control c0 --method apg
python "$tool" train forge_nut --control c0 --method apg
python "$tool" evaluate forge_nut --record forge_nut_c0_ppo_selected
python "$tool" train forge_nut --control original --method ppo
python "$tool" evaluate cube --level high
python "$tool" train cable --method ppo
```

Training includes a final replay under the published test conditions.
See `outputs/seed11/<operation>/<label>/evaluation/comparison.json` for
new counts and signed differences from the archive. Select a separate root
with `--out`. The wrapper never substitutes an archived trajectory for a
live result. For the two legacy camera studies the initial physical state
is restored after reproducing the original reset draw within tolerance.

* Standard runs use seed 11, 4,194,304 samples, eight intervals and
  256 evaluation environments. The 1,024-row nut stress test is an
  additional batch. The nominal training report is not its headline score.
* FORGE nut uses compensated integration by default. `original` selects the
  fifth PPO run with original integration on C1. Labels ending in
  `_selected` reproduce validation selection, with the final C1 PPO
  checkpoint already selected. `_cross` changes the evaluation integrator
  with the PPO weights fixed.
* State cable and cube continue medium checkpoints by default. Choose
  `--level high` for the other start. Both use 512 worlds and 24 steps
  per batch. APG uses 50 updates with value tails, KL bounds, paired
  proposal selection and development rollback. For the near-equal
  interaction comparison PPO uses 90 updates for cube and 74 for cable.
  PPO resumes optimizer state except on the medium cable start. These are
  continuation results on the differentiable engine. Independent Isaac Lab
  cross-evaluation and from-scratch runs use separate environments.
* `verify` also checks archived gradient controls. Use `evaluate --help`
  and `--record` to replay a specific comparison. Training is limited
  to full APG and PPO. A between-algorithm difference alone cannot isolate
  the effect of an individual gradient path.

## FORGE nut single-update diagnostic

The archive contains four additional starting policies. In each controller
and training method, use the validation checkpoint closest to 128 of 256
passes, preferring the earlier checkpoint for a tie. The PPO label here
refers to the origin of the actor. All probes take one gradient step.

```bash
python seed11/reproduce.py verify forge_nut
for case in forge_nut_c0_apg forge_nut_c0_ppo forge_nut_c1_apg forge_nut_c1_ppo
do
    python -m examples.learning.diff_mujoco_rl.nut_update_probe "$case"
done
```

The probe freezes the first 417 control steps for the derivative, backpropagates
through the next 32, calibrates execution amplitude on a separate stream
and runs each resulting policy closed loop on the same 768 stress episodes.
Inspect both the calibration and the actual blind command RMS. Matching is
approximate. The offline verifier sums the two origins per controller and
prints the step-449 and joint counts for unchanged, full and direct-only
directions. These 1,536 trials reuse scenarios across two starting policies.
They do not represent additional training seeds.

## Additional reference experiments

The optional **seed11-checks.zip** is an offline supplement. It contains
positions, goals and first-episode validity masks for state cable and cube,
plus the three historical contact, lift and target masks for OpenArm and
the cloth and soft RGB tasks. It runs independently of the policy bundle.

```bash
unzip -q seed11-checks.zip
python examples/learning/diff_mujoco_rl/reference_scores.py all
```

Replace `all` with `cube`, `cable`, `openarm`, `soft_camera` or
`cloth_camera`. The reference manifest pins the raw array hashes.
For native lift, `diff` denotes the differentiable backend and `lab` the
independent Newton (cable) or compatible OvPhysX (cube) evaluation.
`study` is the common start. The three PPO budgets are 50 updates
(`ppo`), near-equal interaction count (`budget`, the primary comparison)
and near-equal time (`eq`). The main criterion counts any valid hit.
`continuous10` and `last` are additional diagnostics.

The cable `cold` rows cover the original curriculum at checkpoint 2999,
its extension, the public reference, and the gradual curriculum on the
paired and fresh scenes. The cube `cold` rows compare the current and
legacy Panda on both backends. These reference runs require the original
external simulators to regenerate. This script scores their recorded
trajectories without importing those simulators.

OpenArm uses force versus state PPO controls over 25 final steps. The
two RGB tasks use 15 final steps. Compare APG with and without the direct
force path at 16-step (`apg`, `no_force`) and 4-step (`short`,
`state_short`) horizons. The 16-step APG row also appears in the policy
bundle. Do not count it as another independent experiment.
