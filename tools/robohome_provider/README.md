# EmbodiChain RoboHome provider

This Linux plugin calls a separately installed RoboHome checkout through its public launcher. It publishes GenSim rigid scene v1. The worker has been exercised with RoboHome efcdac134940671bcfcd8675af619d88aa3fbc87 and the GenSim external-provider workflow. No upstream code or furniture assets are distributed in this package.

## Install and run

In the EmbodiChain GenSim environment, install the adapter from the repository root with `python -m pip install ./tools/robohome_provider`. The optional upstream installation needs its own supervisor, Blender and supervisor site packages. From the upstream checkout run `scripts/setup_env.sh python3.10` for a shell-only installation. The default supervisor and Blender executable names are `python3.10` and `blender`. Configure absolute paths when using a separate environment.

Run the native integration example from the repository root with a fresh output directory:

```bash
python tools/robohome_provider/examples/cup_tray.py /path/to/output \
    --embodichain "$PWD" \
    --robohome /path/to/external/RoboHome
```

The example builds the bundled one-bedroom shell with seed 42. Its locally authored GLBs provide a table, cup and tray. An EmbodiChain RT camera renders the task view. The example measures visible bounding boxes using native instance masks and injects scripted task interpretation, grounding and plan responses. Then it submits the task-conditioned request through the installed provider, qualifies the actual package, prepares a trusted dual-UR5 deployment and executes it. The default fixture uses a supplied top-down cup grasp. `--sampled-grasp` exercises native label preparation and automatic selection. Execution reports retain failed attempts.

## Run configuration

```yaml
scene_provider:
  id: robohome
  profile:
    worker_config: /absolute/path/to/worker.yaml
  options:
    mode: shell
    floorplan_id: demo_1br
    seed: 42
    # task_assets_sha256: <SHA-256 of the optional local task asset recipe>
scene_wait_timeout_s: 7200
prepare_grasps: true
```

Worker YAML may contain `checkout`, `revision` (full git SHA), `jobs_root`, `python`, `blender`, optional `floorplans` (a RoboHome plans library JSON), `task_assets` (a task fixture recipe with per-asset mesh hashes), `runtime_env`, and `release_lock`. The same fields can be supplied inline instead of using `worker_config`. Path fields for stored data are relative to the worker YAML. Use absolute locations for the executables and RHG environment values.

`floorplan_sha256` optionally pins the selected plan record, hashed as UTF-8 compact, sorted-key JSON using Python's default ASCII escaping. A repeated idempotency key reopens the same job, including a failed job. Use a new key for an independent attempt. GenSim writes a portable job reference; the worker store and the pinned installation are needed for resumption. Use the existing inspect, resume and cancel functions with that reference. Cancellation is cooperative. A lost worker returns unknown and retains its case for diagnosis.

## Furnished mode

Select `mode: furnished` and pass `release_sha256`, the digest of the configured release lock JSON. Its `files` map must pin the actual runtime template, annotation index, prepared SQLite pool, sibling receipt, and collision mapping. Additional asset inventory files can also be pinned. Supply RHG_ROOTFS, RHG_LIBRARY_ROOT, RHG_RUNTIME_TEMPLATE, RHG_PREPARED_ASSET_POOL and RHG_COLLISION_FRAME_MAPPINGS through `runtime_env`. Follow upstream installation and data-use terms. This path runs prepare, execute and audit and selects the recovery-aware final output. Live official furniture selection requires a matching external release.

## Output

`generated_scene.json` indexes the USDZ prims, local Y-up GLBs, poses, physical parameters and artifact digests. `home_semantics.json` retains the original metric plan, source/world translation, source physics, shell connectivity, entity mapping and fixture collision-check result. The world origin is the center of the selected living room. House geometry and furniture are immobile bodies. Doors use fixed saved-pose proxies for v1. Small local task assets may be dynamic with declared mass and per-body local collision boxes. The source connectivity describes the original shell. Task fixture checks detect inter-body penetration, not embodiment-specific reachability or whole-home navigation success.

The reference is offline RGB generated from the candidate, and the demo uses it as the input of the second run. The upstream furnish branch accepts role descriptions and preserves the GenSim reference identity. Native task qualification is responsible for matching actual roles and detecting infeasible placements. The currently implemented floorplan input is a record in a metric plan library. The adapter keeps upstream case logs and never represents a missing furnished release as a successful furnished job.
