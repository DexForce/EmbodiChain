(policy-playground)=
# Robot–Policy Composition & Playground

EmbodiChain pairs integrated robots from {doc}`robot_catalog` with runnable
policies through a lightweight metadata catalog (`embodichain.policy_registry`),
a reusable composition & controller runtime (`embodichain.lab.policy`), a
unified CLI (`embodichain playground`), and automatic discovery in DexPilot MCP.

## Discover Policies for a Robot

Start from the robot catalog to see which robots have registered runnable
policies, without importing PyTorch, ONNX Runtime, or DexSim:

```bash
# Show all robots together with their registered policy counts (* marks a default)
embodichain list-robot

# Show only robots that have runnable policies
embodichain list-robot --with-policies

# List all registered runnable policies (alias: embodichain list-policy)
embodichain playground list

# Filter policies for a specific robot, physics backend, or DexPilot support
embodichain playground list --robot UnitreeG1
embodichain playground list --robot MicroDuck --session-ready
embodichain playground list --family rl_bundle --json

# Inspect full binding, timing, DexPilot capability schema, and local cache status
embodichain playground info g1-flat-ppo-newton
```

### Official Built-in Policies

Installing `embodichain[extensions]` registers official policies via the
`embodichain.policies` entry point:

| Policy ID | Robot ID | Family | Execution Mode | Physics | Control Hz | DexPilot Session |
|---|---|---|---|---|---|---|
| `g1-flat-ppo-newton`* | `UnitreeG1` | `rl_bundle` | `continuous` | `newton` | 50 Hz | Yes |
| `anymal-c-newton-velocity`* | `ANYmalC` | `motion_profile` | `continuous` | `default` | 50 Hz | Yes |
| `rp1-partymimic-sparse5`* | `RoboPartyRP1` (`28dof`) | `onnx_controller` | `episodic` | `newton` | 50 Hz | Via `rp1_loaded_step_up` |
| `microduck-walking`* | `MicroDuck` | `onnx_controller` | `continuous` | `newton` | 50 Hz | Yes |
| `microduck-velstand` | `MicroDuck` | `onnx_controller` | `continuous` | `newton` | 50 Hz | Yes |
| `microduck-standup` | `MicroDuck` | `onnx_controller` | `episodic` | `newton` | 50 Hz | Yes |
| `microduck-sitstand` | `MicroDuck` | `onnx_controller` | `episodic` | `newton` | 50 Hz | Yes |
| `microduck-roulade` | `MicroDuck` | `onnx_controller` | `episodic` | `newton` | 50 Hz | Yes |
| `microduck-kick-left` | `MicroDuck` | `onnx_controller` | `episodic` | `newton` | 50 Hz | Yes |
| `microduck-kick-right` | `MicroDuck` | `onnx_controller` | `episodic` | `newton` | 50 Hz | Yes |
| `microduck-ground-pick` | `MicroDuck` | `onnx_controller` | `episodic` | `newton` | 50 Hz | Yes |

`*` marks the default policy launched when you pass `--robot <ID>` without an
explicit policy ID.

## Prepare Artifacts and Launch in Playground

`embodichain playground run` opens the interactive desktop viewer by default and
automatically downloads missing weights into the shared policy cache
(`EMBODICHAIN_POLICY_CACHE` or `~/.cache/embodichain/policies`).

```bash
# Pre-download and verify artifacts ahead of time (or offline-verify with --offline)
embodichain playground prepare g1-flat-ppo-newton
embodichain playground prepare --robot MicroDuck

# Run directly by policy ID (auto-selects its bound robot)
embodichain playground run g1-flat-ppo-newton

# Run by robot ID (auto-selects the robot's default policy)
embodichain playground run --robot MicroDuck

# Headless smoke rollout with a fixed velocity command
embodichain playground run anymal-c-newton-velocity \
  --headless --command 0.8 0.0 0.0 --control-steps 200 --json

# WebRTC viewport (for supported policies)
embodichain playground run g1-flat-ppo-newton --web

# Run a local train-rl checkpoint directory directly
embodichain playground run --run outputs/my_rl_run --headless --episodes 1
```

Use `--no-auto-prepare` or `--offline` to require locally cached artifacts
without network access.

## Compose Robots and Policies in Python

Applications can discover compatible policies, build a validated
`ComposedRobotPolicy` bundle, and step a unified `RobotPolicyController`:

```python
from embodichain.policy_registry import find_policies_for_robot
from embodichain.lab.policy import (
    PlaygroundRunOptions,
    compose_robot_policy,
)

# 1. Discover policies applicable to an integrated robot
candidates = find_policies_for_robot("UnitreeG1")

# 2. Compose robot configuration + policy specification + control timing
composed = compose_robot_policy("UnitreeG1", "g1-flat-ppo-newton")
print(composed.robot_cfg, composed.control_timing)

# 3. Prepare weights and launch either a Playground session or a controller
composed.prepare()
with composed.create_playground(
    PlaygroundRunOptions(headless=True, control_steps=100, command=(0.5, 0.0, 0.0))
) as session:
    result = session.run()
    print(result.to_dict())
```

To embed a policy inside your own `SimulationManager` loop without using a
Playground session, call `composed.attach(robot, sim=sim, device="cpu")` or
`attach_policy_to_robot(sim, robot, policy_id)` to obtain a bound and reset
`RobotPolicyController` (`reset`, `set_command`, `step`, `close`).

## Declarative YAML Composition

Standalone `RobotPolicyCfg` YAML files (`schema_version: 1`) capture a
reproducible robot + policy + runtime selection without altering strict Gym
task deployment configs:

```yaml
schema_version: 1
robot:
  class_type: UnitreeG1
  overrides:
    uid: g1_playground
policy:
  id: g1-flat-ppo-newton
  command: [0.5, 0.0, 0.0]
runtime:
  physics: newton
  viewer: true
  duration: 10.0
```

Launch from the CLI or Python:

```bash
embodichain playground run --config my_g1_playground.yaml
```

```python
from embodichain.lab.policy import compose_from_yaml

composed, cfg = compose_from_yaml("my_g1_playground.yaml")
```

## DexPilot MCP Integration

The DexPilot capability MCP server (`embodichain.mcp.capabilities`) reads from
the same `embodichain.policy_registry` catalog alongside directory capability
YAMLs:

* `list_capabilities(robot_id=..., variant=..., family=...)` lists both bundled
  capability YAMLs (such as `fr3_hand_pick_place` and `ur5_pgi_pick_place`) and
  every session-attachable policy in `embodichain.policy_registry` (including
  official flat-velocity RL bundles via `FlatVelocityRLSessionAdapter`,
  ANYmal-C, RP1 PartyMimic, and MicroDuck behaviors).
* `prepare_capability(capability, device=...)` materializes weights into the
  shared policy cache and generates a ready-to-attach capability YAML in the
  server's data directory via `python -m embodichain.lab.policy._prepare_capability`.
* `execute_capability(...)` automatically adapts stepping to each capability's
  `execution_mode`: `episodic` skills step with `until="controllers_idle"`,
  while `continuous` locomotion policies step for a bounded `duration_s` /
  `steps` horizon (defaulting to `default_duration_s` or `5.0` seconds).

See {doc}`dexsim_session_controllers` for low-level `ControlHub` session
attachment details.

## Register Custom Policies

Third-party packages can expose new policies through the
`embodichain.policies` entry point without importing heavy dependencies at
discovery time:

```toml
[project.entry-points."embodichain.policies"]
acme = "acme_policies.catalog:POLICY_SPECS"
```

Alternatively, pass a standalone manifest YAML (`schema_version: 1`) directly
to `embodichain playground list --manifest`, `info --manifest`, `prepare
--manifest`, or `run --manifest`, or register dynamically with
`embodichain.policy_registry.register_policy_spec(...)`.

See {doc}`/api_reference/policy_composition` for the complete Python API.
