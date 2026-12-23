(feature-domain-randomization)=
# Domain Randomization

Vary physical parameters, visual appearance, camera calibration, scene
layouts, and motion trajectories across parallel arenas or offline
demonstration cohorts. Choose the randomization layer that matches when
variations happen and whether each episode must pass physical acceptance
checks.

![Comparison of task variants in the expansion showcase](/_static/examples/featured/expansion.jpg)

*Scene, motion, and appearance variations inspected side by side in the
{doc}`expansion showcase </examples/expansion>`.*

## Choose a randomization layer

```mermaid
flowchart LR
    Need["What do you need to vary?"]
    Need -->|"Online per-reset / per-step<br/>during RL or rollout"| Events["Gym EventManager<br/>env.events"]
    Need -->|"Gradient-guided worst-case<br/>physics during APG"| AdvDR["Grad-AdvDR<br/>env.differentiation.params"]
    Need -->|"Hierarchical multi-object<br/>tabletop layouts"| Scene["Scene Services<br/>prepare_scene_randomization"]
    Need -->|"Offline validated demo<br/>dataset with receipts"| Expansion["Expansion Engine<br/>embodichain expansion"]
```

| Need | What you can vary | Mechanism | Authoritative reference |
| --- | --- | --- | --- |
| Online uniform randomization in Gym tasks | Rigid/articulation mass & CoM, materials, lights, indirect lighting, camera extrinsics/intrinsics, object/EEF/joint/target poses, object scale | `EventManager` (`startup`, `reset`, `interval`) with seeded per-term RNG streams | {doc}`/overview/gym/event_functors` |
| Grouped & hierarchical scene layouts | Support-tree groups (e.g., tray + contents) and member XY/yaw with mesh-bounds and separation checks | `SceneRandomizationPolicyCfg` and `prepare_scene_randomization` | {doc}`/overview/sim/scene/workflows` |
| Offline validated demonstration expansion | Scene layout (`scene_first` / `robot_first`), mass scale & friction, grasp/via-point/timing variations, and material/light/camera visual profiles | `Expansion Engine` cohort/rolling scheduling, physical acceptance checks, and commit receipts | {doc}`/overview/generative_sim/expansion_engine` |
| Adversarial physical parameter search | Bounded physical parameters (such as body mass) optimized by gradient ascent against policy loss | `Grad-AdvDR` over `env.differentiation.params` during `DifferentiableTrainer` updates | {doc}`/overview/rl/adversarial_dr` |
| Per-arena 3DGS appearance variation | `color_gain`, `opacity_gain`, uniform `scale`, and `visible` toggles sharing point buffers | `set_gaussian_visual_state()` and immutable `point_opacities` / `sh_coefficients` variants | {doc}`gaussian_splatting` |

## How Gym randomization connects to Expansion Engine

- Use **Gym `EventManager`** when a policy or script already owns the episode
  loop and wants fast, deterministic `startup`, `reset`, or `interval`
  perturbations on every environment step.
- Use **Scene Services** (`prepare_scene_randomization`) when you want a batch
  of collision-free multi-object layouts before committing to physics
  execution.
- Use the **Expansion Engine** when you want an auditable offline dataset from
  a configured Task Program deployment: the engine proposes scene, physical,
  motion, or visual candidates, checks robot reachability and physical task
  success, and separates confirmed physical episode counts (`committed`) from
  archived observation variants (`observation_variants`). See
  {doc}`/overview/generative_sim/expansion/concepts` and
  {doc}`/overview/generative_sim/expansion/execution` for scheduling and
  verification contracts.

## Prerequisites and limitations

- **Managed differentiable tasks**: Ordinary `EventManager` randomization terms
  do not run inside managed `DifferentiableEnv` transitions; use `Grad-AdvDR`
  with CUDA and a DexSim DexUni MuJoCo adjoint build instead.
- **Layout previews vs. physical acceptance**: Grouped scene randomization
  checks mesh bounds and pairwise separation without advancing physics; run a
  task rollout or Expansion Engine job to verify physical stability and task
  completion.
- **Expansion Engine cohort scope**: Native cohort collection applies one
  visual profile per World per job, and changing physical topology requires a
  separate deployment World. Automatic propagation of `TaskSpec` constraints
  into expansion jobs remains planned.
- **Reproducibility**: Seeded `EventManager` streams are isolated by term name,
  mode, and call order; renaming a term changes its random sequence, and
  physics/rendering outputs can still differ across devices or software
  versions.

## Minimal runnable start

### 1. Inspect an offline Expansion Engine job (no physics started yet)

From a source checkout with `embodichain[extensions]` installed:

```bash
embodichain expansion preflight --job examples/expansion/engine/job.default.yaml
```

### 2. Generate grouped tabletop scene layouts on CPU

```bash
embodichain run-example expansion/grouped_scene_randomization/run \
  --output-root outputs/tabletop_four_bases_demo
```

Add `--render --preview` (requires a Vulkan GPU, FFmpeg, and Viser) to render
comparison panels and inspect layouts in the browser.

### 3. Run gradient-based adversarial physics randomization (CUDA)

```bash
HOVER=embodichain/extensions/tasks/configs/tasks/classic_control/differentiable_hover
embodichain train-rl --config "$HOVER/agents/apg.yaml"
```

## Where to go next

- **Gym events & custom functors**: {doc}`/overview/gym/event_functors` and
  {doc}`/guides/custom_functors`.
- **Expansion Engine**: {doc}`/overview/generative_sim/expansion_engine`,
  {doc}`/overview/generative_sim/expansion/scene`,
  {doc}`/overview/generative_sim/expansion/trajectory`, and
  {doc}`/overview/generative_sim/expansion/visual`.
- **Hands-on tutorial & gallery**: {doc}`/tutorial/data/expansion` and
  {doc}`/examples/expansion`.
- **Scene & adversarial DR**: {doc}`/overview/sim/scene/workflows`,
  {doc}`/overview/rl/adversarial_dr`, and {doc}`workspace_analyzer/index`.
