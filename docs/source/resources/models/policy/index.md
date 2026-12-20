# Policy Models: Generating Robot Actions

| Model | Inputs | Prediction | Example |
| --- | --- | --- | --- |
| [NMG](nmg.md) | Joint state, tool pose, current goal or ordered waypoints, previous action | Joint position and velocity targets | [Moving targets](nmg.md#track-moving-targets) and [Franka and PiPER waypoints](https://github.com/DexForce/EmbodiChain/tree/main/examples/sim/motion/planners/nmg) |
| [Locomotion](locomotion.md) | MicroDuck observations or RP1 state and references | Raw actions or joint targets | MicroDuck and PartyMimic |
| [ACT](act.md) | Camera images and measured joint positions | A chunk of future actions learned from demonstrations | [Visual PushCube](https://github.com/DexForce/EmbodiChain/tree/main/examples/learning/act) |

```{toctree}
:hidden:

nmg
locomotion
act
```

## Original papers

| Model | Paper |
| --- | --- |
| NMG | Yang et al. (2026). [Neural Motion Generator: Learning Ordered Multi-Goal Motion without Demonstrations](https://arxiv.org/abs/2612.18506). [BibTeX](nmg.md#references) |
| ACT | Zhao et al. (2023). [Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware](https://www.roboticsproceedings.org/rss19/p016.html). [BibTeX](act.md#references) |
