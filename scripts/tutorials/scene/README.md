# Randomize grouped objects

Run the exercise from the repository root with the Scene Engine dependencies.

```bash
python -m scripts.tutorials.scene.grouped_scene_randomization --output-root outputs/first-layouts
```

The script copies the registered TabletopFourBases export into a fresh
workspace. Compare the number of changed poses in each saved layout.
Set a different seed in [the policy](shared_scene_randomization.yaml)
and choose a new output directory. Use `--preview` to inspect the layouts
in Viser or `--render` to save comparison frames with the GPU renderer.

For the procedural tabletop and robot experiments, start with
[tabletop_recipe.py](tabletop_recipe.py) and [robot_workspace.py](robot_workspace.py).
