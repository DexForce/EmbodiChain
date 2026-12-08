# External task package

This standalone Python project registers `ExternalSlider-v0` with EmbodiChain.
It uses the core Gym environment and ships its own YAML and a one-joint robot
URDF. Copy this entire directory to start a project outside EmbodiChain.

## Install and discover

With a compatible EmbodiChain core installed, run these commands from this
project's root.

```bash
python -m pip install -e '.[test]'
embodichain list-task --category classic_control
embodichain show-task embodichain_external_task_example.tasks:slider
python -m pytest tests
```

When developing against the same EmbodiChain source checkout, install the core
at the same time to use its local version. Run the command from the
EmbodiChain repository root.

```bash
python -m pip install -e . -e './templates/external_task[test]'
```

## Run the slider

Use the installed package to reset one headless CPU environment and move the
slider along its prismatic joint.

```bash
python -m embodichain_external_task_example
```

## Adapt the project

- Rename the distribution, Python package, and entry point in
  `pyproject.toml`. The value in `[project.entry-points."embodichain.tasks"]`
  points to the task package.
- Give each deployment a unique ID. Use it in both `@register_env` and the
  deployment YAML. Import each task module from the task package's
  `__init__.py` so discovery registers it.
- Keep task configurations under `tasks/configs/tasks/<category>/<task>/`
  inside the Python package. Use owner-relative paths such as `./slider.urdf`
  for local assets and declare each resource type in the package-data list.
- Update the registration test to check your task ID and packaged resources.
