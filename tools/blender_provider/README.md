# EmbodiChain Blender scene provider

Install the optional Linux worker in the same environment as GenSim with
`python -m pip install ./tools/blender_provider`. Select Blender 4.5 LTS using
`EMBODICHAIN_BLENDER_EXECUTABLE`. The plugin accepts packed local Blender
projects or self-contained GLBs and publishes a relocatable rigid scene.
A trusted service launcher can also supply a GLB through the 3DCodeFactory
sampling protocol. No model credentials or assets are bundled.

See the [configuration and feedback guide](../../docs/source/guides/scene_providers.md#blender-and-3dcodefactory)
and the [offline example](../../examples/gensim/blender_pick_place/README.md).

Run `python -m embodichain_blender /absolute/path/worker.yaml` to compute
request options. Repeat after editing the recipe, assets, converter, Blender
installation or generator settings. Use a private job directory on a local
filesystem with POSIX locking. A cancelled or failed job keeps its original key.
Use a fresh request seed for a new independent attempt.

Run `python -m pytest -q tools/blender_provider/tests` after installation.
The generator test uses a local sample adapter and the selected Blender application.
