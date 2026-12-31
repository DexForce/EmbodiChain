# Visual Expansion

A different image can describe the same physical motion. Track the
episode identity together with the camera, lighting and material settings
so that image counts and demonstration counts stay separate.

## Read the RGB-D job

From the repository root, inspect the bundled camera configuration.

```bash
embodichain expansion preflight --job examples/expansion/engine/job.rgbd.yaml
```

This job requests two episodes, enables media capture and selects the
`combined` profile in `visual.yaml`. Its three changes affect different
parts of the observation.

| Setting | Change in the sample profile | What to compare |
| --- | --- | --- |
| Material | Set the cube's base color and roughness. | Color and highlights on the same faces. |
| Light | Change the main light's color and intensity. | Shadows and contrast across the scene. |
| Camera | Multiply focal length by 1.02 and shift the overhead camera by 2 cm along X. | Framing, calibration and the depth image. |

```{literalinclude} ../../../../../examples/expansion/engine/job.rgbd.yaml
:language: yaml
:start-at: capture_media:
```

## Count episodes and frames

For native cohort collection, the host applies one appearance to the
World before execution. All rows share that profile. To collect another
appearance, choose another profile and a fresh job output directory.
For a rollout with `T` control steps, capture includes the initial
observation and one after each step, giving `T + 1` observations.

Archived observation variants can also refer to an existing physical
episode. In the [inspection report](execution.md#read-the-report),
`committed` counts confirmed physical episodes and `observation_variants`
counts archived variants. Multiple camera streams do not increase the
physical episode count.

## Compare results

In the [expansion showcase example](https://github.com/DexForce/EmbodiChain/blob/main/examples/expansion/engine/showcase/README.md), select the
same task phase for the baseline and combined case. Compare the tool
path first, then the RGB and depth panels. Inspect the saved calibration
if the image shifts while the physical poses are unchanged.

For camera setup, see [Capture RGB-D](../../../tutorial/data/camera.rst).
For dataset handling, see [Gym recording](../../gym/recording.md).
