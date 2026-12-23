# MicroDuck Motion Lab

Five metre-scale render bays for EmbodiChain DexUni policy replays share the
same wood, concrete, and rubber palette. The camera and floor markings use
the [venue layout](../../../../extensions/src/embodichain/extensions/playground/presentations/motion_lab/layout.json). Ball, platform, wheel and wall poses follow
the captured simulation rather than the presentation geometry.

| Bay | Framing |
| --- | --- |
| Motion floor | A low camera shows both feet, the floor marks and the landing area |
| Ball court | A fixed view follows the kick across the full field of view and a close view follows balance |
| Roller lane | Longitudinal marks and a low three-quarter camera reveal wheel motion |
| Air lab | A wide shot includes the take-off ledge and soft landing surface |
| Climb bay | The wall opening and exterior ticks show height and contact; the table uses a side view |

## Reproduce

For a live view use `embodichain playground run microduck-basketball`. The
viewer shares this venue, lighting, materials and camera framing, and follows
the measured motion without waiting for future frames. The offline workflow
below smooths the camera over the full recording.

From a prepared EmbodiChain installation, capture a DexUni replay, fetch
the versioned presentation inputs, and render the same actor's timeline.

```bash
embodichain run-example learning/microduck_policies --prepare --policy roulade
embodichain run-example learning/microduck_policies \
  --policy roulade --trace --no-video --output outputs/microduck_motion_lab
embodichain run-example learning/microduck_policies/motion_lab --prepare-assets

SDL_VIDEODRIVER=dummy embodichain run-example learning/microduck_policies/motion_lab \
  --policy roulade --traces outputs/microduck_motion_lab/traces \
  --output outputs/microduck_motion_lab/segments --width 1920 --height 1080 --spp 6
```

Use `--h1-assets` to supply a local texture directory and `--layout` to
select a different venue plan. `--still 0.36 --wide` captures an establishing
shot. For a local trace, use its policy ID and optionally pass a bay from
the layout, such as `--policy backflip --bay air`. The optional render step uses DexSim OfflineRT and a supported NVIDIA
GPU. The policy preparation and headless DexUni replay use the base example.

The pose archive and the local geometry sidecar are distinct files. The
renderer checks the sidecar hash before consumption. Geometry sidecars
contain upstream robot geometry and retain the corresponding source licenses.
The earlier combined archive format remains readable for local captures.

[Published demo pack](https://huggingface.co/datasets/DexForceAI/embodichain_data/tree/109d642993888b1f749e18af1e2e01484842d5e3/demo/microduck_motion_lab/v1)
contains the venue plan, CC0 Poly Haven PBR maps adapted for H1 Motion Lab, and
their attribution. The archive and its files are checksum-verified.
