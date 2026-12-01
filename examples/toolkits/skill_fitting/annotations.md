# Trajectory annotation handoff

An agent, the DexEChain workbench and a saved annotation all provide the
same JSON input. EmbodiChain owns validation, interpretation and the native
compiler. See the [headless example](README.md) for the fitting command.

Use `embodichain.data_pipeline.trajectory_annotations.AnnotationStore` to bind
a document to `FrameSourceInfo`. Call `initialize(info)`, read
`snapshot()["document"]`, and pass the edited `segments` and its `revision`
to `save`. Saving checks both the revision and the bytes currently on disk.
The source identity comes from the content and selected recording stream.
Use the packaged frame clock in `frame_clock.npz` to map video frame
presentation intervals to the original control clock. Joint data carries its
own recorded timestamps or an explicitly supplied control period.

- Source identity, frame count and timing are checked when opening a document.
  Moving the entire recording bundle retains its content identity.
- A segment is one zero-based inclusive interval with `id`, `label`,
  `start_frame`, `end_frame` and optional `note`. Intervals on this track
  cannot overlap. `core_interval` uses the same inclusive frame bounds and
  must lie inside the segment.
- Version 4 adds optional `participant`, `object_id` and
  `source_event_ticks`. The participant names a configured control part or
  participant selection. The object ID names a scene object. Events map stable
  IDs to zero-based indices on the original control clock and must lie in the
  annotated interval after projection to that clock. Files from versions 1–3
  remain readable.
- Native fitting uses the explicit participant and object when provided.
  The compiler records event ownership and rejects conflicting ticks. The
  fitted core owns a half-open interval of control samples. Samples before and
  after the core keep their original commands, both in the compiled Task
  Program and in the optional standalone `skills.yaml` export.

A browser edit or an agent proposal requires the same fitted inputs and the
same physical qualification before it can be collected for training.
