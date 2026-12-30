embodichain.data_pipeline.datasets
==================================

.. currentmodule:: embodichain.data_pipeline.datasets

Overview
--------

Datasets and samplers for live simulation and bounded resident numeric data.
:class:`OnlineDataset` consumes trajectory data streamed through the
:mod:`~embodichain.data_pipeline.engine`, while the chunk samplers
(:class:`UniformChunkSampler`, :class:`ChunkSizeSampler`,
:class:`GMMChunkSampler`) carve that stream into training chunks.

   .. rubric:: Classes

   .. autosummary::

      OnlineDataset
      UniformChunkSampler
      ChunkSizeSampler
      GMMChunkSampler
      SequenceSpecCfg
      BatchSource
      OnlineDataSource
      TensorDataSource
      LeRobotFieldMappingCfg
      LeRobotDataSource
      OfflineDataset
      SequenceDataset
      DataBudgetExhaustedError
      DataUnavailableError
      TensorShardStore
      TensorCacheCfg
      TensorCacheEntry
      TensorCache

   .. rubric:: Schema utilities

   .. autosummary::

      validate_data_schema
      data_schema_fingerprint

.. automodule:: embodichain.data_pipeline.datasets
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: embodichain.data_pipeline.datasets.online_data
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: embodichain.data_pipeline.datasets.sampler
   :members:
   :undoc-members:
   :show-inheritance:

Reusable causal training batches
--------------------------------

``BatchSource`` implementations return independently owned TensorDicts with
``obs``, ``actions``, ``valid``, ``loss_mask`` and available source metadata.
``SequenceSpecCfg`` defines history and prediction windows, accepted-segment
boundaries and optional generation filtering. Sampling is episode-uniform;
invalid or discontinuous spans pad rather than become training transitions.

``OnlineDataSource`` preserves the engine's lock, worker checks and shared
delivery quotas. Its caller continues to own start, refill, waits and stop.
``TensorDataSource`` serves explicit resident CPU episodes; ``LeRobotDataSource``
loads numeric columns through the optional official SDK with an explicit
resident-memory limit and schema/column mapping. SDK caches and bounded staging
are separate from that resident tensor limit. Large out-of-core visual loading
is outside this backend's contract.

``SequenceDataset`` supplies common item or prebatched PyTorch iteration for
live and resident sources. ``OfflineDataset`` is its compatibility alias. Stored
cardinality does not imply an epoch length; set ``max_batches`` for finite
iteration. ``OnlineDataset`` retains its existing chunk interface and accepts
an opt-in ``sequence`` plus explicit ``schema`` for the common context contract.
It delegates context iteration to ``SequenceDataset``. Quota exhaustion,
``DataUnavailableError`` and permanent source failures propagate without hidden
retry. Production, bounded waiting and refill remain caller-owned.

All source constructors use ``validate_data_schema``: action semantics (or
representation) and a positive control period are required. Optional observation
timing must be pre-action. Feature names, dtypes and declared versions are
validated consistently. ``data_schema_fingerprint`` hashes finite JSON schema
metadata, including ordered names and supplied transformation/normalization
versions; it does not identify trajectory content or infer missing semantics.

.. automodule:: embodichain.data_pipeline.datasets.sequence
   :members:

.. automodule:: embodichain.data_pipeline.datasets.sources
   :members:

.. automodule:: embodichain.data_pipeline.datasets.lerobot
   :members:

.. automodule:: embodichain.data_pipeline.datasets.offline_data
   :members:

.. automodule:: embodichain.data_pipeline.datasets.sequence_data
   :members:

.. automodule:: embodichain.data_pipeline.datasets.schema
   :members:

Shared L2 tensor retention
--------------------------

``TensorCache`` owns byte- and entry-bounded CPU tensor snapshots. Callers select
explicit keys and row offsets; no training sampler or mixing policy is built in.
FIFO retention supports ODS retirement, while LRU supports immutable disk shard
reads. Public insertion and indexed reads return independent storage. The cache
belongs to its creating process/thread and does not provide persistence.

``OnlineDataEngine.configure_l2_cache`` attaches automatic retirement capture to
a READY grouped CPU engine. Capture must finish before reuse authorization;
history reads never earn online optimizer credits. DAgger retains every training
row in disk shards regardless of memory eviction.

.. automodule:: embodichain.data_pipeline.datasets.tensor_cache
   :members:
   :no-index:

Offline dataset inspection
--------------------------

Immutable tensor corpora can use append-only, content-addressed shards.
Manifests preserve every recorded row while a byte-limited read cache changes
only residency. Indexing metadata still grows with history; the cache limit
is not a bound on total application memory.

.. automodule:: embodichain.data_pipeline.datasets.tensor_shards
   :members:
   :no-index:

Validate saved episode/frame metadata, feature values, segment boundaries,
and optional media evidence without constructing a simulator. Quality-aware
split manifests group source episodes and their derived fragments so one
lineage cannot cross train, validation, and test partitions.

See :doc:`/guides/offline_expert_datasets` for CLI and Python examples,
diagnostic reports, quality evidence and split-manifest consumption.

.. automodule:: embodichain.data_pipeline.datasets.inspection
   :members:

Reference motion clips
----------------------

``MotionLibrary`` stores floating-root reference clips on one device. It loads
explicit joint and quaternion conventions, resamples headerless CSV inputs and
writes portable NPZ archives. Current and future queries return owned tensors;
future offsets hold the endpoints of each clip instead of crossing boundaries.
Task-specific turn windows belong to the tracking evaluation protocol.

.. automodule:: embodichain.data_pipeline.datasets.motion
   :members:
   :no-index:

.. automodule:: embodichain.data_pipeline.datasets.motion.library
   :members:

.. automodule:: embodichain.data_pipeline.datasets.motion.archive
   :members:

Motion corpora and source formats
---------------------------------

``build_corpus`` returns a validated ``MotionCorpus``. Iterate ``splits()``
to inspect clip names and frame counts. ``write_retargeted`` accepts a
``ConvertedSplit`` for each split and checks target layout and pose isolation.
``MotionSplit.verify(digest, names)`` compares a checkpoint or loaded library
with the manifest. Use ``MotionSplit.verify_archive(joints)`` to read the
split's NPZ and verify its layout, clip order and state digest on disk
before starting a simulator.
``MotionSplit.sources`` and ``MotionSplit.groups`` follow the order of
``MotionSplit.names``. Pair the corpus digest with the checkpoint and use
``MotionCorpus.verify_pair`` to reject substitutions after selection.

.. automodule:: embodichain.data_pipeline.datasets.motion.corpus
   :members:

.. automodule:: embodichain.data_pipeline.datasets.motion.sources
   :members:

.. automodule:: embodichain.data_pipeline.datasets.motion.sources.party
   :members:

.. automodule:: embodichain.data_pipeline.datasets.motion.sources.any4hdmi
   :members:

.. automodule:: embodichain.data_pipeline.datasets.motion.sources.bones_seed
   :members:

Offline motion retargeting
--------------------------

Map a selected corpus, a single reference library or a BVH recording to
a target rig. Rig resources are robot-owned. The returned directory
contains portable 50 Hz archives for all tracking methods.

Supply a :class:`~embodichain.compute.motion.RetargetRig` for robot input
or a mapping file for BVH input. The solver and converter share the
motion records in :mod:`embodichain.compute.motion`.

.. autofunction:: embodichain.data_pipeline.retargeting.load_bvh

.. autofunction:: embodichain.data_pipeline.retargeting.retarget

Adaptive motion starts
----------------------

``MotionStartSampler`` samples clip-local time bins from uniform, current
low-return and historical low-return distributions. Simultaneous returns in one
bin are averaged before updating its score. Checkpoints retain motion identity,
visits, return estimates and historical weights; callers own the sampling RNG.

Set ``MotionStartSamplerCfg.clusters`` to balance the uniform mass over
occupied reference clusters. With a positive ``failure_fraction``, call
``record_ends`` on completed rows before reset. Supply their final reference
frames and physical termination flags, including false flags for timeouts.
The sampler backs up one bin within each clip and saves failure statistics
with the return history. Both options default to zero.

.. automodule:: embodichain.data_pipeline.datasets.motion.sampling
   :members:
   :no-index:
