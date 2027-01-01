embodichain.learning.models
===========================

.. currentmodule:: embodichain.learning.models

General neural networks and feature normalization
-------------------------------------------------

These components support supervised learning and RL without importing RL,
TensorDict or simulation. ``build_mlp_from_cfg`` constructs an MLP from a network
configuration; ``EmpiricalNormalizer`` stores feature moments as module buffers.
Its default scale is standard deviation plus epsilon. ``variance_epsilon=True``
selects the square root of variance plus epsilon squared, and ``clip`` optionally
bounds normalized features. The ``scale`` property also supports output decoding.
RL policy interfaces and construction belong to
:doc:`embodichain.learning.rl.policies`.

.. autosummary::

   MLP
   ImageMLP
   EmpiricalNormalizer
   build_mlp_from_cfg

.. automodule:: embodichain.learning.models
   :members:
   :undoc-members:
   :show-inheritance:

MLP and configuration builder
-----------------------------

``build_mlp_from_cfg`` reads ``type`` and ``network_cfg``. Two options select what
a network reads from a flat input:

- ``type: mlp`` with ``input_slice: [start, stop]`` reads only the features
  ``start`` to ``stop - 1``. Without it the network reads the whole input.
  ``orthogonal_init`` accepts ``False``, ``True`` (``sqrt(2)`` hidden gain,
  ``0.01`` output gain, zero bias), a ``{hidden_gain, output_gain}`` mapping,
  a single float, or a per-layer sequence. For differentiable algorithms
  (``apg`` / ``apg_actor_critic`` / ``hybrid_apg``), omitted ``orthogonal_init`` defaults to
  ``True`` at policy construction time unless explicitly set to ``False``.
- ``type: image_mlp`` builds an ``ImageMLP``, which reads one image stored
  inside the flat input and nothing else. ``image_shape`` is
  ``[channels, height, width]`` and ``image_offset`` is the index of the first
  image element (default ``0``); the image takes the next
  ``channels * height * width`` elements, channel first. Three convolutions
  (kernels 8, 4 and 3 with strides 4, 2 and 1) encode it, so height and width
  must be at least 36, and an MLP head with ``hidden_sizes`` maps the features
  to the output.

.. code-block:: yaml

   policy:
     actor:
       type: image_mlp
       network_cfg:
         image_shape: [3, 64, 64]
         image_offset: 1595
         hidden_sizes: [256, 128]
     critic:
       type: mlp
       network_cfg:
         hidden_sizes: [256, 128]
         input_slice: [0, 1595]

.. automodule:: embodichain.learning.models.mlp
   :members:

Feature normalization
---------------------

.. automodule:: embodichain.learning.models.normalizer
   :members:
