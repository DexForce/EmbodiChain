embodichain.lab.gym
===============================

.. automodule:: embodichain.lab.gym

   .. rubric:: Submodules

   .. autosummary::
      :toctree: .

      envs
      utils

.. currentmodule:: embodichain.lab.gym

Overview
--------

The ``gym`` module provides a comprehensive framework for creating robot learning environments. It extends the Gymnasium interface to support multi-environment parallel execution,
custom observations, and robotic-specific functionality.

Key Features:

* **Multi-Environment Support**: Run multiple environment instances in parallel for efficient training
* **Gymnasium Integration**: Full compatibility with the Gymnasium API and ecosystem
* **Robotic Focus**: Built-in support for robot control, sensors, and manipulation tasks
* **Extensible Architecture**: Easy to create custom environments and tasks
* **GPU Acceleration**: Leverage GPU computing for high-performance simulation

Environment classes
-------------------

.. currentmodule:: embodichain.lab.gym.envs

.. autosummary::

   BaseEnv
   EnvCfg
   EmbodiedEnv
   EmbodiedEnvCfg

Environment registration
------------------------

.. currentmodule:: embodichain.lab.gym.utils.registration

.. autosummary::

   EnvSpec
   register
   register_env
   make
   TimeLimitWrapper

Use the registration decorator to give a custom environment a stable ID.

.. code-block:: python

    from embodichain.lab.gym.envs import BaseEnv
    from embodichain.lab.gym.utils.registration import register_env

    @register_env("MyEnv-v1")
    class MyCustomEnv(BaseEnv):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
