Tutorials
=========

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item::

      **Start with** :doc:`Fundamentals <basics/index>`

      :doc:`Drop a cube <basics/scene>`, control its motion and run four
      arenas in parallel. Then drive a joint and catch a ball with cloth.

      Each experiment has a recording and a standalone Python download.
      :doc:`Install the SDK </quick_start/install>` to try one.

   .. grid-item::

      .. raw:: html

         <div class="tutorial-recording">
           <video controls loop muted playsinline preload="metadata" poster="../_static/tutorials/fundamentals/cloth_contact.jpg" aria-label="A rigid ball falls onto a flexible sheet and rebounds as the sheet sags.">
             <source src="../_static/tutorials/fundamentals/cloth_contact.mp4" type="video/mp4">
             <a href="../_static/tutorials/fundamentals/cloth_contact.mp4">Watch the ball and cloth</a>
           </video>
         </div>

      :doc:`Lesson 06 <basics/cloth_contact>` · How does a sheet catch a falling ball?

Choose a project
----------------

.. grid:: 1 1 2 2
   :gutter: 2

   .. grid-item-card:: Robotics
      :link: robotics/index
      :link-type: doc

      Move a Panda arm, solve inverse kinematics and plan a grasp.

   .. grid-item-card:: Task Development
      :link: environments/index
      :link-type: doc

      Arrange a scene, build a Gym environment and write a Task Program.

   .. grid-item-card:: Data Generation
      :link: data/index
      :link-type: doc

      Capture RGB-D, record an episode and generate variations.

   .. grid-item-card:: Robot Learning
      :link: learning/index
      :link-type: doc

      Train from rewards, expert actions or images.

.. grid:: 1
   :gutter: 2

   .. grid-item-card:: Advanced Tutorials
      :link: advanced/index
      :link-type: doc

      Explore deformable bodies, write a custom solver or stream expert corrections to a learner.

For simulator concepts, see :doc:`/overview/sim/index`. For runnable demos,
browse the `examples directory <https://github.com/DexForce/EmbodiChain/blob/main/examples/README.md>`__.

.. toctree::
   :hidden:
   :maxdepth: 2

   basics/index
   robotics/index
   environments/index
   data/index
   learning/index
   advanced/index
