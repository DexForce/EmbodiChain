Tutorials
=========

Start with a falling cube. Learn to build a scene, change its state and run
several experiments at once. Then choose a project that fits your work.

Each Fundamentals and Robotics page includes a **standalone Python file**.
Install the :doc:`SDK </quick_start/install>` once, download a lesson and
run it directly. You can also follow the module commands from a checkout.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item::

      :doc:`Fundamentals <basics/index>` · Six experiments

      #. :doc:`Build a simulation <basics/scene>`
      #. :doc:`Work with objects <basics/objects>`
      #. :doc:`Control simulation states <basics/states>`
      #. :doc:`Simulate in parallel <basics/parallel>`
      #. :doc:`Compare a hinge and a robot <basics/joints>`
      #. :doc:`Explore multiphysics <basics/cloth_contact>`

   .. grid-item::

      .. raw:: html

         <div class="tutorial-recording">
           <video controls muted playsinline preload="none" poster="../_static/tutorials/fundamentals/cloth_contact.jpg" aria-label="A rigid ball falls onto a flexible sheet and rebounds as the sheet sags.">
             <source src="../_static/tutorials/fundamentals/cloth_contact.mp4" type="video/mp4">
             <a href="../_static/tutorials/fundamentals/cloth_contact.mp4">Watch the ball and cloth</a>
           </video>
         </div>

      :doc:`Lesson 06 <basics/cloth_contact>` · How does a sheet catch a falling ball?

Choose a project
----------------

.. grid:: 1 2 3 3
   :gutter: 2

   .. grid-item-card:: Robotics
      :link: robotics/index
      :link-type: doc

      Mount a Panda arm, command its joints and reach four targets.

   .. grid-item-card:: Simulation
      :link: simulation/index
      :link-type: doc

      Build scenes with meshes, constraints, deformable objects and sensors.

   .. grid-item-card:: Task Development
      :link: environments/index
      :link-type: doc

      Write a Gym loop, configure managers and define a Task Program.

   .. grid-item-card:: Data Generation
      :link: data/index
      :link-type: doc

      Capture RGB-D, record a demonstration and vary the scene.

   .. grid-item-card:: Robot Learning
      :link: learning/index
      :link-type: doc

      Train a policy from rewards, expert actions or camera frames.

   .. grid-item-card:: Advanced Tutorials
      :link: advanced/index
      :link-type: doc

      Explore cloth and gel with DexUniCHA, stream data with ODS or learn with DAgger.

Use a :doc:`source checkout </quick_start/install>` for the lessons.
For demos packaged with the SDK, visit the :doc:`examples gallery </examples/index>`.

.. toctree::
   :hidden:
   :maxdepth: 2

   basics/index
   robotics/index
   simulation/index
   environments/index
   data/index
   learning/index
   advanced/index
