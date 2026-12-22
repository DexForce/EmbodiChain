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

      :doc:`Fundamentals <basics/index>` · Five experiments

      #. :doc:`Build a simulation <basics/scene>`
      #. :doc:`Work with objects <basics/objects>`
      #. :doc:`Control simulation states <basics/states>`
      #. :doc:`Simulate in parallel <basics/parallel>`
      #. :doc:`Explore multiphysics <basics/multiphysics>`

      Run the first four lessons on CPU with the core SDK.
      For the fifth, use CUDA or watch the recording.

   .. grid-item::

      .. raw:: html

         <div class="tutorial-recording">
           <video controls muted playsinline preload="none" poster="../_static/tutorials/fundamentals/multiphysics.jpg" aria-label="A sheet drapes over a beam while a gel cube lands on a platform">
             <source src="../_static/tutorials/fundamentals/multiphysics.mp4" type="video/mp4">
             <a href="../_static/tutorials/fundamentals/multiphysics.mp4">Watch the cloth and gel experiment</a>
           </video>
         </div>

      :doc:`Lesson 05 <basics/multiphysics>` · Measure how cloth and gel change shape on contact.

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

      Stream data with ODS, learn with DAgger or differentiate through physics.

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
