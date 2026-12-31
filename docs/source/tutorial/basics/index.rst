Fundamentals
============

Start with a falling cube. Change its motion, run four drops in parallel,
then compare a swinging hinge with a robot holding an angle. Finish by
dropping a rigid ball onto a flexible sheet.

.. raw:: html

   <div class="fundamentals-showcase" aria-label="Fundamentals simulation recordings">
     <div class="fundamentals-stage">
       <div class="tutorial-recording">
         <video controls loop muted playsinline preload="metadata" poster="../../_static/tutorials/fundamentals/scene.jpg" aria-label="A falling cube settles with its centre at 0.425 metres.">
           <source src="../../_static/tutorials/fundamentals/scene.mp4" type="video/mp4">
           <a href="../../_static/tutorials/fundamentals/scene.mp4">Watch the simulation</a>
         </video>
       </div>
       <div class="fundamentals-stage__footer">
         <div class="fundamentals-stage__meta">
           <div class="fundamentals-stage__heading">
             <span class="fundamentals-stage__num">01</span>
             <span class="fundamentals-stage__title">Build a simulation</span>
           </div>
           <p class="fundamentals-stage__caption">A falling cube settles with its centre at 0.425 metres.</p>
         </div>
         <a class="fundamentals-stage__cta" href="scene.html" aria-label="Open lesson 01: Build a simulation">Open lesson &#8594;</a>
       </div>
     </div>
     <div class="fundamentals-filmstrip" role="tablist" aria-label="Choose a fundamentals experiment">
       <button type="button" class="fundamentals-thumb" role="tab" aria-selected="true" tabindex="0"
         data-num="01" data-title="Build a simulation"
         data-caption="A falling cube settles with its centre at 0.425 metres."
         data-href="scene.html"
         data-src="../../_static/tutorials/fundamentals/scene.mp4"
         data-poster="../../_static/tutorials/fundamentals/scene.jpg">
         <span class="fundamentals-thumb__media">
           <img src="../../_static/tutorials/fundamentals/scene.jpg" alt="Lesson 01: Drop" loading="lazy">
           <span class="fundamentals-thumb__badge">01</span>
         </span>
         <span class="fundamentals-thumb__label">Drop</span>
       </button>
       <button type="button" class="fundamentals-thumb" role="tab" aria-selected="false" tabindex="-1"
         data-num="02" data-title="Work with objects"
         data-caption="The green cube slides and the yellow ball rolls past the rough red cube."
         data-href="objects.html"
         data-src="../../_static/tutorials/fundamentals/objects.mp4"
         data-poster="../../_static/tutorials/fundamentals/objects.jpg">
         <span class="fundamentals-thumb__media">
           <img src="../../_static/tutorials/fundamentals/objects.jpg" alt="Lesson 02: Friction" loading="lazy">
           <span class="fundamentals-thumb__badge">02</span>
         </span>
         <span class="fundamentals-thumb__label">Friction</span>
       </button>
       <button type="button" class="fundamentals-thumb" role="tab" aria-selected="false" tabindex="-1"
         data-num="03" data-title="Control simulation states"
         data-caption="The cube moves 40 mm along X before the position and velocity reset."
         data-href="states.html"
         data-src="../../_static/tutorials/fundamentals/states.mp4"
         data-poster="../../_static/tutorials/fundamentals/states.jpg">
         <span class="fundamentals-thumb__media">
           <img src="../../_static/tutorials/fundamentals/states.jpg" alt="Lesson 03: Reset" loading="lazy">
           <span class="fundamentals-thumb__badge">03</span>
         </span>
         <span class="fundamentals-thumb__label">Reset</span>
       </button>
       <button type="button" class="fundamentals-thumb" role="tab" aria-selected="false" tabindex="-1"
         data-num="04" data-title="Simulate in parallel"
         data-caption="Four arenas advance together, then only arenas one and three reset."
         data-href="parallel.html"
         data-src="../../_static/tutorials/fundamentals/parallel.mp4"
         data-poster="../../_static/tutorials/fundamentals/parallel.jpg">
         <span class="fundamentals-thumb__media">
           <img src="../../_static/tutorials/fundamentals/parallel.jpg" alt="Lesson 04: Parallel" loading="lazy">
           <span class="fundamentals-thumb__badge">04</span>
         </span>
         <span class="fundamentals-thumb__label">Parallel</span>
       </button>
       <button type="button" class="fundamentals-thumb" role="tab" aria-selected="false" tabindex="-1"
         data-num="05" data-title="Compare a hinge and a robot"
         data-caption="The left hinge swings under gravity and the right robot tracks an angle."
         data-href="joints.html"
         data-src="../../_static/tutorials/fundamentals/joints.mp4"
         data-poster="../../_static/tutorials/fundamentals/joints.jpg">
         <span class="fundamentals-thumb__media">
           <img src="../../_static/tutorials/fundamentals/joints.jpg" alt="Lesson 05: Joints" loading="lazy">
           <span class="fundamentals-thumb__badge">05</span>
         </span>
         <span class="fundamentals-thumb__label">Joints</span>
       </button>
       <button type="button" class="fundamentals-thumb" role="tab" aria-selected="false" tabindex="-1"
         data-num="06" data-title="Explore multiphysics"
         data-caption="A rigid orange ball lands on a teal cloth while two plots track ball height and cloth sag."
         data-href="cloth_contact.html"
         data-src="../../_static/tutorials/fundamentals/cloth_contact.mp4"
         data-poster="../../_static/tutorials/fundamentals/cloth_contact.jpg">
         <span class="fundamentals-thumb__media">
           <img src="../../_static/tutorials/fundamentals/cloth_contact.jpg" alt="Lesson 06: Contact" loading="lazy">
           <span class="fundamentals-thumb__badge">06</span>
         </span>
         <span class="fundamentals-thumb__label">Contact</span>
       </button>
     </div>
     <p class="fundamentals-showcase__hint">Select any recording (or press &#8592; / &#8594;) to compare motion with measured values. The clock shows simulated time; brief impacts and reset frames are slowed down, and 0.5&#215; lets you inspect frames more closely.</p>
   </div>

.. dropdown:: All six experiments at a glance

   .. list-table::
      :header-rows: 1
      :widths: 42 58

      * - Experiment
        - What you will measure
      * - :doc:`01 · Build a simulation <scene>`
        - Predict the resting height of a falling cube (centre at 0.425 m).
      * - :doc:`02 · Work with objects <objects>`
        - Compare sliding and rolling friction on the same table.
      * - :doc:`03 · Control simulation states <states>`
        - Set a velocity, read the motion, and reset the scene.
      * - :doc:`04 · Simulate in parallel <parallel>`
        - Track four arenas and reset only two environments.
      * - :doc:`05 · Compare a hinge and a robot <joints>`
        - Compare a passive swinging hinge with a driven robot joint.
      * - :doc:`06 · Explore multiphysics <cloth_contact>`
        - Track a rigid ball height and the sag of the cloth catching it.

Multiphysics with DexUni
------------------------

DexUni's ``composed`` kernel can advance rigid bodies and deformable
surfaces in the same scene. In :doc:`lesson 06 <cloth_contact>`, contact
slows the rigid ball and pushes the flexible cloth down. Read the ball's
pose with ``get_local_pose()`` and the cloth's node positions with
``data.nodal_pos_w`` after the same step.

Getting started
---------------

All six scripts run headlessly on a CUDA GPU using the
:doc:`core SDK </quick_start/install>`. Each includes its own scene, so
you can download any one file or run it from a checkout. All six use
Newton with the default DexUni kernel.

.. code-block:: bash

   python -m scripts.tutorials.basics.scene

The first cube should settle near **0.425 m**. Look for the same sequence
in each file. Declare objects inside ``with SimulationManager(sim_cfg)``,
call ``sim.prepare()``, then advance time with ``sim.update()``. The context
closes the simulation when you leave the block.

Predict a result, run the script, then change one input to test your prediction.

.. dropdown:: Record your own experiment

   With an OfflineRT-capable GPU, Pillow, ImageIO with FFmpeg and DejaVu
   Sans, run the camera recorder from the repository root. Replace ``1``
   with a lesson number from 1 to 6. It saves an MP4 and a poster in the
   chosen directory. These tools are optional for running the lessons.

   .. code-block:: bash

      python -m docs.scripts.record_fundamentals 1 --output recordings

.. toctree::
   :hidden:
   :maxdepth: 1

   01 · Build a simulation <scene>
   02 · Work with objects <objects>
   03 · Control simulation states <states>
   04 · Simulate in parallel <parallel>
   05 · Compare a hinge and a robot <joints>
   06 · Explore multiphysics <cloth_contact>
