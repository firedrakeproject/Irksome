Welcome to Irksome
==================

Irksome is a Python library that adds a temporal discretization layer on top of
finite element discretizations provided by `Firedrake <https://firedrakeproject.org>`__.  We provide a symbolic
representation of time derivatives in UFL, allowing users to write weak forms
of semidiscrete PDE.  Irksome maps this and a Butcher tableau encoding a Runge-Kutta method into a fully discrete variational problem for the stage values.  Irksome then leverages existing advanced solver technology in Firedrake and `PETSc <https://petsc.org>`__ to allow for efficient computation of the Runge-Kutta stages.
Convenience classes package the underlying lower-level manipulations and present users with a friendly high-level interface time stepping.


So, instead of manually coding UFL for backward Euler for the heat equation::

  F = inner((unew - uold) / dt, v) * dx + inner(grad(unew), grad(v)) * dx

and rewriting this if you want a different time-stepping method, Irksome lets you write UFL for a semidiscrete form::
  
  F = inner(Dt(u), v) * dx + inner(grad(u), grad(v)) * dx

and maps this and a Butcher tableau for some Runge-Kutta method to UFL for a fully-discrete method.  Hence, switching between RK methods is plug-and-play. 

Irksome provides convenience classes to package the transformation of
forms and boundary conditions and provide a method to advance by a
time step.  The underlying variational problem for the (possibly
implicit!) Runge-Kutta stages composes fully with advanced
Firedrake/PETSc solver technology, so you can use block
preconditioners, multigrid with patch smoothers, and more -- and in
parallel, too!
 
Acknowledgements
================

The Irksome team is deeply grateful to David Ham for setting up our initial documentation and Jack Betteridge for initializing the CI.  Ivan Yashchuk set up the GitHub Actions.
Lawrence Mitchell provided early assistance on some UFL manipulation and documentation.

.. image:: images/nsf.png
   :alt: NSF Logo
   :width: 25%
   :align: center

We also acknowledge support from NSF 2410408.


Getting started
===============

Irksome requires `Firedrake <https://www.firedrakeproject.org/>`__.
Instructions for installing Firedrake can be found
`here <https://www.firedrakeproject.org/install.html>`__.

If you have used pip to install the release version of Firedrake, you can::

   $ pip install IRKsome

in your virtual environment.  If you are running the developer/main branch of Firedrake, you can also get our development branch by::

   $ pip install --src . --editable git+https://github.com/firedrakeproject/Irksome.git#egg=Irksome

or, equivalently::

   $ git clone https://github.com/firedrakeproject/Irksome.git
   $ pip install --editable ./Irksome


Tutorials
=========
After your installation works, please check out our demos.


The best place to start are with some simple heat and wave equations:

.. toctree::
   :maxdepth: 1

   demos/demo_heat.py
   demos/demo_mixed_heat.py
   demos/demo_RTwave.py

To see a nonlinear problem in action, we have a simple lid-driven
cavity example, too:

.. toctree::
   :maxdepth: 1

   demos/demo_nse.py

Since those demos invariably rely on the non-scalable LU factorization,
we have several demos showing how to work with Firedrake solver options
to deploy more efficient methods:

.. toctree::
   :maxdepth: 1

   demos/demo_heat_pc.py
   demos/demo_heat_mg.py
   demos/demo_heat_mg_dg.py
   demos/demo_heat_rana.py
   demos/demo_dirk_parameters.py

The Sylvester-equation preconditioner needs only solves with a
backward Euler matrix and with the mass matrix, whatever the number
of stages.  It is described in its own page and shown in two demos:

.. toctree::
   :maxdepth: 1

   sylvester
   demos/demo_heat_sylvester.py
   demos/demo_nse_sylvester.py

We now have support for DIRKs:

.. toctree::
   :maxdepth: 1

   demos/demo_heat_dirk.py

and for Galerkin-in-Time:

.. toctree::
   :maxdepth: 1

   demos/demo_RTwave_galerkin.py

and for explicit schemes:

.. toctree::
   :maxdepth: 1

   demos/demo_RTwave_PEP.py

and for Nystrom methods for second-order-in-time equations:

.. toctree::
   :maxdepth: 1

   demos/demo_wave.py
   demos/demo_wave_explicit.py
   demos/demo_wave_mg.py
   demos/demo_wave_clines.py

and for bounds constraints:

.. toctree::
   :maxdepth: 1

   demos/demo_bounded_heat.py

and for adaptive IRK methods:

.. toctree::
   :maxdepth: 1

   demos/demo_heat_adapt.py

and for general multistep methods:

.. toctree::
   :maxdepth: 1

   demos/demo_heat_multistep.py

Or check out two IMEX-type methods for the monodomain equations:

.. toctree::
   :maxdepth: 1

   demos/demo_monodomain_FHN.py
   demos/demo_monodomain_FHN_dirkimex.py

Advanced demos
--------------

There's also an example solving a Sobolev-type equation with symplectic RK methods:

.. toctree::
   :maxdepth: 1

   demos/demo_bbm.py

and with a Galerkin-in-Time approach, in standard form or with auxiliary variables for alternate conservation properties:

.. toctree::
   :maxdepth: 1

   demos/demo_bbm_galerkin.py
   demos/demo_bbm_aux.py

Other structure-preserving methods have similar demos, such as for the dissipation law for the heat equation:

.. toctree::
   :maxdepth: 1

   demos/demo_heat_structure.py

Finally, if you feel you must bypass the :py:class:`.TimeStepper`
abstraction, we have some examples how to interact with Irksome at a
slightly lower level:

.. toctree::
   :maxdepth: 1

   demos/demo_lowlevel_homogbc.py
   demos/demo_lowlevel_inhomogbc.py   
   demos/demo_lowlevel_mixed_heat.py

API documentation
=================

There is also an alphabetical :ref:`index <genindex>`, and a
:ref:`search engine <search>`.

.. toctree::
   :maxdepth: 2

   irksome
