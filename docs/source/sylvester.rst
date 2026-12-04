Preconditioning the stage system with a Sylvester equation
==========================================================

:class:`~irksome.IRKSylvesterPC` is a preconditioner for the stage
system of a fully implicit Runge-Kutta method.  It needs only solves
with the matrix of one backward Euler step and with the mass matrix,
whatever the number of stages, so that the solvers that work for
backward Euler can be used for any implicit Runge-Kutta method.  For a
linear problem with constant coefficients it is a solver.  It works
with the stage-derivative and the stage-value time steppers.  The demos
:doc:`demos/demo_heat_sylvester.py` and
:doc:`demos/demo_nse_sylvester.py` show it in use.

The Sylvester equation
----------------------

Let the semi-discrete problem be :math:`F(t, u, u') = 0`.  The mass
matrix :math:`M` is the derivative of :math:`F` with respect to
:math:`u'`, and the Jacobian :math:`J` is its derivative with respect to
:math:`u`.  For :math:`F = M u' + f(u)`, :math:`J` is the Jacobian of
:math:`f`.  The preconditioner evaluates :math:`F` at a single stage,
as a diagonally implicit Runge-Kutta stepper does, and computes
:math:`M` and :math:`J` from the form ``Jp`` of the stepper if it is
given, otherwise from ``J``, otherwise from ``F``.  For a method
with :math:`s` stages and Butcher matrix :math:`A`, the Jacobian of the
stage system is

.. math::

   I \otimes M + \Delta t \, (A \otimes I) \, \mathrm{diag}(J_1, \ldots, J_s),

where :math:`J_i` is the Jacobian at stage :math:`i`.  The
preconditioner replaces all the :math:`J_i` by one Jacobian
:math:`\bar J`.  We write the stage unknowns as the columns of an
:math:`n \times s` matrix :math:`X`, and the right-hand side as the
columns of a matrix :math:`B`.  After multiplication by
:math:`(\Delta t A)^{-1} \otimes I` the system is the Sylvester equation

.. math::

   K_\sigma X + M X S_\sigma^T = B, \qquad
   K_\sigma = \bar J + \sigma M, \quad
   S_\sigma = (\Delta t A)^{-1} - \sigma I.

The shift :math:`\sigma` is the smallest real part of the eigenvalues of
:math:`(\Delta t A)^{-1}`, which is positive for the usual fully
implicit methods.  Up to the factor :math:`\sigma`, :math:`K_\sigma` is
the matrix :math:`M + h \bar J` of one backward Euler step with the time
step :math:`h = 1/\sigma`.  If the stepper splits the Butcher matrix,
the preconditioner takes this into account.  If the stage-value stepper
uses a basis other than Lagrange (``basis_type="Bernstein"``), the stage
unknowns are coefficients in that basis, and the preconditioner converts
the solution of the Sylvester equation to these coefficients.  The
option ``restrict=True`` of the stepper is not supported.  The time step, the shift
and :math:`S_\sigma` are taken from the stepper at each update of the
preconditioner, so that a change of the time step is followed.

The extended Krylov subspace method
-----------------------------------

The Sylvester equation is solved by :class:`~irksome.sylvester.SylvesterEKSP`, a
PETSc Python KSP that implements the extended Krylov subspace method
[DruskinKnizhnerman1998]_ [Simoncini2007]_ [AlDaasGould2026]_.  With
:math:`\hat K = M^{-1} K_\sigma` and :math:`\hat B = M^{-1} B`, it
builds an orthonormal basis :math:`Q` of the block extended Krylov
subspace

.. math::

   \mathrm{span}\{\hat B, \hat K^{-1} \hat B, \hat K \hat B,
   \hat K^{-2} \hat B, \ldots\},

and solves the projected equation
:math:`(Q^T \hat K Q) Y + Y S_\sigma^T = Q^T \hat B` with the
Bartels-Stewart method [BartelsStewart1972]_.  The approximate
solution is :math:`X = Q Y`.  The projected matrices are small and
every MPI rank solves the same projected equation.

Each iteration costs one solve with :math:`K_\sigma` and one with
:math:`M` per column of the block.  The block size is the numerical
rank of :math:`\hat B` (see `Truncation of the right-hand side`_), at
most :math:`s`.  The initial guess is zero, and the method keeps the
whole basis, so that ``sylvester_ksp_max_it`` also bounds its memory:
about :math:`2 \times` ``ksp_max_it`` blocks of vectors.

The solves with :math:`K_\sigma` and :math:`M` are configured like any
Firedrake solver, with the prefixes ``sylvester_K_`` and
``sylvester_M_``.  The default is a sparse direct solver.  The matrix
:math:`K_\sigma` is the matrix of a backward Euler step, so that, for
example, geometric multigrid can be used for it; the preconditioner
attaches the DM of the problem to the inner solvers.  Two options
change how the inner solves are used:

* ``sylvester_ksp_eksp_fuse`` applies the solves to whole blocks of
  vectors with ``KSPMatSolve``.  A direct solver then factors once and
  solves for all the columns; for an iterative solver, a block method
  can be chosen with ``ksp_type: hpddm``, otherwise PETSc solves column
  by column.
* ``sylvester_ksp_eksp_adaptive_tol`` (on by default) increases the
  relative tolerance of iterative solves with :math:`K_\sigma` as the
  residual decreases, up to 0.1, as in inexact Krylov methods: the
  later basis vectors need less accuracy.

Nonlinear problems
------------------

For a nonlinear problem :math:`\bar J` and :math:`M` are evaluated at
a combination of the stage values, chosen with
``sylvester_linearisation``: the mean of the stage values (``mean``,
the default), the last stage value (``last``), or the solution at the
start of the time step (``start``).  The time at which the coefficients
are evaluated is the same combination of the stage times, and the rate
:math:`u'` is zero.  :math:`\bar J` is computed again at each Newton
iteration.  The preconditioner then differs from the stage
Jacobian by the differences between the stage Jacobians and
:math:`\bar J`, which are of the order of the time step.

Differential-algebraic equations
--------------------------------

If some fields have no time derivative, for example the pressure of the
incompressible Navier-Stokes equations, :math:`M` is singular and the
method above cannot be used.  The preconditioner finds these algebraic
fields from the zero columns of blocks of :math:`M`, and requires their
rows of blocks of :math:`M` to be zero too.  A mass matrix with zero
diagonal blocks, for example of :math:`\partial_t a \, q +
\partial_t b \, v`, can be invertible: then no field is algebraic.  The preconditioner
changes the
algebraic unknowns and multiplies the constraint equations by the
matrix :math:`C = I + \beta S_\sigma`, which acts on the stage index.
The Sylvester equation then has the mass matrix

.. math::

   M_\beta = M + \beta \, (\text{the blocks of } \bar J \text{ that couple
   to the algebraic fields}),

which is invertible for the usual saddle point problems.  This needs
the algebraic-algebraic block of :math:`\bar J` to be zero.  :math:`C`
is invertible, so the transformed equation is equivalent to the
original one, not an approximation of it: for a linear problem with
constant coefficients the preconditioner is still a solver.

We have :math:`M_\beta = D M_1 D` with :math:`D = \mathrm{diag}(I,
\beta I)`, where :math:`D` scales the algebraic unknowns.  The
preconditioner assembles :math:`M_1` and sets up its solver, and
applies :math:`\beta` by diagonal scaling, so that the solver of
:math:`M_1` depends neither on :math:`\beta` nor on the time step.  The
value is :math:`\beta = c \, \|M\|_F / \|K_\sigma\|_F`, where :math:`c`
is the option ``sylvester_constraint_scale`` (default 0.01).

Truncation of the right-hand side
---------------------------------

The preconditioner is applied to a residual :math:`R`, an
:math:`n \times s` matrix with one column per stage, and the cost of
each EKSM iteration is proportional to the number of columns of the
block.  Before the solve, :math:`R` is replaced by its truncated
singular value decomposition: the singular values below
:math:`\tau = 0.1 \times` ``sylvester_ksp_rtol`` times the largest one
are dropped, and EKSM works with blocks of the remaining rank
:math:`r`.

This is aimed at linear problems with a right-hand side that does not
depend on time.  With a zero initial guess, :math:`R` is then the stage
right-hand side.  In the stage-derivative formulation every stage has
the same right-hand side, so that :math:`R` has rank one (in the
stage-value formulation the rank is at most two), and EKSM runs with
block size one instead of :math:`s`.  The truncation then only drops
singular values at the level of round-off.

The tolerance is relative to the requested accuracy, and not to
round-off, because Irksome keeps the stages of the previous step as the
initial guess of the next one.  The residual is then no longer exactly
of low rank: the initial guess adds small singular values above
round-off, and a threshold at round-off would keep all :math:`s`
columns.  With :math:`\tau = 0.1 \times` ``rtol``, the dropped part has
norm at most :math:`\sqrt{s - r} \, \tau \, \|R\|`, so that the residual
of the stage system after the Sylvester solve is at most about
:math:`(1 + 0.1 \sqrt{s - r})` ``rtol`` relative to :math:`\|R\|`.  For
:math:`s \le 5` this is below :math:`1.25` ``rtol``, and the outer
Krylov method handles the rest.  A smaller factor gives larger blocks
without better outer convergence, and a larger one makes the truncation
error comparable to the tolerance of EKSM.

For a right-hand side that depends on time, or for a nonlinear problem,
the stages differ and :math:`R` generally has full rank.  The
truncation then rarely removes anything, and costs one small singular
value decomposition.

Convergence test
----------------

The option ``sylvester_residual`` chooses the residual on which EKSM
stops:

``outer`` (default)
   The residual of the stage system, relative to the norm of the
   right-hand side, so that ``sylvester_ksp_rtol`` can be compared with
   the tolerance of the outer Krylov method.  It costs one application
   of the stage Jacobian per iteration.  For a nonlinear problem this
   residual cannot go below the difference between the stage Jacobians
   and :math:`\bar J`.  The solve therefore also stops when the residual
   has not decreased for three iterations, and the iterate with the
   smallest residual is returned.

``sylvester``
   The residual of the Sylvester equation, which comes from the
   projected equation and costs nothing.  It is the norm of the
   residuals of the columns of :math:`\hat B`, each relative to the norm
   of its column.  This is the default convergence test of
   :class:`~irksome.sylvester.SylvesterEKSP`.

Because EKSM is not a fixed linear operator, the outer Krylov method
must be a flexible one, such as FGMRES.  The preconditioner applies the
stage Jacobian, so the stage matrix can be matrix-free
(``mat_type: matfree``).

Options
-------

All the options have the prefix ``sylvester_`` after the prefix of the
preconditioner.

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Option
     - Default
     - Meaning
   * - ``linearisation``
     - ``mean``
     - Where :math:`\bar J` is evaluated: ``mean``, ``last`` or ``start``.
   * - ``residual``
     - ``outer``
     - The residual of the convergence test: ``outer`` or ``sylvester``.
   * - ``constraint_scale``
     - ``1e-2``
     - The factor :math:`c` in :math:`\beta = c \, \|M\|_F / \|K_\sigma\|_F`,
       for differential-algebraic equations.
   * - ``ksp_*``
     - ``rtol`` ``1e-8``, ``max_it`` ``100``
     - The Sylvester solve, by default :class:`~irksome.sylvester.SylvesterEKSP`.
   * - ``ksp_eksp_fuse``
     - ``false``
     - Apply the inner solves to blocks of vectors with ``KSPMatSolve``.
   * - ``ksp_eksp_adaptive_tol``
     - ``true``
     - Increase the tolerance of iterative solves with :math:`K_\sigma`
       as the residual decreases.
   * - ``K_*``, ``K_mat_type``
     - sparse direct, ``aij``
     - The solves with :math:`K_\sigma`.
   * - ``M_*``, ``M_mat_type``
     - sparse direct, ``aij``
     - The solves with :math:`M`, or with :math:`M_1` for a
       differential-algebraic equation.

The inner solvers share the application context of the stepper, with
two more entries for the preconditioners of the inner solves:
``sylvester_shift``, the :class:`~firedrake.Constant` :math:`\sigma`,
and ``sylvester_state``, the :class:`~firedrake.Function` at which
:math:`\bar J` is evaluated.

Example
-------

The following parameters solve the stage system with FGMRES and the
Sylvester preconditioner, with geometric multigrid for
:math:`K_\sigma` and Jacobi-preconditioned conjugate gradients for
:math:`M`::

  params = {"snes_type": "ksponly",
            "mat_type": "matfree",
            "ksp_type": "fgmres",
            "ksp_rtol": 1e-8,
            "pc_type": "python",
            "pc_python_type": "irksome.IRKSylvesterPC",
            "sylvester_ksp_rtol": 1e-9,
            "sylvester_K": {"ksp_type": "cg",
                            "ksp_rtol": 1e-10,
                            "pc_type": "mg"},
            "sylvester_M": {"ksp_type": "cg",
                            "ksp_rtol": 1e-10,
                            "pc_type": "jacobi"}}

References
----------

.. [BartelsStewart1972] R. H. Bartels and G. W. Stewart, Solution of the
   matrix equation :math:`AX + XB = C`, *Comm. ACM* 15 (1972), 820--826.

.. [DruskinKnizhnerman1998] V. Druskin and L. Knizhnerman, Extended
   Krylov subspaces: approximation of the matrix square root and related
   functions, *SIAM J. Matrix Anal. Appl.* 19 (1998), 755--771.

.. [Simoncini2007] V. Simoncini, A new iterative method for solving
   large-scale Lyapunov matrix equations, *SIAM J. Sci. Comput.* 29
   (2007), 1268--1288.

.. [AlDaasGould2026] H. Al Daas and N. I. M. Gould,
   Extended-Krylov-subspace methods for trust-region and
   norm-regularization subproblems, *SIAM J. Optim.* 36 (2026),
   2060--2091. https://doi.org/10.1137/25M1821909
