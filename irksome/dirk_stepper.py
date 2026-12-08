import numpy
from ufl import Form, as_ufl, lhs
from ufl.core.expr import Expr

from .constant import vecconst, MeshConstant
from .ufl.deriv import TimeDerivative, expand_time_derivatives
from .tools import extract_timedep_arguments, replace
from .backend import get_backend


def single_stage_form(F: Form, t: Expr, u: Expr, time: Expr, value: Expr,
                      rate: Expr) -> Form:
    """Evaluate a semi-discrete form at a given time, state and rate.

    The form ``F(t, u, Dt(u))`` becomes ``F(time, value, rate)``. The time
    derivatives of the given functions of ``t`` in ``F`` are applied first.

    :arg F: the semi-discrete form.
    :arg t: the time variable of ``F``.
    :arg u: the unknown of ``F``. This is the trial function if ``F`` is
        bilinear, and the solution otherwise.
    :arg time: the time at which ``F`` is evaluated.
    :arg value: the expression that replaces ``u``.
    :arg rate: the expression that replaces ``Dt(u)``.
    :returns: the form ``F(time, value, rate)``.
    """
    F = expand_time_derivatives(F, t=t, timedep_coeffs=(u,))
    return replace(F, {t: time, u: value, TimeDerivative(u): rate})


def getFormDIRK(F, ks, butch, t, dt, u0, bcs=None, kgac=None, backend="firedrake"):
    backend_cls = get_backend(backend)
    if bcs is None:
        bcs = []

    v, u = extract_timedep_arguments(F, u0)
    V = backend_cls.get_function_space(v)
    assert V == backend_cls.get_function_space(u0)

    num_stages = butch.num_stages

    MC = MeshConstant(V.mesh(), backend=backend)
    if kgac is None:
        k0 = backend_cls.Function(V)
        g = backend_cls.Function(V)
        a = MC.Constant(1.0)
        c = MC.Constant(1.0)
    else:
        k0, g, a, c = kgac
    k = k0 if u0 == u else u

    stage_F = single_stage_form(F, t, u, t + c * dt, g + k * (a * dt), k)

    bcnew = []

    # For the DIRK case, we need one new BC for each old one (rather
    # than one per stage), but we need a `Function` inside of each BC
    # and a rule for computing that function at each time for each
    # stage.
    a_vals = numpy.array([MC.Constant(0.0) for i in range(num_stages)],
                         dtype=object)
    d_val = MC.Constant(1.0)
    c_bc = MC.Constant(1.0)
    for bc in bcs:
        if not isinstance(bc, backend_cls.DirichletBC):
            raise NotImplementedError("DIRKTimeStepper only supports DirichletBC")
        bcarg = bc._original_arg
        if bcarg == 0:
            # Homogeneous BC, just zero out stage dofs
            bcnew.append(bc)
        else:
            bcarg_stage = replace(as_ufl(bcarg), {t: t+c_bc*dt})
            gdat = bcarg_stage - backend_cls.bc2space(bc, u0)
            gdat -= sum(backend_cls.bc2space(bc, ks[i]) * (a_vals[i] * dt) for i in range(num_stages))
            gdat /= d_val * dt
            bcnew.append(bc.reconstruct(g=gdat))

    return stage_F, (k0, g, a, c), bcnew, (a_vals, d_val, c_bc)


class DIRKTimeStepper:
    """Front-end class for advancing a time-dependent PDE via a diagonally-implicit
    Runge-Kutta method formulated in terms of stage derivatives."""

    def __init__(self, F, butcher_tableau, t, dt, u0, bcs=None, J=None, Jp=None,
                 solver_parameters=None,
                 appctx=None, nullspace=None,
                 transpose_nullspace=None, near_nullspace=None,
                 backend="firedrake",
                 **kwargs):
        self._backend = backend_cls = get_backend(backend)
        assert butcher_tableau.is_diagonally_implicit

        self.num_steps = 0
        self.num_nonlinear_iterations = 0
        self.num_linear_iterations = 0

        self.butcher_tableau = butcher_tableau
        self.num_stages = num_stages = butcher_tableau.num_stages
        self.AAb = numpy.vstack((butcher_tableau.A, butcher_tableau.b))
        self.CCone = numpy.append(butcher_tableau.c, 1.0)

        # Need to be able to set BCs for either the DIRK or explicit cases.

        # For DIRK, we say that the stage i solution should match the
        # prescribed boundary values at time c[i], which means we use
        # the i^th row of the Butcher tableau in determining the
        # boundary condition

        # For explicit, we say that the stage i solution should be
        # determined to match the prescribed boundary values at time
        # c[i+1] (the first stage where it appears), which means we
        # use the (i+1)^st row of the Butcher tableau in determining
        # the boundary condition, and the full reconstruction for the
        # final stage

        if butcher_tableau.is_explicit:
            self.AAb = self.AAb[1:]
            self.CCone = self.CCone[1:]
        self.AA = vecconst(butcher_tableau.A, backend=backend)
        self.BB = vecconst(butcher_tableau.b, backend=backend)

        self.V = V = self._backend.get_function_space(u0)
        self.F = F
        self.u0 = u0
        self.t = t
        self.dt = dt
        self.orig_bcs = bcs
        self.num_fields = len(V)
        self.ks = [backend_cls.Function(V) for _ in range(num_stages)]

        # "k" is a generic function for which we will solve the
        # NVLP for the next stage value
        # "ks" is a list of functions for the stage values
        # that we update as we go.  We need to remember the
        # stage values we've computed earlier in the time step...
        stage_F, kgac, bcnew, (a_vals, d_val, c_bc) = getFormDIRK(
            F, self.ks, butcher_tableau, t, dt, u0, bcs=bcs, backend=backend)
        k, g, a, c = kgac
        self.kgac = kgac
        self.bcnew = bcnew
        self.bc_constants = a_vals, d_val, c_bc

        stage_J = self.get_bilinear_form(J, k, tableau=butcher_tableau)
        stage_Jp = self.get_bilinear_form(Jp, k, tableau=butcher_tableau)

        appctx_irksome = {"stepper": self}
        if appctx is None:
            appctx = appctx_irksome
        else:
            appctx = {**appctx, **appctx_irksome}
        self.appctx = appctx

        constant_jacobian = kwargs.pop("constant_jacobian", False)
        if constant_jacobian:
            raise ValueError("Cannot set constant_jacobian=True on a DIRK")

        self.problem = backend_cls.create_variational_problem(
            stage_F, k, bcs=bcnew, J=stage_J, Jp=stage_Jp,
            form_compiler_parameters=kwargs.pop("form_compiler_parameters", None),
            is_linear=kwargs.pop("is_linear", False),
            restrict=kwargs.pop("restrict", False),
        )

        self.solver = backend_cls.create_variational_solver(
            self.problem, appctx=appctx,
            nullspace=nullspace,
            transpose_nullspace=transpose_nullspace,
            near_nullspace=near_nullspace,
            solver_parameters=solver_parameters,
            **kwargs,
        )

    def get_bilinear_form(self, form, stages, tableau=None):
        if form is None:
            return form
        Fbig, *_ = self.get_form_and_bcs(stages, F=form, bcs=(), tableau=tableau)
        is_bilinear = len(Fbig.arguments()) == 2
        return lhs(Fbig) if is_bilinear else self._backend.derivative(Fbig, stages)

    def update_bc_constants(self, i):
        AAb = self.AAb
        CCone = self.CCone
        a_vals, d_val, c_bc = self.bc_constants
        ns = AAb.shape[1]
        for j in range(i):
            a_vals[j].assign(AAb[i, j])
        for j in range(i, ns):
            a_vals[j].zero()
        d_val.assign(AAb[i, i])
        c_bc.assign(CCone[i])

    def advance(self):
        k, g, a, c = self.kgac
        ks = self.ks
        u0 = self.u0
        dt = self.dt
        for i in range(self.num_stages):
            # compute the already-known part of the state in the
            # variational form
            g.assign(sum((ks[j] * (self.AA[i, j] * dt) for j in range(i)), u0))

            # update BC constants for the variational problem
            self.update_bc_constants(i)
            a.assign(self.AA[i, i])
            c.assign(self.butcher_tableau.c[i])

            # solve new variational problem, stash the computed
            # stage value.

            # Note: implicitly uses solution value for stage i as
            # initial guess for stage i+1 and uses the last stage from
            # previous time step for stage 0 of the next one.  The
            # former is probably optimal, we hope for the best with
            # the latter.
            self.solver.solve()
            self.num_nonlinear_iterations += self.solver.snes.getIterationNumber()
            self.num_linear_iterations += self.solver.snes.getLinearSolveIterations()
            ks[i].assign(k)

        # update the solution with now-computed stage values.
        u0 += sum(ks[i] * (self.BB[i] * dt) for i in range(self.num_stages))

        self.num_steps += 1

    def solver_stats(self):
        return self.num_steps, self.num_nonlinear_iterations, self.num_linear_iterations

    def get_form_and_bcs(self, stages, F=None, bcs=None, tableau=None):
        if bcs is None:
            bcs = self.orig_bcs
        return getFormDIRK(F or self.F,
                           stages,
                           tableau or self.butcher_tableau,
                           self.t, self.dt,
                           self.u0,
                           bcs=bcs, kgac=self.kgac)

    def invalidate_jacobian(self):
        """
        Forces the matrix to be reassembled next time it is required.
        """
        self._backend.invalidate_jacobian(self.solver)
