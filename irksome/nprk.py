"""Classes to implement non-linearly partitioned Runge-Kutta (NPRK) schemes based on
"A New Class of Runge-Kutta Methods for Nonlinearly Partitioned Systems"
by Buvoli and Southworth, SIAM Journal on Scientific Computing, 2025."""

import warnings

import numpy as np

from firedrake import Function, NonlinearVariationalProblem, NonlinearVariationalSolver
from ufl import as_tensor, as_ufl

from .ufl.deriv import Dt, TimeDerivative, expand_time_derivatives

from .tools import fields_to_components, replace, reshape
from .backend import get_backend
from .constant import MeshConstant
from .tableaux.nprk_tableaux import NPRKTableau


def getFormsNPRK(F, u0, u1, u2, t, dt, *, aux_indices=()):
    """Generates three forms: two for implicit solves in each of the two arguments
    and one for mass solves."""

    V = F.arguments()[0].function_space()
    msh = V.mesh()
    MC = MeshConstant(msh)

    space_check = (V == u0.function_space()
                   == u1.function_space()
                   == u2.function_space())

    if not space_check:
        raise ValueError("All three functions and "
                         "Form argument must be on the same function space")

    # Stage value, implicitly solved for
    u_stage = Function(V)
    # Term formed from summing previous stages
    u_tilde = Function(V)
    # Argument kept explicit in implicit solves
    u_exp = Function(V)
    # Implicit coefficient
    a = MC.Constant(0.0)
    # Abscissae
    c = MC.Constant(0.0)

    # (NOTE): Replacing both u0 and Dt(u0) places stage values where auxiliary variables are
    #         and stage value updates where time derivatives are

    repl_1 = {u0: u_stage, TimeDerivative(u0): (u_stage - u_tilde)/(dt * a),
              u1: u_stage, u2: u_exp, t: t + c * dt}
    repl_2 = {u0: u_stage, TimeDerivative(u0): (u_stage - u_tilde)/(dt * a),
              u1: u_exp, u2: u_stage, t: t + c * dt}

    F_arg1 = replace(F, repl_1)
    F_arg2 = replace(F, repl_2)

    # Solution of explicit mass solve
    k = Function(V)
    # Functions for first and second argument of explicit mass solve
    u_arg1, u_arg2 = Function(V), Function(V)

    # This logic lets the auxiliary variables be evaluated during the mass solve
    mass_state = u_stage
    aux_components = fields_to_components(V, aux_indices)
    if aux_components:
        mass_state = reshape(u_stage, u0.ufl_shape)
        mass_unknown = reshape(k, u0.ufl_shape)
        mass_state[aux_components] = mass_unknown[aux_components]

    repl_mass = {u0: mass_state, TimeDerivative(u0): k, u1: u_arg1, u2: u_arg2, t: t + c * dt}
    F_mass = replace(F, repl_mass)

    return u_stage, u_tilde, u_exp, (a, c), F_arg1, F_arg2, k, u_arg1, u_arg2, F_mass


class NonlinearlyPartitionedRKTimeStepper:
    """Class for advancing a time-dependent PDE through a non-linearly partitioned
    Runge-Kutta (NPRK) method. This requires one form with three functions corresponding to
    the time derivatives/auxiliary terms, the first argument terms and the second argument terms.

    Stage zero is the initial state. Each subsequent stage is implicit in one argument, with
    the preceding stage in the other. Operator evaluations pair equal or adjacent stages.

    :arg F: A :class:`ufl.Form` instance describing partitioned operator F(t, u1, u2) == 0,
             where `u1` and `u2` denote the first and second arguments
    :arg nprk_tableau: A :class:`irksome.tableaux.nprk_tableaux.NPRKTableau` instance giving the NPRK scheme
    :arg t: A :class:`MeshConstant` attribute referring to the current time
    :arg dt: A :class:`MeshConstant` attribute referring to the current time step
    :arg u0: A :class:`firedrake.Function` instance containing the current solution value.
             All :class:`irksome.deriv.TimeDerivative`s and auxiliary variables in `F` should
             be described in terms of `u0`
    :arg u1: A :class:`firedrake.Function` instance indicating the first argument in `F`
    :arg u2: A :class:`firedrake.Function` instance indicating the second argument in `F`
    :arg bcs: An iterable of :class:`firedrake.DirichletBC` containing the strongly-enforced
              boundary conditions. These are evaluated at the time of each implicit stage.
    :arg arg1_solver_parameters: A :class:`dict` of solver parameters that will be used in the
                                 implicit solves in the first argument.
    :arg arg2_solver_parameters: A :class:`dict` of solver parameters that will be used in the
                                 implicit solves in the second argument.
    :arg mass_parameters: A :class:`dict` of solver parameters that will be used in the mass
                          solves when the operator must be evaluated on previous stages.
    :arg appctx: An optional :class:`dict` containing application context.
    :arg aux_indices: Indices of the algebraic fields in the mixed space. These fields have no
                      time derivative in ``F``.
    """

    def __init__(self, F, nprk_tableau: NPRKTableau, t, dt, u0, u1, u2, bcs=None,
                 arg1_solver_parameters=None, arg2_solver_parameters=None,
                 mass_parameters=None, appctx=None, *, aux_indices=()):

        if bcs is None:
            bcs = []

        if not isinstance(nprk_tableau, NPRKTableau):
            raise TypeError("nprk_tableau must be an NPRKTableau")
        self.tableau = nprk_tableau
        self._validate_tableau()

        if u0 is u1 or u0 is u2 or u1 is u2:
            raise ValueError("u0, u1, and u2 must be distinct Functions")

        self.dt = dt
        self.u = u0
        V = u0.function_space()

        # Check auxiliary field indices
        self.aux_indices = tuple(aux_indices) if aux_indices is not None else ()

        if any(not isinstance(field, (int, np.integer)) or not 0 <= field < len(V)
               for field in self.aux_indices):
            raise ValueError("aux_indices must contain valid field indices")

        if self.aux_indices and not self.tableau.is_stiffly_accurate:
            warnings.warn(
                "A non-stiffly accurate NPRK tableau may leave auxiliary fields "
                "inconsistent with their algebraic constraints at the end of the time step.",
                stacklevel=2,
            )

        # preprocess time derivatives
        F = expand_time_derivatives(F, t=t, timedep_coeffs=(u0,))

        self.u_stage, self.u_tilde, self.u_exp, self.ac, F_arg1, F_arg2, \
            self.k, self.u_arg1, self.u_arg2, F_mass = getFormsNPRK(
                F, u0, u1, u2, t, dt, aux_indices=self.aux_indices)

        # Operator evaluations for the pairs of stage arguments
        self.fs = {tuple(jk): Function(V) for jk in nprk_tableau.all_indices}
        # Stage values, needed for most general tableaux
        self.us = [Function(V) for _ in range(nprk_tableau.num_stages)]

        backend_cls = get_backend("firedrake")
        _, c_mass = self.ac

        # Boundary data depend on the stage being solved.
        self.c_bc = MeshConstant(V.mesh()).Constant(0.0)
        bc_time = {t: t + self.c_bc * dt}
        stage_bcs = []
        bcs_mass = []

        for bc in bcs:
            try:
                bc_value = as_ufl(bc._original_arg)
            except ValueError:
                bc_value = as_tensor(bc._original_arg)
            stage_value = replace(bc_value, bc_time)
            stage_bcs.append(bc if stage_value is bc_value else bc.reconstruct(g=stage_value))

            # The mass solve is for the time derivative, except for algebraic fields where
            # it is for the state. The boundary data must be consistent with this.
            is_aux = False
            if self.aux_indices:
                field = 0 if len(V) == 1 else bc.function_space_index()
                is_aux = field in self.aux_indices

            mass_value = 0.0
            if is_aux:
                mass_value = backend_cls.bc2space(bc, self.u_stage)
            else:
                bc_dt = expand_time_derivatives(Dt(bc_value), t=t, timedep_coeffs=(u0,))
                if bc_dt != 0:
                    mass_value = replace(bc_dt, {t: t + c_mass * dt})
            bcs_mass.append(bc.reconstruct(g=mass_value))

        arg_probs = tuple(NonlinearVariationalProblem(F_, self.u_stage, stage_bcs)
                          for F_ in (F_arg1, F_arg2))
        mass_prob = NonlinearVariationalProblem(F_mass, self.k, bcs_mass)

        appctx_irksome = {"F": F,
                          "nprk_tableau": nprk_tableau,
                          "t": t,
                          "dt": dt,
                          "u0": u0,
                          "bcs": bcs,
                          "bc_type": "DAE",
                          "stage_type": "nprk"}
        if appctx is None:
            appctx = appctx_irksome
        else:
            appctx = {**appctx, **appctx_irksome}

        # One solver corresponding to each implicit argument
        self.solvers = tuple(NonlinearVariationalSolver(arg_prb, appctx=appctx,
                                                        solver_parameters=arg_prms)
                             for arg_prb, arg_prms in zip(arg_probs, (arg1_solver_parameters,
                                                                      arg2_solver_parameters)))

        self.mass_solver = NonlinearVariationalSolver(mass_prob,
                                                      solver_parameters=mass_parameters)

        self.num_steps = 0

        # Number of non-linear and linear iterations in solves in each argument
        self.num_nonlinear_iterations = np.array([0 for _ in self.solvers], dtype=int)
        self.num_linear_iterations = np.array([0 for _ in self.solvers], dtype=int)

        self.num_mass_nonlinear_iterations = 0
        self.num_mass_linear_iterations = 0

        if self.tableau.is_stiffly_accurate:
            self._finalize = self._finalize_stiffly_accurate
        else:
            self._finalize = self._finalize_general

    def _validate_tableau(self):
        """Check that the tableau fits the sequential stage solver."""
        tableau = self.tableau
        rows, first, second = tableau.a_indices.T
        if np.any(rows == 0):
            raise ValueError("Stage zero must have no nonzero coefficients")
        if np.any((first > rows) | (second > rows)):
            raise ValueError("A stage cannot depend on future stages")

        implicit_in_first = first == rows
        implicit_in_second = second == rows
        if np.any(implicit_in_first & implicit_in_second):
            raise ValueError("A stage cannot be implicit in both arguments")

        implicit_rows = rows[implicit_in_first | implicit_in_second]
        if (implicit_rows.size != tableau.num_stages - 1
                or not np.array_equal(implicit_rows, np.arange(1, tableau.num_stages))):
            raise ValueError("Each noninitial stage must have exactly one implicit term")

        if not tableau.is_seq_coupled:
            raise ValueError("Operator evaluations must pair equal or adjacent stages")

    def _evaluate_explicit_pairs(self, stage):
        """Evaluate the mass-solve pairs that are ready after this stage."""

        _, c = self.ac

        for j, k in self.tableau.expl_solve_dict.get(stage, ()):

            self.u_arg1.assign(self.us[j])
            self.u_arg2.assign(self.us[k])
            c.assign(self.tableau.c_values[j])

            self.mass_solver.solve()

            self.num_mass_nonlinear_iterations += self.mass_solver.snes.getIterationNumber()
            self.num_mass_linear_iterations += self.mass_solver.snes.getLinearSolveIterations()

            derivative = self.fs[j, k]
            derivative.assign(self.k)

            # Zero derivative for auxiliary fields
            for field in self.aux_indices:
                derivative.subfunctions[field].assign(0)

    def advance(self):
        """Takes a single time step"""

        ns = self.tableau.num_stages
        args = self.tableau.impl_args
        coeffs = self.tableau.impl_coeffs
        impl_indices = self.tableau.impl_indices
        a_list = self.tableau.a_list
        abscissae = self.tableau.c_values

        a, c = self.ac

        u_stage = self.u_stage
        u_tilde = self.u_tilde
        fs = self.fs

        dtc = float(self.dt)

        u_stage.assign(self.u)
        self.us[0].assign(u_stage)
        self._evaluate_explicit_pairs(0)

        # Loop over remaining stages
        for i in range(1, ns):
            j, k = impl_indices[i-1]
            a.assign(coeffs[i-1])
            c.assign(abscissae[j])
            self.c_bc.assign(abscissae[i])
            self.u_exp.assign(self.us[i-1])

            # Sum over previous stages
            u_tilde.assign(self.u)
            a_indices, a_values = a_list[i-1]
            for jk, a_ijk in zip(a_indices, a_values):
                f_ = fs[tuple(jk)]
                for u_t_bit, fbit in zip(u_tilde.subfunctions, f_.subfunctions):
                    u_t_bit += dtc * float(a_ijk) * fbit

            # Implicit solve
            arg = args[i-1]

            self.solvers[arg].solve()
            self.num_nonlinear_iterations[arg] += self.solvers[arg].snes.getIterationNumber()
            self.num_linear_iterations[arg] += self.solvers[arg].snes.getLinearSolveIterations()

            # Store the stage and its implicit residual before any mass solves.
            self.us[i].assign(u_stage)
            fs[j, k].assign((u_stage - u_tilde)/(dtc * a))
            self._evaluate_explicit_pairs(i)

        # Ready for next step
        c.assign(0.0)

        self._finalize()
        self.num_steps += 1

    def _finalize_general(self):
        """Finalize by summing over stage derivatives"""
        b_indices = self.tableau.b_indices
        b_values = self.tableau.b_values
        u = self.u
        fs = self.fs
        dtc = float(self.dt)

        for jk, b_jk in zip(b_indices, b_values):
            f_ = fs[tuple(jk)]
            for ubit, fbit in zip(u.subfunctions, f_.subfunctions):
                ubit += dtc * float(b_jk) * fbit

    def _finalize_stiffly_accurate(self):
        """Finalize stiffly accurate case by assigning last stage"""
        self.u.assign(self.u_stage)

    # (NOTE): Consistent auxiliary fields could be computed at the end of the step
    # with another mass solve. For now, this is neglected but a warning is raised
    # to notify the user.

    def solver_stats(self):
        """Returns solver data"""
        return (self.num_steps,
                self.num_nonlinear_iterations,
                self.num_linear_iterations,
                self.num_mass_nonlinear_iterations,
                self.num_mass_linear_iterations)
