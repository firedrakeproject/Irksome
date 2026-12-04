"""Goal-oriented adaptivity in TIME for the 1D heat equation.

The spatial mesh is fixed; the time grid starts with 4 slabs and DWR bisects the slabs
that matter for the goal J(u) = int_0^T int_Omega u dx dt. Checks that the estimator is
sharp (Ieff close to 1) and that the goal error decreases at the expected rate.
"""
import pytest
import numpy
from firedrake import *
from irksome import DiscontinuousGalerkinScheme, Dt, TimeStepper

from irksome.goal_adapt import dwr_spacetime_adaptivity, print_estimates, reference_goal, solve_primal

T = 1.0


def time_variables(mesh):
    R = FunctionSpace(mesh, "R", 0)
    return Function(R), Function(R)


def heat_1d(mesh, t):
    """u_t - u_xx = f on (0, 1), u = 0 on the boundary, goal J(u) = int_0^T int u dx dt."""
    V = FunctionSpace(mesh, "CG", 2)
    u = Function(V)
    v = TestFunction(V)
    x, = SpatialCoordinate(mesh)
    f = sin(pi * x)
    F = inner(Dt(u), v) * dx + inner(grad(u), grad(v)) * dx - inner(f, v) * dx
    bcs = DirichletBC(V, 0, "on_boundary")
    u.interpolate(sin(pi * x))
    goal = u * dx
    return F, u, bcs, goal


def reaction_1d(mesh, t):
    """Nonlinear PDE u_t - u_xx + u^3 = f, goal J(u) = int_0^T int u dx dt."""
    V = FunctionSpace(mesh, "CG", 2)
    u, v = Function(V), TestFunction(V)
    x, = SpatialCoordinate(mesh)
    f = (1 + t) * sin(pi * x)
    F = inner(Dt(u), v) * dx + inner(grad(u), grad(v)) * dx + inner(u**3, v) * dx - inner(f, v) * dx
    u.interpolate(sin(pi * x))
    return F, u, DirichletBC(V, 0, "on_boundary"), u * dx


def heat_quadratic_goal(mesh, t):
    """Linear PDE, nonlinear goal J(u) = int_0^T int (u + u^2) dx dt."""
    V = FunctionSpace(mesh, "CG", 2)
    u, v = Function(V), TestFunction(V)
    x, = SpatialCoordinate(mesh)
    f = (1 + t) * sin(pi * x)
    F = inner(Dt(u), v) * dx + inner(grad(u), grad(v)) * dx - inner(f, v) * dx
    u.interpolate(sin(pi * x))
    return F, u, DirichletBC(V, 0, "on_boundary"), (u + u * u) * dx


def adapt(problem, nx, rounds, order=0, **kwargs):
    mesh = UnitIntervalMesh(nx)
    t, dt = time_variables(mesh)
    nodes = numpy.linspace(0.0, T, 4 + 1)
    J_ref = reference_goal(lambda m: problem(m, t), mesh, T, t, dt, nsteps=512, order=2)
    F, u, bcs, goal = problem(mesh, t)
    stepper = TimeStepper(F, DiscontinuousGalerkinScheme(order, quadrature_degree="auto"), t, dt, u,
                          bcs=bcs, solver_parameters={"ksp_type": "preonly", "pc_type": "lu"})
    u_init = u.copy(deepcopy=True)
    estimates = []
    for _ in range(rounds):
        u.assign(u_init)
        primal = solve_primal(stepper, nodes)
        nodes, eta = dwr_spacetime_adaptivity(stepper, nodes, primal, goal, exact_goal=J_ref,
                                              estimates=estimates, **kwargs)
        yield estimates
    print()
    print_estimates(estimates)


@pytest.mark.parametrize("order", [0])
def test_goal_adapt(order):
    for estimates in adapt(heat_1d, 8, 5, order):
        row = estimates[-1]
        assert abs(row["Ieff"] - 1) < 0.05
        if len(estimates) > 1:
            prev = estimates[-2]
            rate = ((numpy.log(abs(prev["error"])) - numpy.log(abs(row["error"])))
                    / (numpy.log(row["Nt"]) - numpy.log(prev["Nt"])))
            assert rate > order + 0.9


@pytest.mark.parametrize("problem", [reaction_1d, heat_quadratic_goal])
def test_goal_adapt_nonlinear(problem):
    """Nonlinear estimator: z_h from the primal tape, z+ linearised at u+.
    time_enrichment=2: with the default 1 Ieff is only ~0.82 on the coarsest grids."""
    for estimates in adapt(problem, 16, 3, estimator="nonlinear", time_enrichment=2):
        assert abs(estimates[-1]["Ieff"] - 1) < 0.05


def test_linear_estimator_rejects_nonlinear_problem():
    with pytest.raises(ValueError, match="nonlinear"):
        next(adapt(reaction_1d, 4, 1))


def test_constant_dt_rejected():
    mesh = UnitIntervalMesh(4)
    t, dt = Constant(0.0), Constant(0.0)
    F, u, bcs, goal = heat_1d(mesh, t)
    stepper = TimeStepper(F, DiscontinuousGalerkinScheme(0), t, dt, u, bcs=bcs)
    with pytest.raises(ValueError, match="Real space|'R'"):
        solve_primal(stepper, numpy.linspace(0, 1, 3))
