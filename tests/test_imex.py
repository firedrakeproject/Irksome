import numpy as np
import pytest
from firedrake import *
from irksome import Dt, MeshConstant, TimeStepper, ARS_DIRK_IMEX, DIRK_IMEX, SSPK_DIRK_IMEX
from irksome.labeling import explicit


def convdiff_neumannbc(butcher_tableau, order, N, labeled=False):
    msh = UnitIntervalMesh(N)
    V = FunctionSpace(msh, "CG", order)
    MC = MeshConstant(msh)
    dt = MC.Constant(0.1 / N)
    t = MC.Constant(0.0)
    (x,) = SpatialCoordinate(msh)

    # Choose uexact so rhs is nonzero
    uexact = cos(pi*x)*exp(-t)
    rhs = Dt(uexact) - div(grad(uexact)) + uexact.dx(0)
    u = Function(V)
    u.interpolate(uexact)

    v = TestFunction(V)
    Fimp = (
        inner(Dt(u), v) * dx
        + inner(grad(u), grad(v)) * dx
        - inner(rhs, v) * dx
    )
    Fexp = inner(u.dx(0), v)*dx

    if labeled:
        F = Fimp + explicit(Fexp)
        Fexp = None
    else:
        F = Fimp

    luparams = {"mat_type": "aij", "ksp_type": "preonly", "pc_type": "lu"}

    stepper = TimeStepper(
        F, butcher_tableau, t, dt, u, Fexp=Fexp,
        solver_parameters=luparams, mass_parameters=luparams,
        stage_type="dirkimex"
    )

    t_end = 0.1
    while float(t) < t_end:
        if float(t) + float(dt) > t_end:
            dt.assign(t_end - float(t))
        stepper.advance()
        t.assign(float(t) + float(dt))

    return (errornorm(uexact, u) / norm(uexact))


@pytest.mark.parametrize("labeled", (True, False))
@pytest.mark.parametrize("bt", [ARS_DIRK_IMEX(1, 1, 1), ARS_DIRK_IMEX(1, 2, 1),
                                ARS_DIRK_IMEX(1, 2, 2), ARS_DIRK_IMEX(2, 2, 2),
                                ARS_DIRK_IMEX(2, 3, 2), ARS_DIRK_IMEX(2, 3, 3),
                                ARS_DIRK_IMEX(3, 4, 3), ARS_DIRK_IMEX(4, 4, 3),
                                SSPK_DIRK_IMEX(2, 2, 2, 2), SSPK_DIRK_IMEX(2, 3, 2, 2),
                                SSPK_DIRK_IMEX(2, 3, 3, 2), SSPK_DIRK_IMEX(3, 3, 3, 2)],
                         ids=["ARS(1,1,1)", "ARS(1,2,1)", "ARS(1,2,2)", "ARS(2,2,2)",
                              "ARS(2,3,2)", "ARS(2,3,3)", "ARS(3,4,3)", "ARS(4,4,3)",
                              "SSP2(2,2,2)", "SSP2(3,2,2)", "SSP2(3,3,2)", "SSP3(3,3,2)"])
def test_1d_convdiff_neumannbc(bt, labeled):
    order = bt.order
    errs = np.array([convdiff_neumannbc(bt, order, 10*2**p, labeled) for p in [3, 4]])
    print(errs)
    conv = np.log2(errs[0]/errs[1])
    print(conv)
    assert conv > order-0.4


def heat_dirichletbc(butcher_tableau):
    # Boundary values
    u_0 = Constant(2.0)
    u_1 = Constant(3.0)

    N = 10
    x0 = 0.0
    x1 = 10.0
    msh = IntervalMesh(N, x1)
    V = FunctionSpace(msh, "CG", 1)
    MC = MeshConstant(msh)
    dt = MC.Constant(1.0 / N)
    t = MC.Constant(0.0)
    (x,) = SpatialCoordinate(msh)

    # Method of manufactured solutions copied from Heat equation demo.
    S = Constant(2.0)
    C = Constant(1000.0)
    B = (x - Constant(x0)) * (x - Constant(x1)) / C
    R = (x * x) ** 0.5
    # Note end linear contribution
    uexact = (
        B * atan(t) * (pi / 2.0 - atan(S * (R - t)))
        + u_0
        + ((x - x0) / x1) * (u_1 - u_0)
    )
    rhs = Dt(uexact) - div(grad(uexact))
    u = Function(V)
    u.interpolate(uexact)
    v = TestFunction(V)
    w = TrialFunction(V)
    F = (
        inner(Dt(w), v) * dx
        + inner(grad(w), grad(v)) * dx
    )
    Fexp = -inner(rhs, v) * dx

    bc = [
        DirichletBC(V, u_1, 2),
        DirichletBC(V, u_0, 1),
    ]

    luparams = {"mat_type": "aij", "ksp_type": "preonly", "pc_type": "lu"}

    stepper = TimeStepper(
        F, butcher_tableau, t, dt, u, Fexp=Fexp, bcs=bc,
        solver_parameters=luparams, mass_parameters=luparams,
        stage_type="dirkimex",
        constant_jacobian=True,
    )

    bnd_error = inner(u-uexact, u-uexact) * ds
    t_end = 2.0
    while float(t) < t_end:
        print("Current time: ", float(t))
        if float(t) + float(dt) > t_end:
            stepper.invalidate_jacobian()
            dt.assign(t_end - float(t))
        stepper.advance()
        t.assign(float(t) + float(dt))
        # Check solution and boundary values
        assert errornorm(uexact, u) / norm(uexact) < 1e-3
        assert abs(assemble(bnd_error)) ** 0.5 < 1e-12


# Note that ARS_DIRK_IMEX(1,1,1), ARS_DIRK_IMEX(2, 2, 2), and ARS_DIRK_IMEX(4,4,3)
# are stiffly accurate, so the DAE-style BC imposition leads to satisfying the BCs
# exactly at each timestep, which we check here.  The other ARS methods are not.
@pytest.mark.parametrize("bt", [ARS_DIRK_IMEX(1, 1, 1), ARS_DIRK_IMEX(2, 2, 2),
                                ARS_DIRK_IMEX(4, 4, 3)],
                         ids=["ARS(1,1,1)", "ARS(2,2,2)", "ARS(4,4,3)"])
def test_1d_heat_dirichletbc(bt):
    heat_dirichletbc(bt)


def test_zero_diagonal_dirichletbc():
    A = np.array([[0.5, 0.0], [0.5, 0.0]])
    bt = DIRK_IMEX(A, A[-1], A.sum(axis=1), np.array([[1.0]]),
                   np.array([0.5, 0.5]), np.array([0.0, 1.0]), 1)
    msh = UnitIntervalMesh(4)
    V = FunctionSpace(msh, "CG", 1)
    t, dt = Constant(0.0), Constant(0.1)
    u, v = Function(V), TestFunction(V)
    F = inner(Dt(u), v) * dx + inner(grad(u), grad(v)) * dx
    stepper = TimeStepper(F, bt, t, dt, u, Fexp=inner(u, v) * dx,
                          bcs=DirichletBC(V, 1 + t, "on_boundary"),
                          stage_type="dirkimex")
    stepper.advance()

    half_step = Function(V)
    Fhalf = inner(half_step, v) * dx + dt/2 * inner(grad(half_step), grad(v)) * dx
    solve(Fhalf == 0, half_step, bcs=DirichletBC(V, 1 + dt/2, "on_boundary"))
    assert np.isfinite(u.dat.data_ro).all()
    assert norm(u - (1 - dt + dt**2/2) * half_step) < 1.e-12


@pytest.mark.parametrize("a,b", [(0.5, 0.0), (0.0, 0.5)], ids=["later stage", "final update"])
def test_zero_diagonal_used_derivative(a, b):
    A = np.array([[0.5, 0, 0], [0.5, 0, 0], [0.5-a, a, 0.5]])
    bt = DIRK_IMEX(A, np.array([0.5-b, b, 0.5]), A.sum(axis=1),
                   np.array([[0.5, 0], [0, 1]]), np.array([0, 1, 0]), np.array([0, 0.5, 1]), 1)
    msh = UnitIntervalMesh(4)
    V = FunctionSpace(msh, "CG", 1)
    t, dt = Constant(0.0), Constant(0.1)
    u, v = Function(V), TestFunction(V)
    F = inner(Dt(u), v) * dx + inner(grad(u), grad(v)) * dx

    def stepper(g):
        return TimeStepper(F, bt, t, dt, u, Fexp=inner(u, v) * dx,
                           bcs=DirichletBC(V, g, "on_boundary"), stage_type="dirkimex")

    stepper(0).advance()
    with pytest.raises(NotImplementedError, match="zero diagonal"):
        stepper(1 + t)


def vecconvdiff_neumannbc(butcher_tableau, order, N):
    msh = UnitIntervalMesh(N)
    V = VectorFunctionSpace(msh, "CG", order, dim=2)
    MC = MeshConstant(msh)
    dt = MC.Constant(0.1 / N)
    t = MC.Constant(0.0)
    (x,) = SpatialCoordinate(msh)

    # Choose uexact so rhs is nonzero
    uexact = as_vector([cos(pi*x)*exp(-t), cos(2*pi*x)*exp(-2*t)])
    rhs = Dt(uexact) - div(grad(uexact)) + uexact.dx(0)
    u = Function(V)
    u.interpolate(uexact)

    v = TestFunction(V)
    F = (
        inner(Dt(u), v) * dx
        + inner(grad(u), grad(v)) * dx
        - inner(rhs, v) * dx
    )
    Fexp = inner(u.dx(0), v)*dx

    luparams = {"mat_type": "aij", "ksp_type": "preonly", "pc_type": "lu"}

    stepper = TimeStepper(
        F, butcher_tableau, t, dt, u, Fexp=Fexp,
        solver_parameters=luparams, mass_parameters=luparams,
        stage_type="dirkimex"
    )

    t_end = 0.1
    while float(t) < t_end:
        if float(t) + float(dt) > t_end:
            dt.assign(t_end - float(t))
        stepper.advance()
        t.assign(float(t) + float(dt))

    return (errornorm(uexact, u) / norm(uexact))


@pytest.mark.parametrize("bt", [ARS_DIRK_IMEX(1, 1, 1), ARS_DIRK_IMEX(2, 3, 2),
                                SSPK_DIRK_IMEX(2, 2, 2, 2), SSPK_DIRK_IMEX(2, 3, 2, 2),
                                SSPK_DIRK_IMEX(2, 3, 3, 2), SSPK_DIRK_IMEX(3, 3, 3, 2)],
                         ids=["ARS(1,1,1)", "ARS(2,3,2)",
                              "SSP2(2,2,2)", "SSP2(3,2,2)",
                              "SSP2(3,3,2)", "SSP3(3,3,2)"])
def test_1d_vecconvdiff_neumannbc(bt):
    order = bt.order
    errs = np.array([vecconvdiff_neumannbc(bt, order, 10*2**p) for p in [3, 4]])
    print(errs)
    conv = np.log2(errs[0]/errs[1])
    print(conv)
    assert conv > order-0.4


def mixed_convdiff(butcher_tableau, order, N):
    msh = UnitIntervalMesh(N)
    V = FunctionSpace(msh, "CG", order)
    W = FunctionSpace(msh, "DG", order-1)
    Z = V * W
    up = Function(Z)
    u, p = split(up)
    v, w = TestFunctions(Z)

    MC = MeshConstant(msh)
    dt = MC.Constant(0.1 / N)
    t = MC.Constant(0.0)
    (x,) = SpatialCoordinate(msh)

    pexact = exp(-t)*cos(2*pi*x)
    uexact = -pexact.dx(0)
    c = Constant(1.0)
    rhs = Dt(pexact) - div(grad(pexact)) - c*pexact.dx(0)

    bc = DirichletBC(Z.sub(0), 0, "on_boundary")
    F = inner(Dt(p), w) * dx + inner(u.dx(0), w) * dx + inner(u, v) * dx - inner(p, v.dx(0)) * dx - inner(rhs, w) * dx
    Fexp = c * inner(u, w) * dx

    luparams = {"mat_type": "aij", "ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}

    stepper = TimeStepper(
        F, butcher_tableau, t, dt, up, Fexp=Fexp, bcs=bc,
        solver_parameters=luparams, mass_parameters=luparams,
        stage_type="dirkimex"
    )

    u, p = up.subfunctions
    u.interpolate(uexact)
    p.interpolate(pexact)

    t_end = 0.1
    while float(t) < t_end:
        if float(t) + float(dt) > t_end:
            dt.assign(t_end - float(t))
        stepper.advance()
        t.assign(float(t) + float(dt))

    return (errornorm(pexact, p) / norm(pexact))


@pytest.mark.parametrize("bt", [ARS_DIRK_IMEX(2, 3, 2),
                                SSPK_DIRK_IMEX(2, 2, 2, 2)],
                         ids=["ARS(2,3,2)",
                              "SSP2(2,2,2)"])
def test_1d_mixed_convdiff(bt):
    order = bt.order
    errs = np.array([mixed_convdiff(bt, order, 10*2**p) for p in [3, 4]])
    print(errs)
    conv = np.log2(errs[0]/errs[1])
    print(conv)
    assert conv > order-0.2
