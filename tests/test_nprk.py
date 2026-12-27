import numpy as np
import pytest
from firedrake import UnitIntervalMesh, FunctionSpace, SpatialCoordinate, \
    cos, sin, pi, exp, div, grad, Function, inner, dx, TestFunction, errornorm, \
    norm, Constant, IntervalMesh, atan, DirichletBC, assemble, ds, split, TestFunctions
from irksome import Dt, MeshConstant, NonlinearlyPartitionedRKTimeStepper, \
    IMIMNPRKTableau, IMEXNPRKTableau, NPRKTableau


@pytest.mark.parametrize("stage_weight, expected", [(1.0, True), (0.999999, False)])
def test_nprk_stiff_accuracy(stage_weight, expected):
    """Check that stiff accuracy requires a tight match between final stage and output weights."""
    tableau = NPRKTableau({(1, 1, 0): stage_weight}, {(1, 0): 1.0}, order=1)
    assert tableau.is_stiffly_accurate is expected


def test_nprk_stepper_rejects():
    """Tableaux can be defined generally but only some are compatible with the stepper"""
    a = {(1, 1, 0): 0.5, (2, 2, 0): 1.0}
    tableau = NPRKTableau(a, {(2, 1): 1.0}, order=1)

    # The stepper validates the tableau before accessing the form or functions.
    with pytest.raises(ValueError, match="Operator evaluations must pair equal or adjacent stages"):
        NonlinearlyPartitionedRKTimeStepper(None, tableau, None, None, None, None, None)

    # Invalid tableaux are rejected when constructed
    a, b = {(1, 1, 0): 1.0}, {(1, 0): 1.0}
    with pytest.raises(ValueError, match="Weighting matrix indices"):
        NPRKTableau(a, {(5, 0): 1.0}, order=1)
    with pytest.raises(ValueError, match="order must be positive"):
        NPRKTableau(a, b, order=0)
    with pytest.raises(TypeError, match="order must be an integer"):
        NPRKTableau(a, b, order=True)
    with pytest.raises(ValueError, match="finite"):
        NPRKTableau({(1, 1, 0): float("nan")}, b, order=1)
    with pytest.raises(TypeError, match="integers"):
        NPRKTableau({(True, 1, 0): 1.0}, b, order=1)


def burgers(nprk_tableau, order, N):
    msh = UnitIntervalMesh(N)
    V = FunctionSpace(msh, "CG", order)
    MC = MeshConstant(msh)
    dt = MC.Constant(0.1 / N)
    t = MC.Constant(0.0)
    (x,) = SpatialCoordinate(msh)

    # Choose uexact so rhs is nonzero
    uexact = cos(pi*x)*exp(-t)
    EPS = 1/200.0
    rhs = Dt(uexact) + uexact*uexact.dx(0) - EPS*div(grad(uexact))
    u = Function(V)
    u.interpolate(uexact)

    u1, u2 = Function(V), Function(V)

    v = TestFunction(V)

    F = (
        inner(Dt(u), v) * dx
        + inner(u2*u1.dx(0), v) * dx
        + inner(EPS*grad(u1), grad(v)) * dx
        - inner(rhs, v) * dx
    )

    luparams = {"mat_type": "aij", "ksp_type": "preonly", "pc_type": "lu"}

    stepper = NonlinearlyPartitionedRKTimeStepper(F, nprk_tableau, t, dt, u, u1, u2,
                                                  arg1_solver_parameters=luparams,
                                                  arg2_solver_parameters=luparams,
                                                  mass_parameters=luparams)

    t_end = 0.1
    while float(t) < t_end:
        if float(t) + float(dt) > t_end:
            dt.assign(t_end - float(t))
        stepper.advance()
        t.assign(float(t) + float(dt))

    return (errornorm(uexact, u) / norm(uexact))


@pytest.mark.parametrize("nprk_t", [
    pytest.param(IMIMNPRKTableau("mp"), id="Midpoint"),
    pytest.param(IMIMNPRKTableau("cn"), id="Crank-Nicholson"),
    pytest.param(IMIMNPRKTableau("stiff2"), id="Stiff-2"),
    pytest.param(IMEXNPRKTableau("euler"), id="IMEX Forward Euler"),
    pytest.param(IMEXNPRKTableau("2[32]a"), id="IMEX 2[32]a"),
    pytest.param(IMEXNPRKTableau("2[32]b"), id="IMEX 2[32]b"),
    pytest.param(IMEXNPRKTableau("2[31]"), id="IMEX 2[31]"),
    pytest.param(IMEXNPRKTableau("2[43]-Si"), id="IMEX 2[43]-Si"),
    pytest.param(IMEXNPRKTableau("2[43]-SiSa"), id="IMEX 2[43]-SiSa"),
    pytest.param(IMEXNPRKTableau("3[54]-Sa"), id="IMEX 3[54]-Sa"),
    pytest.param(IMEXNPRKTableau("3[54]-Si"), id="IMEX 3[54]-Si"),
])
def test_1d_burgers(nprk_t):
    order = nprk_t.order
    errs = np.array([burgers(nprk_t, order, 10*2**p) for p in [3, 4]])
    print(errs)
    conv = np.log2(errs[0]/errs[1])
    print(conv)
    assert conv > order-0.4


def heat_dirichletbc(nprk_tableau):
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

    u1, u2 = Function(V), Function(V)

    v = TestFunction(V)
    F = (
        inner(Dt(u), v) * dx
        + 0.5*inner(grad(u1), grad(v)) * dx
        + 0.5*inner(grad(u2), grad(v)) * dx
        - inner(rhs, v) * dx
    )

    bc = [
        DirichletBC(V, u_1, 2),
        DirichletBC(V, u_0, 1),
    ]

    luparams = {"mat_type": "aij", "ksp_type": "preonly", "pc_type": "lu"}

    stepper = NonlinearlyPartitionedRKTimeStepper(F, nprk_tableau, t, dt, u, u1, u2, bcs=bc,
                                                  arg1_solver_parameters=luparams,
                                                  arg2_solver_parameters=luparams,
                                                  mass_parameters=luparams)

    bnd_error = inner(u - uexact, u - uexact) * ds
    t_end = 2.0
    while float(t) < t_end:
        print("Current time: ", float(t))
        if float(t) + float(dt) > t_end:
            dt.assign(t_end - float(t))
        stepper.advance()
        t.assign(float(t) + float(dt))
        # Check solution and boundary values
        assert errornorm(uexact, u) / norm(uexact) < 10.0 ** -3
        assert abs(assemble(bnd_error)) ** 0.5 < 1e-12


@pytest.mark.parametrize("nprk_t", [IMIMNPRKTableau("cn"),
                                    IMIMNPRKTableau("stiff2")],
                         ids=["Crank-Nicholson", "2nd Order Stiffly Accurate"])
def test_1d_heat_dirichletbc(nprk_t):
    heat_dirichletbc(nprk_t)


def heat_timedep_bc(nprk_tableau, N):
    """Solve the heat equation with time-dependent Dirichlet data and no spatial error."""

    msh = IntervalMesh(10, 1.0)
    V = FunctionSpace(msh, "CG", 1)
    MC = MeshConstant(msh)
    t_end = 0.5
    dt = MC.Constant(t_end / N)
    t = MC.Constant(0.0)
    (x,) = SpatialCoordinate(msh)

    uexact = 1 + x * (1 + sin(2 * t))
    rhs = Dt(uexact) - div(grad(uexact))
    u = Function(V)
    u.interpolate(uexact)

    u1, u2 = Function(V), Function(V)
    v = TestFunction(V)
    F = (inner(Dt(u) - rhs, v) + inner(grad(u1), grad(v))) * dx
    bc = DirichletBC(V, uexact, "on_boundary")

    luparams = {"mat_type": "aij", "ksp_type": "preonly", "pc_type": "lu"}
    stepper = NonlinearlyPartitionedRKTimeStepper(F, nprk_tableau, t, dt, u, u1, u2, bcs=bc,
                                                  arg1_solver_parameters=luparams,
                                                  arg2_solver_parameters=luparams,
                                                  mass_parameters=luparams)
    for _ in range(N):
        stepper.advance()
        t.assign(float(t) + float(dt))

    return errornorm(uexact, u) / norm(uexact)


@pytest.mark.parametrize("nprk_t", [
    pytest.param(IMIMNPRKTableau("stiff2"), id="Stiff-2"),
    pytest.param(IMEXNPRKTableau("2[31]"), id="IMEX 2[31]"),
    pytest.param(IMEXNPRKTableau("2[32]a"), id="IMEX 2[32]a"),
])
def test_1d_heat_timedep_bc(nprk_t):
    """Time-dependent boundary data must be handled consistently by the stage and mass solves."""
    errs = np.array([heat_timedep_bc(nprk_t, N) for N in [20, 40]])
    conv = np.log2(errs[0] / errs[1])
    assert conv > nprk_t.order - 0.4


def test_nprk_auxiliary_variable():
    mesh = UnitIntervalMesh(2)
    V = FunctionSpace(mesh, "CG", 1)
    Z = V * V
    state = Function(Z)
    u1, u2 = Function(Z), Function(Z)
    u, z = split(state)
    v, w = TestFunctions(Z)

    MC = MeshConstant(mesh)
    t = MC.Constant(0.0)
    dt = MC.Constant(0.125)

    # u' = 1 + z, with the algebraic constraint z = u - t**2 / 2.
    F = (inner(Dt(u) - (1 + z), v) + inner(z - u + 0.5 * t**2, w)) * dx

    # Stiff-2 uses a mass solve at the beginning of each step and returns the last stage.
    tableau = IMIMNPRKTableau("stiff2")
    luparams = {"snes_type": "ksponly", "mat_type": "aij", "ksp_type": "preonly", "pc_type": "lu"}
    stepper = NonlinearlyPartitionedRKTimeStepper(
        F, tableau, t, dt, state, u1, u2, aux_indices=[1],
        arg1_solver_parameters=luparams, arg2_solver_parameters=luparams,
        mass_parameters=luparams,
    )

    for _ in range(3):
        stepper.advance()
        t.assign(float(t) + float(dt))
        assert norm(u - (t + 0.5 * t**2)) < 1e-10
        assert norm(z - t) < 1e-10
