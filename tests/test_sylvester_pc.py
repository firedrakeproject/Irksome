import numpy
import pytest
from firedrake import (
    Constant, DirichletBC, Function, FunctionSpace, RectangleMesh,
    SpatialCoordinate, TestFunction, TestFunctions, TrialFunction,
    UnitSquareMesh, VectorFunctionSpace, as_vector, derivative, div, dot,
    dx, errornorm, exp, grad, inner, norm, pi, sin, split
)
from firedrake.petsc import PETSc
from irksome import (
    Dt, GaussLegendre, MeshConstant, RadauIIA, TimeStepper
)
from irksome.sylvester import nonzero_blocks
from irksome.tools import AI, IA


def lu_params(nonlinear=False):
    return {"snes_type": "newtonls" if nonlinear else "ksponly",
            "snes_linesearch_type": "basic",
            "snes_rtol": 1e-12, "snes_atol": 1e-14,
            "mat_type": "aij", "ksp_type": "preonly", "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps"}


def sylvester_params(nonlinear=False, **extra):
    params = {"snes_type": "newtonls" if nonlinear else "ksponly",
              "snes_linesearch_type": "basic",
              "snes_rtol": 1e-12, "snes_atol": 1e-14,
              "mat_type": "matfree",
              "ksp_type": "fgmres", "ksp_rtol": 1e-10,
              "pc_type": "python",
              "pc_python_type": "irksome.IRKSylvesterPC",
              "sylvester_ksp_rtol": 1e-11}
    params.update(extra)
    return params


def get_pc(stepper):
    return stepper.solver.snes.ksp.pc.getPythonContext()


def run(problem, params, tableau, dts, **kwargs):
    """Take one step for each time step in dts and return the solution
    and the outer Krylov iterations per step."""
    F, u, bcs, t, dt = problem()
    stepper = TimeStepper(F, tableau, t, dt, u, bcs=bcs,
                          solver_parameters=params, **kwargs)
    its = []
    for dt_ in dts:
        dt.assign(dt_)
        stepper.advance()
        t.assign(float(t) + dt_)
        its.append(stepper.solver.snes.getLinearSolveIterations()
                   / max(1, stepper.solver.snes.getIterationNumber()))
    return u, its, stepper


def heat(N=8, forcing=True):
    msh = UnitSquareMesh(N, N)

    def problem():
        V = FunctionSpace(msh, "CG", 2)
        MC = MeshConstant(msh)
        t, dt = MC.Constant(0.0), MC.Constant(0.1)
        x, y = SpatialCoordinate(msh)
        uexact = sin(pi * x) * sin(pi * y) * exp(-t)
        u = Function(V).interpolate(uexact)
        v = TestFunction(V)
        F = inner(Dt(u), v) * dx + inner(grad(u), grad(v)) * dx
        if forcing:
            F -= inner(Dt(uexact) - div(grad(uexact)), v) * dx
        return F, u, DirichletBC(V, 0, "on_boundary"), t, dt
    return problem


def nonlinear_heat(N=8):
    msh = UnitSquareMesh(N, N)

    def problem():
        V = FunctionSpace(msh, "CG", 2)
        MC = MeshConstant(msh)
        t, dt = MC.Constant(0.0), MC.Constant(0.1)
        x, y = SpatialCoordinate(msh)
        uexact = 2 * sin(pi * x) * sin(pi * y) * (1 + sin(2 * pi * t) / 2)
        u = Function(V).interpolate(uexact)
        v = TestFunction(V)
        F = (inner(Dt(u), v) * dx + inner((1 + u**2) * grad(u), grad(v)) * dx
             - inner(Dt(uexact) - div((1 + uexact**2) * grad(uexact)), v) * dx)
        return F, u, DirichletBC(V, 0, "on_boundary"), t, dt
    return problem


def channel(nu=1, convection=False, N=4):
    """Stokes or Navier-Stokes flow in a channel with a time-dependent
    parabolic inflow and a do-nothing outflow."""
    msh = RectangleMesh(4 * N, N, 4.0, 1.0)

    def problem():
        V = VectorFunctionSpace(msh, "CG", 2)
        W = V * FunctionSpace(msh, "CG", 1)
        MC = MeshConstant(msh)
        t, dt = MC.Constant(0.0), MC.Constant(0.1)
        x, y = SpatialCoordinate(msh)
        up = Function(W)
        u, p = split(up)
        v, q = TestFunctions(W)
        F = (inner(Dt(u), v) * dx + Constant(nu) * inner(grad(u), grad(v)) * dx
             - p * div(v) * dx - div(u) * q * dx)
        if convection:
            F += inner(dot(grad(u), u), v) * dx
        inflow = as_vector([4 * y * (1 - y) * (1 + sin(pi * t) / 2), 0])
        bcs = [DirichletBC(W.sub(0), inflow, 1),
               DirichletBC(W.sub(0), 0, (3, 4))]
        return F, up, bcs, t, dt
    return problem


@pytest.mark.parametrize("kwargs", [
    dict(stage_type="deriv", splitting=AI),
    dict(stage_type="deriv", splitting=IA),
    dict(stage_type="value", splitting=AI),
    dict(stage_type="value", splitting=AI, basis_type="Bernstein")],
    ids=["deriv-AI", "deriv-IA", "value-AI", "value-Bernstein"])
@pytest.mark.parametrize("tableau", [RadauIIA(1), RadauIIA(3), GaussLegendre(2)])
def test_heat(kwargs, tableau):
    """For a linear problem the preconditioner is a solver."""
    if kwargs.get("basis_type") and tableau.num_stages == 1:
        pytest.skip("A one-stage method has one basis")
    dts = [0.1] * 3
    problem = heat()
    ulu, _, _ = run(problem, lu_params(), tableau, dts, **kwargs)
    u, its, _ = run(problem, sylvester_params(), tableau, dts, **kwargs)
    assert its == [1, 1, 1]
    assert errornorm(ulu, u) < 1e-9 * norm(ulu)


@pytest.mark.parametrize("linearisation", ["mean", "last", "start"])
def test_nonlinear_heat(linearisation):
    dts = [0.1] * 2
    params = sylvester_params(nonlinear=True,
                              sylvester_linearisation=linearisation,
                              sylvester_residual="sylvester",
                              sylvester_ksp_rtol=1e-3)
    problem = nonlinear_heat()
    ulu, _, _ = run(problem, lu_params(True), RadauIIA(2), dts)
    u, its, stepper = run(problem, params, RadauIIA(2), dts)
    assert get_pc(stepper).linearisation == linearisation
    assert max(its) <= 10
    assert errornorm(ulu, u) < 1e-9 * norm(ulu)


@pytest.mark.parametrize("convection", [False, True])
def test_channel(convection):
    """A DAE: the pressure has no time derivative."""
    dts = [0.1] * 2
    problem = channel(nu=0.1 if convection else 1, convection=convection)
    ulu, _, _ = run(problem, lu_params(convection), RadauIIA(2), dts)
    u, its, stepper = run(problem, sylvester_params(convection), RadauIIA(2), dts)
    assert get_pc(stepper).algebraic_fields == [1]
    # M_1 has no coefficients: the convection term does not couple to p
    assert get_pc(stepper)._M_constant
    if not convection:
        assert its == [1, 1]
    assert errornorm(ulu, u) < 1e-8 * norm(ulu)


def test_nonzero_blocks():
    """The pressure-pressure block of the Navier-Stokes Jacobian is zero."""
    msh = UnitSquareMesh(2, 2)
    W = VectorFunctionSpace(msh, "CG", 2) * FunctionSpace(msh, "CG", 1)
    up = Function(W)
    u, p = split(up)
    v, q = TestFunctions(W)
    F = (inner(grad(u), grad(v)) * dx + inner(dot(grad(u), u), v) * dx
         - p * div(v) * dx - div(u) * q * dx)
    assert nonzero_blocks(derivative(F, up)) == {(0, 0), (0, 1), (1, 0)}


def test_algebraic_block_not_zero():
    """A Jacobian with a nonzero algebraic-algebraic block is rejected."""
    def penalised():
        F, up, bcs, t, dt = channel()()
        p = split(up)[1]
        q = TestFunctions(up.function_space())[1]
        return F + Constant(1e-3) * p * q * dx, up, bcs, t, dt

    with pytest.raises(PETSc.Error) as e:
        run(penalised, sylvester_params(), RadauIIA(2), [0.1])
    assert isinstance(e.value.__cause__, NotImplementedError)


def reaction_diffusion(grouped):
    """A linear reaction-diffusion problem. With ``grouped`` the reaction
    term is in the same integral as the time derivative."""
    msh = UnitSquareMesh(8, 8)

    def problem():
        V = FunctionSpace(msh, "CG", 2)
        MC = MeshConstant(msh)
        t, dt = MC.Constant(0.0), MC.Constant(0.1)
        x, y = SpatialCoordinate(msh)
        u = Function(V).interpolate(sin(pi * x) * sin(pi * y))
        v = TestFunction(V)
        if grouped:
            F = inner(Dt(u) + u, v) * dx
        else:
            F = inner(Dt(u), v) * dx + inner(u, v) * dx
        F += inner(grad(u), grad(v)) * dx
        return F, u, DirichletBC(V, 0, "on_boundary"), t, dt
    return problem


@pytest.mark.parametrize("grouped", [False, True])
def test_reaction_in_time_derivative_term(grouped):
    """M is the derivative with respect to Dt(u), also if a term has both
    Dt(u) and u."""
    dts = [0.1] * 2
    problem = reaction_diffusion(grouped)
    ulu, _, _ = run(problem, lu_params(), RadauIIA(3), dts)
    u, its, _ = run(problem, sylvester_params(), RadauIIA(3), dts)
    assert its == [1, 1]
    assert errornorm(ulu, u) < 1e-9 * norm(ulu)


def test_bilinear_form():
    """The semi-discrete problem can be given as a bilinear form."""
    msh = UnitSquareMesh(8, 8)
    V = FunctionSpace(msh, "CG", 2)
    x, y = SpatialCoordinate(msh)

    def problem():
        MC = MeshConstant(msh)
        t, dt = MC.Constant(0.0), MC.Constant(0.1)
        u0 = Function(V).interpolate(sin(pi * x) * sin(pi * y))
        u, v = TrialFunction(V), TestFunction(V)
        F = inner(Dt(u), v) * dx + inner(grad(u), grad(v)) * dx
        return F, u0, DirichletBC(V, 0, "on_boundary"), t, dt

    dts = [0.1] * 2
    ulu, _, _ = run(problem, lu_params(), RadauIIA(3), dts)
    u, its, _ = run(problem, sylvester_params(), RadauIIA(3), dts)
    assert its == [1, 1]
    assert errornorm(ulu, u) < 1e-9 * norm(ulu)


def test_mixed_mass():
    """A mass matrix with zero diagonal blocks can be invertible: then no
    field is algebraic."""
    msh = UnitSquareMesh(8, 8)

    def problem():
        V = FunctionSpace(msh, "CG", 1)
        W = V * V
        MC = MeshConstant(msh)
        t, dt = MC.Constant(0.0), MC.Constant(0.1)
        x, y = SpatialCoordinate(msh)
        w = Function(W)
        w.subfunctions[0].interpolate(sin(pi * x))
        w.subfunctions[1].interpolate(sin(pi * y))
        a, b = split(w)
        v, q = TestFunctions(W)
        F = (Dt(a) * q * dx + Dt(b) * v * dx + a * v * dx + b * q * dx
             + inner(grad(a), grad(v)) * dx + inner(grad(b), grad(q)) * dx)
        return F, w, [], t, dt

    dts = [0.1] * 2
    ulu, _, _ = run(problem, lu_params(), RadauIIA(2), dts)
    u, its, stepper = run(problem, sylvester_params(), RadauIIA(2), dts)
    assert get_pc(stepper).algebraic_fields == []
    assert its == [1, 1]
    assert errornorm(ulu, u) < 1e-9 * norm(ulu)


@pytest.mark.parametrize("splitting", [AI, IA])
@pytest.mark.parametrize("linearisation", ["mean", "last"])
def test_linearisation_state(splitting, linearisation):
    """The Jacobian is evaluated at the stage values of the stepper."""
    params = sylvester_params(nonlinear=True,
                              sylvester_linearisation=linearisation)
    _, _, stepper = run(nonlinear_heat(), params, RadauIIA(2), [0.1],
                        splitting=splitting)
    pc = get_pc(stepper)
    rng = numpy.random.default_rng(0)
    for z in stepper.stages.subfunctions:
        z.dat.data[:] = rng.random(z.dat.data_ro.shape)
    pc.update(stepper.solver.snes.ksp.pc)

    A1, _ = splitting(numpy.asarray(stepper.butcher_tableau.A, dtype=float))
    dt = float(stepper.dt)
    w = [z.dat.data_ro for z in stepper.stages.subfunctions]
    U = [stepper.u0.dat.data_ro + dt * sum(A1[i, j] * w[j] for j in range(len(w)))
         for i in range(len(w))]
    expected = U[-1] if linearisation == "last" else sum(U) / len(U)
    assert numpy.allclose(pc.state.dat.data_ro, expected, rtol=1e-12)


def test_restrict_not_supported():
    with pytest.raises(PETSc.Error) as e:
        run(heat(), sylvester_params(), RadauIIA(2), [0.1], restrict=True)
    assert isinstance(e.value.__cause__, NotImplementedError)


def test_time_step_change():
    """The preconditioner follows changes of the time step."""
    dts = [0.1, 0.05, 0.2]
    problem = heat()
    ulu, _, _ = run(problem, lu_params(), RadauIIA(2), dts)
    u, its, stepper = run(problem, sylvester_params(), RadauIIA(2), dts)
    assert its == [1, 1, 1]
    assert get_pc(stepper).dt == 0.2
    assert errornorm(ulu, u) < 1e-9 * norm(ulu)

    problem = channel()
    ulu, _, _ = run(problem, lu_params(), RadauIIA(2), dts)
    u, its, stepper = run(problem, sylvester_params(), RadauIIA(2), dts[:1])
    pc = get_pc(stepper)
    beta, state = pc.op.beta, pc.op.M1.stateGet()
    for dt_ in dts[1:]:
        stepper.dt.assign(dt_)
        stepper.advance()
        stepper.t.assign(float(stepper.t) + dt_)
        its.append(stepper.solver.snes.getLinearSolveIterations())
    assert its == [1, 1, 1]
    # beta changes with the time step, but M_1 and its solver do not
    assert pc.op.beta != beta
    assert pc.op.M1.stateGet() == state
    assert errornorm(ulu, u) < 1e-8 * norm(ulu)


def test_low_rank_rhs():
    """Without forcing and with a zero initial guess, the stage residuals
    are equal: the right-hand side has rank one."""
    problem = heat(forcing=False)
    u, its, stepper = run(problem, sylvester_params(), RadauIIA(3), [0.1])
    pc = get_pc(stepper)
    assert pc.rank == 1
    assert pc.ksp.getPythonContext().block_size == 1
    ulu, _, _ = run(problem, lu_params(), RadauIIA(3), [0.1])
    assert errornorm(ulu, u) < 1e-9 * norm(ulu)

    # zero right-hand side
    pcobj = stepper.solver.snes.ksp.pc
    x, y = pcobj.getOperators()[0].createVecs()
    x.zeroEntries()
    y.set(1.0)
    pc.apply(pcobj, x, y)
    assert pc.rank == 0
    assert y.norm() == 0


def iterative_inner(ksp_type="gmres"):
    params = {"ksp_type": ksp_type, "ksp_rtol": 1e-12, "pc_type": "jacobi"}
    if ksp_type == "hpddm":
        params["ksp_hpddm_type"] = "gmres"
    return params


@pytest.mark.parametrize("ksp_type", [
    "gmres",
    pytest.param("hpddm", marks=pytest.mark.skipif(
        not PETSc.Sys.hasExternalPackage("hpddm"),
        reason="PETSc was built without HPDDM"))])
def test_fused(ksp_type):
    """Block solves with K and M give the same result."""
    dts = [0.1] * 2
    common = dict(sylvester_K=iterative_inner(ksp_type),
                  sylvester_M=iterative_inner(ksp_type))
    problem = heat()
    u1, its1, _ = run(problem, sylvester_params(**common), RadauIIA(3), dts)
    u2, its2, stepper = run(problem,
                            sylvester_params(sylvester_ksp_eksp_fuse=True, **common),
                            RadauIIA(3), dts)
    assert get_pc(stepper).ksp.getPythonContext().fuse
    assert its1 == its2
    assert errornorm(u1, u2) < 1e-9 * norm(u1)


@pytest.mark.parametrize("problem", ["heat", "channel"])
def test_parallel(problem):
    """Also run in parallel: mpiexec -n 2 python -m pytest -k test_parallel"""
    problem = {"heat": heat(), "channel": channel()}[problem]
    dts = [0.1] * 2
    ulu, _, _ = run(problem, lu_params(), RadauIIA(2), dts)
    u, its, _ = run(problem, sylvester_params(), RadauIIA(2), dts)
    assert its == [1, 1]
    assert errornorm(ulu, u) < 1e-8 * norm(ulu)
