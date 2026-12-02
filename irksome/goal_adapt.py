"""Goal-oriented adaptivity in TIME only (DWR) for Irksome dG time discretisations.

The spatial mesh is fixed; DWR decides which time slabs to bisect.
    solve_primal                the user's stepper advanced slab by slab, recorded on a tape
    dwr_spacetime_adaptivity    SOLVE (adjoint) -> ESTIMATE -> MARK -> REFINE (bisect slabs)
    solve_enriched              u+ (forward) and z+ (backward) from one taped dG(q+r) solve
    primal_residual             rho(u_h)(z+ - z_h) per slab
    adjoint_residual            rho*(u_h, z_h)(u+ - u_h) per slab
    mark, refine_time           Dorfler marking of the slabs, bisection
    evaluate_goal, reference_goal, print_estimates

All adjoints come from firedrake.adjoint (ReducedFunctional on a tape).
The stepper's t and dt must be Functions on the Real space
FunctionSpace(mesh, "R", 0): a Constant is not recorded per slab on the tape.
"""
import time as clock
from contextlib import nullcontext
import numpy
from firedrake import *
from firedrake.adjoint import (Control, ReducedFunctional, Tape, annotate_tape,
                               continue_annotation, get_working_tape, pause_annotation,
                               set_working_tape)
from firedrake.adjoint_utils.blocks.solving import NonlinearVariationalSolveBlock
from irksome import DiscontinuousGalerkinScheme, TimeStepper
from irksome.ufl.manipulation import remove_time_derivatives, split_time_derivative_terms
import ufl
from ufl import replace
from ufl.algorithms import expand_derivatives, extract_coefficients

__all__ = ["solve_primal", "dwr_spacetime_adaptivity", "reference_goal", "print_estimates"]

LU = {"ksp_type": "preonly", "pc_type": "lu"}


def _end_values(el):
    """Values of the dG time basis at the right end s = 1 of the reference slab."""
    # phi_i(1), in order to compute U(t_{n+1}^-) = sum_i phi_i(1) U_i
    return numpy.asarray(el.tabulate(0, [(1.0,)])[(0,)])[:, 0]


def _is_real(c):
    return isinstance(c, Function) and c.function_space().ufl_element().family() == "Real"


class _Taping:
    """with _Taping(tape): annotate onto tape, then restore the previous tape and state."""
    def __init__(self, tape):
        self.tape = tape

    def __enter__(self):
        self.previous, self.was_annotating = get_working_tape(), annotate_tape()
        set_working_tape(self.tape)
        continue_annotation()
        return self.tape

    def __exit__(self, *exc):
        pause_annotation()
        set_working_tape(self.previous)
        if self.was_annotating:
            continue_annotation()


class Primal(list):
    """Slab records {u_in, stages} of solve_primal, with the tape of the solve and the
    control u(0) on it (z_h is read from that tape, without solving again)."""
    tape = control = None


def solve_primal(stepper, nodes, annotate=True):
    """Advance stepper over the slabs [t_n, t_{n+1}]; one record (u_in, stages) per slab.
    Only estimator="nonlinear" uses the tape, so a
    linear problem may pass annotate=False to skip the taping overhead."""
    primal = Primal()
    if annotate:
        if not (_is_real(stepper.t) and _is_real(stepper.dt)):
            raise ValueError("annotate=True needs t and dt to be Functions on "
                             "FunctionSpace(mesh, 'R', 0), not Constants")
        primal.tape = Tape()
    with (_Taping(primal.tape) if annotate else nullcontext()):
        if annotate:
            primal.control = Control(stepper.u0)
        for n in range(len(nodes) - 1):
            stepper.t.assign(nodes[n])
            stepper.dt.assign(nodes[n + 1] - nodes[n])
            u_in = stepper.u0.copy(deepcopy=True)
            stepper.advance()
            primal.append({"u_in": u_in,
                           "stages": [s.copy(deepcopy=True) for s in stepper.stages.subfunctions]})
    return primal


def _setup(stepper, goal, terminal_goal):
    u, t = stepper.u0, stepper.t
    v, = stepper.F.arguments()
    V = u.function_space()
    if len(V) > 1:
        raise NotImplementedError("This demo backend handles one scalar field.")
    split = split_time_derivative_terms(stepper.F, t=t, timedep_coeffs=(u,))
    m_form = remove_time_derivatives(split.time)
    F_x = split.remainder       # F(u, v; t) without Dt
    z = Function(V, name="z_placeholder")
    # F'(u)(v, z), j'(u)(v), J_T'(u)(v): only for the adjoint residual, never solved
    A = expand_derivatives(derivative(action(F_x, z), u, v))
    dj = None if goal is None else expand_derivatives(derivative(goal, u, v))
    dJT = None if terminal_goal is None else expand_derivatives(derivative(terminal_goal, u, v))
    nonlinear = any(u in extract_coefficients(f) for f in (A, dj, dJT) if f is not None)
    return dict(u=u, v=v, t=t, V=V, z=z, m=m_form, F_x=F_x, A=A, dj=dj, dJT=dJT,
                nonlinear=nonlinear, goal=goal, terminal_goal=terminal_goal, F=stepper.F,
                el=stepper.el, q=stepper.order, primal_bcs=stepper.orig_bcs,
                bcs=[DirichletBC(V, 0, bc.sub_domain) for bc in stepper.orig_bcs])


# ----------------------------------------------------------------------------------------
# DWR: SOLVE (adjoint) -> ESTIMATE -> MARK -> REFINE
# ----------------------------------------------------------------------------------------
def dwr_spacetime_adaptivity(stepper, nodes, primal, goal, terminal_goal=None, *,
                             estimator="linear", time_enrichment=1, theta=0.5,
                             exact_goal=None, estimates=None, npoints=12):
    """One DWR step in time. Returns (the refined time nodes, eta).

    The goal is J(u) = int_0^T goal(u(t), t) dt + terminal_goal(u(T)):
    goal          : a 0-form in u (and t), integrated over [0, T]; None for none
    terminal_goal : a 0-form in u, evaluated at the final time T; None for none
    estimator     : "linear"     F and the goal are linear in u:
                                 eta = rho(u_h)(z+ - Pi_h z+)
                    "nonlinear"  eta = 1/2 rho(u_h)(z+ - z_h) + 1/2 rho*(u_h, z_h)(u+ - u_h),
                                 z_h from the tape of solve_primal
    time_enrichment : r, z+ and u+ are dG(q + r) in time; Pi_h interpolates onto dG(q)
    theta         : Doerfler fraction of the marking
    exact_goal, estimates : to record the error and Ieff of each step in the list estimates
    """
    P = _setup(stepper, goal, terminal_goal)     # read F, m, A, dj, dJT, etc. from the stepper
    P["q_plus"] = P["q"] + time_enrichment
    N = len(nodes) - 1
    assert len(primal) == N, f"{len(primal)} recorded slabs for {N} slabs"
    if estimator not in ("linear", "nonlinear"):
        raise ValueError(f'estimator must be "linear" or "nonlinear", not {estimator!r}')
    if estimator == "linear" and P["nonlinear"]:
        raise ValueError('F or the goal is nonlinear in u: use estimator="nonlinear"')
    if estimator == "nonlinear" and getattr(primal, "tape", None) is None:
        raise ValueError('estimator="nonlinear" reads z_h from the primal tape: '
                         'call solve_primal(stepper, nodes, annotate=True)')
    U = [{"stages": rec["stages"], "el": P["el"]} for rec in primal]
    U_in = [rec["u_in"] for rec in primal]                                # U_n^- in every slab
    stages = [rec["stages"] for rec in primal]

    start = clock.perf_counter()
    # SOLVE. z_h: backward sweep over the tape of the user's primal (no new forward solve)
    if estimator == "nonlinear":
        J_h, Z_h = _adjoint_from_tape(P, primal.tape, primal.control, P["el"], nodes, stages, npoints)
    else:
        J_h = evaluate_goal(P, nodes, stages, npoints)
    # u+ and z+ from one taped dG(q+r) solve, so z+ is linearised at u+
    U_plus, Zp = solve_enriched(P, nodes, U_in[0], P["q_plus"], npoints)
    row = {"iteration": len(estimates) if estimates is not None else 0, "Nt": N,
           "dofs": P["V"].dim(), "J_h": J_h, "kmin": numpy.diff(nodes).min(),
           "estimator": estimator, "time_adjoint": clock.perf_counter() - start}
    # ESTIMATE: one indicator eta_n per slab, sum_n eta_n = eta
    if estimator == "linear":
        e_z = [_difference((Zp[n], True), interpolate_onto=P["el"]) for n in range(N)]
        eta_n = primal_residual(P, nodes, U, U_in, e_z, npoints).sum(axis=1)
    else:
        z_T = terminal_adjoint_state(P, stages[-1])
        e_z = [_difference((Zp[n], True), (Z_h[n], True)) for n in range(N)]
        e_u = [_difference((U_plus[n], False), (U[n], False)) for n in range(N)]
        rho_n = primal_residual(P, nodes, U, U_in, e_z, npoints).sum(axis=1)
        rho_star_n = adjoint_residual(P, nodes, U, Z_h, e_u, npoints, z_T).sum(axis=1)
        row["eta_rho"], row["eta_rho_star"] = 0.5 * float(rho_n.sum()), 0.5 * float(rho_star_n.sum())
        eta_n = 0.5 * rho_n + 0.5 * rho_star_n
    row["eta"], row["eta_n"] = float(eta_n.sum()), eta_n
    if exact_goal is not None:
        row["error"] = exact_goal - J_h
        row["Ieff"] = row["eta"] / row["error"] if row["error"] != 0 else numpy.nan
    marked = mark(eta_n, theta)                                           # MARK
    row["marked"] = len(marked)
    if estimates is not None:
        estimates.append(row)
    return refine_time(nodes, marked), row["eta"]                         # REFINE


def terminal_adjoint_state(P, U_last):
    """z(T): m(z(T), v) = J_T'(u_h(T))(v); zero without a terminal goal.
    Only for the jump of the adjoint residual at T."""
    V = P["V"]
    zT = Function(V, name="z_T")
    if P["dJT"] is not None:
        phi = _end_values(P["el"])
        UT = Function(V).assign(sum(float(c) * s for c, s in zip(phi, U_last)))
        solve(replace(P["m"], {P["u"]: TrialFunction(V)}) == replace(P["dJT"], {P["u"]: UT}),
              zT, bcs=P["bcs"], solver_parameters=LU)
    return zT


# ----------------------------------------------------------------------------------------
# Adjoints from pyadjoint tapes
# ----------------------------------------------------------------------------------------
def _goal(P, el, nodes, stages, npoints):
    """J(U) = int_0^T j(U(t), t) dt + J_T(U(T)) for dG stages with time basis el.
    Returned unconverted (an AdjFloat while annotating), so it can stay on a pyadjoint tape."""
    s, w = _gauss(npoints)
    phi = numpy.asarray(el.tabulate(0, [(x,) for x in s])[(0,)])
    J = 0.0
    if P["goal"] is not None:
        for n, Un in enumerate(stages):
            k = nodes[n + 1] - nodes[n]
            # ONE form (one assemble, one tape block) per slab.
            J += assemble(sum(Constant(k * w[jj]) * replace(P["goal"], {
                P["u"]: sum(float(a) * x for a, x in zip(phi[:, jj], Un)),
                P["t"]: Constant(nodes[n] + k * s[jj])}) for jj in range(len(s))))
    if P["terminal_goal"] is not None:
        U_T = sum(float(a) * x for a, x in zip(_end_values(el), stages[-1]))
        J += assemble(replace(P["terminal_goal"], {P["u"]: U_T}))
    return J


def _reverse_in_time(el, stages):
    """Coefficients of the same slab polynomial in the reverse-time basis s -> 1 - s
    (adjoint records are read with reverse=True by the residuals)."""
    n = el.space_dimension()
    x = numpy.linspace(0.1, 0.9, n) if n > 1 else numpy.array([0.5])
    forward = numpy.asarray(el.tabulate(0, [(xi,) for xi in x])[(0,)])        # phi_i(x_p)
    backward = numpy.asarray(el.tabulate(0, [(1 - xi,) for xi in x])[(0,)])  # phi_k(1 - x_p)
    R = numpy.linalg.solve(backward.T, forward.T)      # sum_k R[k, i] phi_k(1 - s) = phi_i(s)
    out = []
    for k in range(n):
        f = Function(stages[0].function_space())
        f.assign(sum(float(R[k, i]) * stages[i] for i in range(n)))
        out.append(f)
    return out


def _adjoint_from_tape(P, tape, control, el, nodes, stages, npoints):
    """Tape J(U) after the taped primal, run the adjoint sweep, return (J, z per slab).

    ReducedFunctional(J, control).derivative() runs the adjoint backwards over the tape.
    Every slab solve is a NonlinearVariationalSolveBlock, and its .adj_sol is the discrete
    adjoint of that slab; Irksome's dG uses the same time basis for trial and test
    functions, so its stage coefficients are the dG adjoint z on the slab.
    """
    with _Taping(tape):
        J = _goal(P, el, nodes, stages, npoints)
    ReducedFunctional(J, control, tape=tape).derivative()
    solves = [b for b in tape.get_blocks() if isinstance(b, NonlinearVariationalSolveBlock)]
    assert len(solves) == len(nodes) - 1, f"{len(solves)} solves on the tape for {len(nodes) - 1} slabs"
    Z = [{"stages": _reverse_in_time(el, b.adj_sol.subfunctions), "el": el} for b in solves]
    return float(J), Z


def solve_enriched(P, nodes, u_init, degree, npoints=12):
    """u+ (forward) and z+ (backward over the same tape) in dG(degree), degree = q + 2."""
    V = P["V"]
    R = FunctionSpace(V.mesh(), "R", 0)        # R-space t, dt: recorded per slab on the tape
    tp, dtp = Function(R).assign(nodes[0]), Function(R).assign(nodes[1] - nodes[0])
    w = Function(V).assign(u_init)
    F = replace(P["F"], {P["u"]: w, P["t"]: tp})
    bcs = [DirichletBC(V, replace(bc.function_arg, {P["t"]: tp})
                       if isinstance(bc.function_arg, ufl.core.expr.Expr) else bc.function_arg,
                       bc.sub_domain) for bc in P["primal_bcs"]]
    stepper = TimeStepper(F, DiscontinuousGalerkinScheme(degree, quadrature_degree=2 * degree + 6),
                          tp, dtp, w, bcs=bcs, solver_parameters=LU)
    tape = Tape()
    with _Taping(tape):
        control = Control(w)
        stages = []
        for n in range(len(nodes) - 1):
            tp.assign(nodes[n])
            dtp.assign(nodes[n + 1] - nodes[n])
            stepper.advance()
            stages.append([s.copy(deepcopy=True) for s in stepper.stages.subfunctions])
    _, Z = _adjoint_from_tape(P, tape, control, stepper.el, nodes, stages, npoints)
    U_plus = [{"stages": st, "el": stepper.el} for st in stages]
    return U_plus, Z


def _tabulate(rec, s, reverse=False):
    """Time basis of a slab record at the points s of the forward reference slab [0, 1].
    Adjoint records are stored in reverse time: s -> 1 - s."""
    points = [(1.0 - x,) if reverse else (x,) for x in numpy.atleast_1d(s)]
    return numpy.asarray(rec["el"].tabulate(0, points)[(0,)])


def _difference(first, second=None, interpolate_onto=None):
    """The DWR weight on one slab, as (spatial functions, their time coefficients at s)."""
    rec, reverse = first
    if second is not None:
        rec2, reverse2 = second
        return (rec["stages"] + rec2["stages"],
                lambda s: numpy.vstack([_tabulate(rec, s, reverse), -_tabulate(rec2, s, reverse2)]))
    el = interpolate_onto
    time_nodes = [next(iter(node.get_point_dict()))[0] for node in el.dual.nodes]
    at_nodes = _tabulate(rec, time_nodes, reverse)
    low = {"el": el}
    return (rec["stages"], lambda s: _tabulate(rec, s, reverse) - at_nodes @ _tabulate(low, s))


def adjoint_residual(P, nodes, U, Z, e_u, npoints, z_T):
    """Cell-slab values of rho*(u_h, z_h)(e_u)."""
    V = P["V"]
    cell = TestFunction(FunctionSpace(V.mesh(), "DG", 0))       # one value per cell K
    Us, Zs, dZs, Phi, Jump = (Function(V) for _ in range(5))
    ts = Constant(0.0)
    volume = replace(P["m"], {P["u"]: Phi * cell, P["v"]: dZs}) - \
        replace(P["A"], {P["v"]: Phi * cell, P["z"]: Zs, P["u"]: Us, P["t"]: ts})
    if P["dj"] is not None:
        volume += replace(P["dj"], {P["v"]: Phi * cell, P["u"]: Us, P["t"]: ts})
    jump = replace(P["m"], {P["u"]: Phi * cell, P["v"]: Jump})
    s, w = _gauss(npoints)                       # Gauss points and weights on [0, 1]

    def combine(coefficients, functions):
        return sum(float(a) * x for a, x in zip(coefficients, functions))

    N = len(U)
    rho = []
    for n in range(N):
        k = nodes[n + 1] - nodes[n]
        functions, coefficients = e_u[n]
        e, e1 = coefficients(s), coefficients(1.0)[:, 0]
        phiU = _tabulate(U[n], s)
        tabZ = Z[n]["el"].tabulate(1, [(1.0 - x,) for x in s])   # z_h is stored in reverse time
        zeta, dzeta = numpy.asarray(tabZ[(0,)]), -numpy.asarray(tabZ[(1,)]) / k
        values = 0.0
        for j in range(len(s)):
            Us.assign(combine(phiU[:, j], U[n]["stages"]))
            Zs.assign(combine(zeta[:, j], Z[n]["stages"]))
            dZs.assign(combine(dzeta[:, j], Z[n]["stages"]))
            Phi.assign(combine(e[:, j], functions))
            ts.assign(nodes[n] + k * s[j])
            values = values + k * w[j] * assemble(volume).dat.data_ro
        Phi.assign(combine(e1, functions))                       # phi(t_n^-)
        z_next = z_T if n == N - 1 else combine(_tabulate(Z[n + 1], 0.0, True)[:, 0], Z[n + 1]["stages"])
        Jump.assign(z_next - combine(_tabulate(Z[n], 1.0, True)[:, 0], Z[n]["stages"]))
        rho.append(values + assemble(jump).dat.data_ro)
    return numpy.array(rho)


def _gauss(npoints):
    # Gauss-Legendre, [-1, 1] -> [0, 1]
    x, w = numpy.polynomial.legendre.leggauss(npoints)
    return 0.5 * (x + 1.0), 0.5 * w


def primal_residual(P, nodes, U, U_in, e_z, npoints):
    """Cell-slab values of rho(u_h)(e_z):
       rho_{K,n}(phi) = - int_{I_n} [ m(du_h/dt, phi) + F(u_h, phi; t) ]_K dt
                        - m_K(u_h(t_{n-1}^+) - u_h(t_{n-1}^-), phi(t_{n-1}^+))."""
    V = P["V"]
    cell = TestFunction(FunctionSpace(V.mesh(), "DG", 0))       # one value per cell K
    Us, dUs, Ws, Jump = Function(V), Function(V), Function(V), Function(V)
    ts = Constant(0.0)
    volume = replace(P["m"], {P["u"]: dUs, P["v"]: Ws * cell}) + \
        replace(P["F_x"], {P["u"]: Us, P["v"]: Ws * cell, P["t"]: ts})
    jump = replace(P["m"], {P["u"]: Jump, P["v"]: Ws * cell})
    s, w = _gauss(npoints)
    tab = P["el"].tabulate(1, [(x,) for x in s])
    phi, dphi = numpy.asarray(tab[(0,)]), numpy.asarray(tab[(1,)])
    phi0 = numpy.asarray(P["el"].tabulate(0, [(0.0,)])[(0,)])[:, 0]
    eta = []
    for n in range(len(U)):
        k = nodes[n + 1] - nodes[n]
        Un = U[n]["stages"]
        functions, coefficients = e_z[n]
        e, e0 = coefficients(s), coefficients(0.0)[:, 0]
        values = 0.0
        for j in range(len(s)):
            Us.assign(sum(float(a) * x for a, x in zip(phi[:, j], Un)))
            dUs.assign(sum(float(a) / k * x for a, x in zip(dphi[:, j], Un)))
            Ws.assign(sum(float(a) * x for a, x in zip(e[:, j], functions)))
            ts.assign(nodes[n] + k * s[j])
            values = values - k * w[j] * assemble(volume).dat.data_ro
        Jump.assign(sum(float(a) * x for a, x in zip(phi0, Un)) - U_in[n])
        Ws.assign(sum(float(a) * x for a, x in zip(e0, functions)))
        eta.append(values - assemble(jump).dat.data_ro)
    return numpy.array(eta)


def evaluate_goal(P, nodes, U, npoints):
    """J(U) = int_0^T j(U(t), t) dt + J_T(U(T)), Gauss in time on every slab."""
    return float(_goal(P, P["el"], nodes, U, npoints))


def mark(eta_n, theta):
    """Doerfler: the slabs with the largest |eta_n| until they carry theta * sum_n |eta_n|."""
    values = numpy.abs(eta_n)
    order = numpy.argsort(-values)
    count = int(numpy.searchsorted(numpy.cumsum(values[order]), theta * values.sum()) + 1)
    return set(order[:count].tolist())


def refine_time(nodes, marked):
    """Bisect the marked slabs."""
    new = [nodes[0]]
    for n in range(len(nodes) - 1):
        if n in marked:
            new.append(0.5 * (nodes[n] + nodes[n + 1]))
        new.append(nodes[n + 1])
    return numpy.array(new)


# ----------------------------------------------------------------------------------------
# Reference value and output
# ----------------------------------------------------------------------------------------
def reference_goal(problem, mesh, T, t, dt, nsteps=256, order=2, npoints=12):
    """J_ref - J_h measures the time error only."""
    F, u, bcs, goal = problem(mesh)[:4]
    t.assign(0.0)
    dt.assign(T / nsteps)
    stepper = TimeStepper(F, DiscontinuousGalerkinScheme(order, quadrature_degree=2 * order + 6),
                          t, dt, u, bcs=bcs, solver_parameters=LU)
    s, w = _gauss(npoints)
    phi = numpy.asarray(stepper.el.tabulate(0, [(x,) for x in s])[(0,)])
    Us, ts = Function(u.function_space()), Constant(0.0)
    j = replace(goal, {u: Us, t: ts})
    value = 0.0
    for n in range(nsteps):
        t0 = float(t)
        stepper.advance()
        for jj in range(len(s)):
            Us.assign(sum(float(a) * x for a, x in zip(phi[:, jj], stepper.stages.subfunctions)))
            ts.assign(t0 + float(dt) * s[jj])
            value += float(dt) * w[jj] * assemble(j)
        t.assign(t0 + float(dt))
    return value


def print_estimates(estimates):
    keys = [("iteration", "{:>3d}"), ("Nt", "{:>4d}"), ("kmin", "{:>9.2e}"), ("J_h", "{:>14.8e}"),
            ("error", "{:>10.3e}"), ("eta", "{:>10.3e}"), ("Ieff", "{:>6.3f}"),
            ("gap", "{:>8.1e}"), ("eta_rho", "{:>10.3e}"), ("eta_rho_star", "{:>12.3e}"),
            ("time_adjoint", "{:>7.2f}"), ("marked", "{:>4d}")]
    keys = [(k, f) for k, f in keys if any(k in row for row in estimates)]
    print("  ".join(f"{k:>{len(f.format(0) if 'd' in f else f.format(0.0))}}" for k, f in keys))
    for row in estimates:
        print("  ".join(f.format(row[k]) for k, f in keys))
