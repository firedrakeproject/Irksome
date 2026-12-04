from collections.abc import Callable
from contextlib import nullcontext

import numpy
from scipy.linalg import solve_sylvester
from ufl import Form, lhs, zero
from ufl.core.expr import Expr
from ufl.algorithms import expand_derivatives

from firedrake import (
    Constant, Function, PCBase, as_vector, assemble, derivative, dmhooks,
    replace
)
from firedrake.dmhooks import get_appctx
from firedrake.formmanipulation import split_form
from firedrake.functionspaceimpl import WithGeometry
from firedrake.petsc import PETSc

from .dirk_stepper import single_stage_form
from .labeling import as_form
from .stage_derivative import StageDerivativeTimeStepper
from .stage_value import StageValueTimeStepper, to_coefficients
from .tools import extract_timedep_arguments, fields_to_components

# This module preconditions the stage system of a fully implicit Runge-Kutta
# method by the solution of a Sylvester equation. The method is described in
# the manual page docs/source/sylvester.rst. In short: with a single Jacobian
# Jbar for all the stages, the stage Jacobian is I x M + dt A x Jbar. After
# premultiplication by (dt A1)^{-1} x I, where A1 is the first factor of the
# splitting of the stepper, the stage system is the Sylvester equation
# K X + M X S^T = B, where X is the n x s matrix whose columns are the stage
# unknowns, S = (dt A)^{-1} - sigma I and K = Jbar + sigma M. The equation is
# solved with the extended Krylov subspace method, which needs only solves
# with K (a backward Euler matrix) and with M.


def _get_stages(x: PETSc.Vec, vecs: list) -> None:
    """Copy the stage blocks of a stage vector into single-stage vectors.

    The local part of a stage vector is the local part of stage 0, followed
    by the local part of stage 1, and so on.

    :arg x: the stage vector.
    :arg vecs: one single-stage vector per stage, overwritten.
    """
    n = vecs[0].getLocalSize()
    arr = x.getArray(readonly=True)
    for i, v in enumerate(vecs):
        v.array[:] = arr[i * n:(i + 1) * n]


def _set_stages(vecs: list, x: PETSc.Vec) -> None:
    """Copy single-stage vectors into the stage blocks of a stage vector.

    This is the inverse of :func:`_get_stages`.

    :arg vecs: one single-stage vector per stage.
    :arg x: the stage vector, overwritten.
    """
    n = vecs[0].getLocalSize()
    with x as arr:
        for i, v in enumerate(vecs):
            arr[i * n:(i + 1) * n] = v.array_r


class _OrthonormalBasis:
    """A list of orthonormal PETSc vectors that grows one vector at a time."""

    def __init__(self):
        self.vectors = []

    def __len__(self) -> int:
        return len(self.vectors)

    def __getitem__(self, i):
        return self.vectors[i]

    def orthonormalize_and_append(self, w: PETSc.Vec) -> tuple[numpy.ndarray, float]:
        """Append to the basis the normalized component of a vector that is
        orthogonal to the basis.

        The orthogonal component is computed by classical Gram-Schmidt,
        applied twice, on a copy of ``w``. The vector ``w`` itself is not
        modified.

        :arg w: the vector to append.
        :returns: a tuple ``(coefficients, norm)``. ``coefficients`` are the
            coefficients of ``w`` in the basis before the new vector was
            appended, and ``norm`` is the norm of the orthogonal component,
            so that ``w`` is the sum of ``coefficients[j]`` times basis
            vector ``j`` plus ``norm`` times the new basis vector.
        """
        v = w.copy()
        coefficients = numpy.zeros(len(self.vectors))
        if self.vectors:
            for _ in range(2):
                h = numpy.asarray(v.mDot(self.vectors)).real
                v.maxpy(-h, self.vectors)
                coefficients += h
        norm = v.normalize()
        self.vectors.append(v)
        return coefficients, norm

    def orthonormalize_and_extend(self, vecs: list, H: numpy.ndarray,
                                  offset: int,
                                  L: numpy.ndarray | None = None) -> None:
        """Orthonormalize vectors against the basis, one at a time, and
        append them.

        The coefficients of ``vecs[j]`` in the basis, followed by the norm of
        its orthogonal component, are stored in column ``offset + j`` of
        ``H``.

        :arg vecs: the vectors to append. They are not modified.
        :arg H: the array that receives the coefficients.
        :arg offset: the column of ``H`` that corresponds to ``vecs[0]``.
        :arg L: if given, the entry ``(offset + j, offset + j)`` of ``L`` is
            set to one for each ``j``. The extended Krylov method stores the
            projection of M^{-1} K as H L^{-1}, and this records that the
            appended vectors are images under the operator of the columns
            that ``H`` describes.
        """
        for j, w in enumerate(vecs):
            coefficients, norm = self.orthonormalize_and_append(w)
            k = len(coefficients)
            H[:k, offset + j] = coefficients
            H[k, offset + j] = norm
            if L is not None:
                L[offset + j, offset + j] = 1

    def linear_combination(self, coefficients: numpy.ndarray,
                           result: PETSc.Vec) -> PETSc.Vec:
        """Compute a linear combination of the first basis vectors.

        :arg coefficients: the coefficients of the first
            ``len(coefficients)`` basis vectors.
        :arg result: the vector in which the combination is stored.
        :returns: ``result``.
        """
        result.zeroEntries()
        result.maxpy(coefficients, self.vectors[:len(coefficients)])
        return result


def _thin_svd(vecs: list) -> tuple:
    """Compute the thin singular value decomposition of the matrix whose
    columns are the given vectors.

    The decomposition is ``X = (Q U) diag(sv) Wt``, where the columns of Q
    are an orthonormal basis of the range of X.

    :arg vecs: the columns of X.
    :returns: the tuple ``(Q, U, sv, Wt)``: Q is an :class:`_OrthonormalBasis`,
        and ``U``, ``sv`` and ``Wt`` are arrays. The singular values ``sv``
        are in decreasing order.
    """
    p = len(vecs)
    basis = _OrthonormalBasis()
    G = numpy.zeros((p, p))
    basis.orthonormalize_and_extend(vecs, G, 0)
    U, sv, Wt = numpy.linalg.svd(G)
    return basis, U, sv, Wt


def _numerical_rank(sv: numpy.ndarray, tol: float) -> int:
    """Return the number of singular values larger than ``tol`` times the
    largest one."""
    return int(numpy.count_nonzero(sv > tol * sv[0])) if sv[0] > 0 else 0


class SylvesterOperator:
    """The context of a PETSc Python matrix that applies the Sylvester
    operator.

    The operator maps the stage vector ``x`` to ``vec(K X + M X S^T)``,
    where ``X`` is the n x s matrix whose columns are the stage blocks of
    ``x``. The matrix gives :class:`SylvesterEKSP` the matrices K, M and S.

    For a differential-algebraic equation, the mass matrix is
    M = D M1 D. D is the diagonal matrix that multiplies the algebraic
    degrees of freedom of a single-stage vector by beta and leaves the other
    degrees of freedom unchanged. M1 is the matrix that is assembled and
    that the inner solver factors, so that a change of beta needs neither a
    new assembly nor a new set-up of the solver. Without algebraic degrees
    of freedom, D is the identity and M = M1.

    :arg K: the single-stage matrix K.
    :arg M1: the single-stage matrix M1.
    :arg S: the s x s array S.
    :arg dm: an optional single-stage DM. It is attached to the inner
        solvers of :class:`SylvesterEKSP`, together with the application
        contexts ``Kctx`` and ``Mctx``, so that DM-aware preconditioners such
        as geometric multigrid can be used for the solves with K and M1.
    :arg Kctx: the Firedrake application context of the solves with K.
    :arg Mctx: the Firedrake application context of the solves with M1.
    :arg algebraic_dofs: the local indices of the degrees of freedom of the
        algebraic fields, i.e. the fields whose rows and columns of the mass
        matrix are zero, or ``None`` if there are no algebraic fields.
    """

    def __init__(self, K: PETSc.Mat, M1: PETSc.Mat, S: numpy.ndarray,
                 dm: PETSc.DM | None = None, Kctx=None, Mctx=None,
                 algebraic_dofs: numpy.ndarray | None = None):
        self.K = K
        self.M1 = M1
        self.S = numpy.asarray(S, dtype=float)
        self.dm = dm
        self.Kctx = Kctx
        self.Mctx = Mctx
        s = self.S.shape[0]
        self._x = [K.createVecRight() for _ in range(s)]
        self._Kx = [K.createVecLeft() for _ in range(s)]
        self._Mx = [K.createVecLeft() for _ in range(s)]
        self._tmp = K.createVecRight()
        self.algebraic_dofs = algebraic_dofs
        self.beta = None
        self.D = self.Dinv = None
        if algebraic_dofs is not None:
            self.D = K.createVecRight()
            self.Dinv = K.createVecRight()
            self.set_beta(1.0)

    def set_beta(self, beta: float) -> None:
        """Set the scaling of the algebraic degrees of freedom in D.

        :arg beta: the new value of beta.
        """
        self.beta = beta
        for d, value in ((self.D, beta), (self.Dinv, 1 / beta)):
            d.set(1.0)
            with d as arr:
                arr[self.algebraic_dofs] = value

    def scale(self, v: PETSc.Vec, d: PETSc.Vec | None) -> None:
        """Multiply a vector pointwise by a diagonal.

        :arg v: the vector, overwritten.
        :arg d: the diagonal, ``D`` or ``Dinv``. If ``None`` (no algebraic
            degrees of freedom), ``v`` is not changed.
        """
        if d is not None:
            v.pointwiseMult(v, d)

    def scale_dense(self, X: PETSc.Mat, d: PETSc.Vec | None) -> None:
        """Multiply the rows of a dense matrix by a diagonal.

        :arg X: the dense matrix, overwritten.
        :arg d: the diagonal, ``D`` or ``Dinv``. If ``None``, ``X`` is not
            changed.
        """
        if d is not None:
            X.diagonalScale(L=d)

    def mult_M(self, v: PETSc.Vec, y: PETSc.Vec) -> None:
        """Compute y = M v = D M1 D v.

        :arg v: the input vector.
        :arg y: the output vector.
        """
        v.copy(self._tmp)
        self.scale(self._tmp, self.D)
        self.M1.mult(self._tmp, y)
        self.scale(y, self.D)

    def mult(self, mat: PETSc.Mat, x: PETSc.Vec, y: PETSc.Vec) -> None:
        """Compute y = vec(K X + M X S^T), the PETSc ``MatMult`` callback.

        :arg mat: the Python matrix.
        :arg x: the stage vector vec(X).
        :arg y: the stage vector that receives the result.
        """
        _get_stages(x, self._x)
        for xi, Kxi, Mxi in zip(self._x, self._Kx, self._Mx):
            self.K.mult(xi, Kxi)
            self.mult_M(xi, Mxi)
        for i, Kxi in enumerate(self._Kx):
            Kxi.maxpy(self.S[i], self._Mx)
        _set_stages(self._Kx, y)


def _vecs_to_matdense(vecs: list, X: PETSc.Mat) -> None:
    """Copy vectors into the columns of a dense matrix."""
    for j, v in enumerate(vecs):
        c = X.getDenseColumnVec(j, mode="w")
        v.copy(c)
        X.restoreDenseColumnVec(j, mode="w", V=c)


def _matdense_to_vecs(X: PETSc.Mat, vecs: list | None = None) -> list:
    """Copy the columns of a dense matrix into vectors.

    :arg X: the dense matrix.
    :arg vecs: the vectors that receive the columns. If ``None``, new
        vectors are created.
    :returns: the list of vectors.
    """
    ncols = X.getSize()[1]
    if vecs is None:
        vecs = [None] * ncols
    for j in range(ncols):
        c = X.getDenseColumnVec(j, mode="r")
        if vecs[j] is None:
            vecs[j] = c.copy()
        else:
            c.copy(vecs[j])
        X.restoreDenseColumnVec(j, mode="r", V=c)
    return vecs


def nonzero_blocks(form: Form) -> set[tuple[int, int]]:
    """Return the indices of the blocks of a bilinear form that are not zero.

    The derivatives in the form are applied before the form is split into
    blocks. :func:`split_form` restricts the arguments to each block before
    it applies the derivatives. UFL then does not always simplify a zero
    block to zero, even if the derivatives of the block are applied
    afterwards. The given form is not changed.

    :arg form: a bilinear form on a function space that can be mixed.
    :returns: the pairs ``(i, j)`` of test and trial field indices for which
        the block of the form is not empty. The index of a function space
        with one field is 0.
    """
    return {(i or 0, j or 0) for (i, j), f in split_form(expand_derivatives(form))
            if not f.empty()}


def algebraic_fields(V: WithGeometry, Mform: Form) -> list:
    """Return the fields of V that have no time derivative.

    These are the fields whose column of blocks of M is zero. The rows of M
    of these fields must also be zero, so that the stage system is a
    differential-algebraic equation in which the algebraic unknowns can be
    transformed.

    :arg V: the function space of the problem.
    :arg Mform: the mass form.
    :returns: the list of the indices of the algebraic fields.
    :raises NotImplementedError: if a row of M of an algebraic field is not
        zero.
    """
    blocks = nonzero_blocks(Mform)
    fields = range(len(V))
    alg = [j for j in fields if all((i, j) not in blocks for i in fields)]
    if any((j, i) in blocks for j in alg for i in fields):
        raise NotImplementedError(
            "IRKSylvesterPC needs the rows of the mass matrix of the fields"
            " without a time derivative to be zero")
    return alg


def algebraic_coupling(V: WithGeometry, Jform: Form, alg: list) -> Form:
    """Return the blocks of J that couple to the algebraic fields.

    The form is built by restricting the test function and the trial
    function to the algebraic fields, so that UFL drops the other terms.

    :arg V: the function space of the problem.
    :arg Jform: the Jacobian form.
    :arg alg: the indices of the algebraic fields.
    :returns: the form of the blocks ``(i, j)`` of J where ``i`` or ``j`` is
        an algebraic field.
    :raises NotImplementedError: if the algebraic-algebraic block of J is
        not zero.
    """
    if any(i in alg and j in alg for i, j in nonzero_blocks(Jform)):
        raise NotImplementedError(
            "IRKSylvesterPC needs the algebraic-algebraic block of"
            " the Jacobian to be zero")
    ncomp = sum(Vi.value_size for Vi in V)

    def restrict(w: Expr, fields: list) -> Expr:
        keep = fields_to_components(V, fields)
        return as_vector([w[k] if k in keep else 0 for k in range(ncomp)])

    test, trial = Jform.arguments()
    diff = [i for i in range(len(V)) if i not in alg]
    return (replace(Jform, {test: restrict(test, alg)})
            + replace(Jform, {test: restrict(test, diff),
                              trial: restrict(trial, alg)}))


def _stage_matmul(B: numpy.ndarray, x: PETSc.Vec,
                  dofs: numpy.ndarray | None = None) -> None:
    """Compute x <- (B x I) x, on the given local degrees of freedom of each
    stage only.

    :arg B: an s x s array.
    :arg x: the stage vector, overwritten.
    :arg dofs: the local indices of the degrees of freedom of one stage, or
        ``None`` for all of them.
    """
    with x as arr:
        a = arr.reshape(B.shape[0], -1)
        if dofs is None:
            a[:] = B @ a
        else:
            a[:, dofs] = B @ a[:, dofs]


class _InnerSolver:
    """The solves with one matrix (K or M1) of a :class:`SylvesterOperator`.

    The object owns a KSP with the options prefix ``<prefix of parent>name_``,
    which defaults to a sparse direct solver. If a DM is given, every set-up
    and every solve pushes the Firedrake application context ``appctx`` onto
    the DM, so that DM-aware preconditioners such as geometric multigrid can
    be used. The object is the owner of the DM hooks
    (:func:`firedrake.dmhooks.add_hooks`), as a Firedrake preconditioner is
    for its inner solver.

    :arg parent: the KSP that uses this solver.
    :arg mat: the matrix to solve with.
    :arg name: the name of the matrix in the options prefix.
    :arg dm: an optional DM for the preconditioner.
    :arg appctx: the Firedrake application context attached to ``dm``.
    """

    def __init__(self, parent: PETSc.KSP, mat: PETSc.Mat, name: str,
                 dm: PETSc.DM | None = None, appctx=None):
        self.dm = dm
        self.appctx = appctx
        ksp = PETSc.KSP().create(comm=parent.comm)
        ksp.setOperators(mat, mat)
        ksp.setOptionsPrefix((parent.getOptionsPrefix() or "") + name + "_")
        ksp.setType(PETSc.KSP.Type.PREONLY)
        ksp.getPC().setType(PETSc.PC.Type.LU)
        if PETSc.Sys.hasExternalPackage("mumps"):
            ksp.getPC().setFactorSolverType("mumps")
        if dm is not None:
            ksp.setDM(dm)
            # The operator is set above; the DM is only used by the PC.
            ksp.setDMActive(PETSc.KSP.DMActive.ALL, False)
        ksp.incrementTabLevel(1, parent=parent)
        self.ksp = ksp

    def _hooks(self, save: bool = True):
        if self.dm is None:
            return nullcontext()
        return dmhooks.add_hooks(self.dm, self, appctx=self.appctx, save=save)

    def setUp(self) -> None:
        """Configure the KSP from the options database and set it up."""
        # On first use the hooks are only pushed, not saved; see
        # firedrake.dmhooks.add_hooks.
        with self._hooks(save=False):
            self.ksp.setFromOptions()
        with self._hooks():
            self.ksp.setUp()

    def solve(self, b: PETSc.Vec, x: PETSc.Vec) -> None:
        """Solve with the matrix for one right-hand side."""
        with self._hooks():
            self.ksp.solve(b, x)

    def matSolve(self, B: PETSc.Mat, X: PETSc.Mat) -> None:
        """Solve with the matrix for the columns of a dense matrix."""
        with self._hooks():
            self.ksp.matSolve(B, X)

    def view(self, viewer: PETSc.Viewer) -> None:
        self.ksp.view(viewer)

    def destroy(self) -> None:
        self.ksp.destroy()


class SylvesterEKSP:
    """A PETSc Python KSP that solves the Sylvester equation
    K X + M X S^T = B with the extended Krylov subspace method.

    The operator of the KSP must be a Python matrix whose context is a
    :class:`SylvesterOperator`. Each iteration needs one block solve with K
    and one with M, and the whole basis is kept, so that ``ksp_max_it`` also
    bounds the memory. The initial guess is zero. The residual passed to the
    convergence test is the residual of the Sylvester equation, relative per
    column of M^{-1} B. The method, its convergence test and its options
    (``ksp_eksp_fuse``, ``ksp_eksp_adaptive_tol``, ``K_*`` and ``M_*``) are
    described in the manual page :doc:`/sylvester`.

    A convergence test set with :meth:`petsc4py.PETSc.KSP.setConvergenceTest`
    replaces the default one, and can get the current iterate with
    :meth:`petsc4py.PETSc.KSP.buildSolution`.
    """

    # The largest relative tolerance of the solves with K when the
    # tolerance is adapted to the residual.
    max_K_rtol = 0.1
    # Singular values of M^{-1} B below this times the largest one are at
    # the level of round-off, and are dropped.
    rank_tol = 1e3 * numpy.finfo(float).eps

    def __init__(self):
        # Options, which can be set before setUp.
        self.fuse = False
        self.adaptive_tol = True
        # The number of columns of the blocks in the last solve, i.e. the
        # numerical rank of M^{-1} B.
        self.block_size = None
        self.K_solver = None
        self.M_solver = None

    def setFromOptions(self, ksp: PETSc.KSP) -> None:
        opts = PETSc.Options(ksp.getOptionsPrefix() or "")
        self.fuse = opts.getBool("ksp_eksp_fuse", self.fuse)
        self.adaptive_tol = opts.getBool("ksp_eksp_adaptive_tol",
                                         self.adaptive_tol)

    def setUp(self, ksp: PETSc.KSP) -> None:
        op = ksp.getOperators()[0].getPythonContext()
        self.op = op
        self.K_solver = _InnerSolver(ksp, op.K, "K", dm=op.dm, appctx=op.Kctx)
        self.M_solver = _InnerSolver(ksp, op.M1, "M", dm=op.dm, appctx=op.Mctx)
        self.K_solver.setUp()
        self.M_solver.setUp()
        s = op.S.shape[0]
        # The stage blocks of M^{-1} B, work vectors, and the images under
        # M^{-1} K or K^{-1} M of the last block of the basis when the
        # solves are applied one vector at a time.
        self._MinvB = [op.K.createVecRight() for _ in range(s)]
        self._work = [op.K.createVecRight() for _ in range(s)]
        self._images = [op.K.createVecRight() for _ in range(s)]
        self._work_left = op.K.createVecLeft()
        # Dense work matrices of the fused solves, by number of columns.
        self._dense = {}
        if ksp.getConvergenceTest() is None:
            ksp.setConvergenceTest(self._converged)

    def _converged(self, ksp: PETSc.KSP, its: int, rnorm: float):
        """The default convergence test, on the residual of the Sylvester
        equation."""
        if self._rnorm_abs < ksp.atol:
            return PETSc.KSP.ConvergedReason.CONVERGED_ATOL
        if rnorm < ksp.rtol:
            return PETSc.KSP.ConvergedReason.CONVERGED_RTOL
        if rnorm > ksp.divtol:
            return PETSc.KSP.ConvergedReason.DIVERGED_DTOL
        return PETSc.KSP.ConvergedReason.CONVERGED_ITERATING

    # The operators that generate the extended Krylov subspace, applied to
    # one vector.

    def _apply_Minv_K(self, v: PETSc.Vec, y: PETSc.Vec) -> None:
        """Compute y = M^{-1} K v."""
        op, w = self.op, self._work_left
        op.K.mult(v, w)
        op.scale(w, op.Dinv)
        self.M_solver.solve(w, y)
        op.scale(y, op.Dinv)

    def _apply_Kinv_M(self, v: PETSc.Vec, y: PETSc.Vec) -> None:
        """Compute y = K^{-1} M v."""
        self.op.mult_M(v, self._work_left)
        self.K_solver.solve(self._work_left, y)

    # The same operators applied to a block of vectors at once, with
    # KSP.matSolve (option ksp_eksp_fuse).

    def _dense_work(self, nb: int) -> dict:
        """Return the dense work matrices with ``nb`` columns."""
        work = self._dense.get(nb)
        if work is None:
            K = self.op.K
            (nloc, n), _ = K.getSizes()

            def dense():
                X = PETSc.Mat().createDense(
                    size=((nloc, n), (PETSc.DECIDE, nb)), comm=K.comm)
                X.setUp()
                X.assemble()
                return X

            work = {"in": dense(), "out": dense(), "K": None, "M": None}
            self._dense[nb] = work
        return work

    def _block_Minv_K(self, vecs: list) -> list:
        """Return ``[M^{-1} K v for v in vecs]``, computed with one block
        solve."""
        op, work = self.op, self._dense_work(len(vecs))
        _vecs_to_matdense(vecs, work["in"])
        work["K"] = op.K.matMult(work["in"], result=work["K"])
        op.scale_dense(work["K"], op.Dinv)
        self.M_solver.matSolve(work["K"], work["out"])
        op.scale_dense(work["out"], op.Dinv)
        return _matdense_to_vecs(work["out"])

    def _block_Kinv_M(self, vecs: list) -> list:
        """Return ``[K^{-1} M v for v in vecs]``, computed with one block
        solve."""
        op, work = self.op, self._dense_work(len(vecs))
        _vecs_to_matdense(vecs, work["in"])
        op.scale_dense(work["in"], op.D)
        work["M"] = op.M1.matMult(work["in"], result=work["M"])
        op.scale_dense(work["M"], op.D)
        self.K_solver.matSolve(work["M"], work["out"])
        return _matdense_to_vecs(work["out"])

    def _block_Minv(self, vecs: list, out: list) -> None:
        """Compute ``out[i] = M^{-1} vecs[i]`` with one block solve."""
        op, work = self.op, self._dense_work(len(vecs))
        _vecs_to_matdense(vecs, work["in"])
        op.scale_dense(work["in"], op.Dinv)
        self.M_solver.matSolve(work["in"], work["out"])
        op.scale_dense(work["out"], op.Dinv)
        _matdense_to_vecs(work["out"], out)

    def _apply_to_vecs(self, apply, apply_block, vecs: list) -> list:
        """Apply an operator to each vector of a list.

        :arg apply: the operator applied to one vector, ``apply(v, y)``.
        :arg apply_block: the operator applied to a list of vectors at once,
            which is used if the solves are fused.
        :arg vecs: the vectors.
        :returns: the list of results, one for each vector.
        """
        if self.fuse:
            return apply_block(vecs)
        images = self._images[:len(vecs)]
        for v, y in zip(vecs, images):
            y.zeroEntries()
            apply(v, y)
        return images

    # The steps of the solve

    def _compute_MinvB(self, b: PETSc.Vec) -> None:
        """Compute the stage blocks of M^{-1} B into ``self._MinvB``."""
        op = self.op
        _get_stages(b, self._work)
        if self.fuse:
            self._block_Minv(self._work, self._MinvB)
            return
        for wi, yi in zip(self._work, self._MinvB):
            op.scale(wi, op.Dinv)
            self.M_solver.solve(wi, yi)
            op.scale(yi, op.Dinv)

    def _start_basis(self, max_it: int) -> int:
        """Start the basis with the range of M^{-1} B.

        Singular values at the level of round-off are dropped, because each
        column of the block costs one solve with K and one with M per
        iteration.

        :arg max_it: the maximum number of iterations, which sets the size
            of the projected matrices.
        :returns: the block size nb, the numerical rank of M^{-1} B.
        """
        p = len(self._MinvB)
        rhs_basis, U, sv, Wt = _thin_svd(self._MinvB)
        nb = _numerical_rank(sv, self.rank_tol)
        if nb == 0:
            return 0
        # The orthonormal basis Q of the extended Krylov subspace, and the
        # projected quantities: Q^T M^{-1} K Q = H L^{-1} and c = Q^T M^{-1} B.
        m = max_it + 1
        self.H = numpy.zeros((nb * (2 * m + 1), nb * 2 * m))
        self.L = numpy.zeros((nb * (2 * m + 1), nb * 2 * m))
        self.c = numpy.zeros((nb * (2 * m + 1), p))
        self.c[:nb] = sv[:nb, None] * Wt[:nb]
        self.basis = _OrthonormalBasis()
        for j in range(nb):
            self.basis.orthonormalize_and_append(
                rhs_basis.linear_combination(U[:, j], self.op.K.createVecRight()))
        return nb

    def _extend_with_Kinv_M(self, nb: int, offset: int) -> None:
        """Append K^{-1} M times the last block of the basis to the basis."""
        images = self._apply_to_vecs(self._apply_Kinv_M, self._block_Kinv_M,
                                     self.basis[-nb:])
        self.basis.orthonormalize_and_extend(images, self.L, offset, L=self.H)

    def _extend_with_Minv_K(self, nb: int, offset: int) -> None:
        """Append M^{-1} K times the last block of the basis to the basis."""
        images = self._apply_to_vecs(self._apply_Minv_K, self._block_Minv_K,
                                     self.basis[-nb:])
        self.basis.orthonormalize_and_extend(images, self.H, offset, L=self.L)

    def _solve_projected(self, nb: int, nvec: int) -> numpy.ndarray:
        """Solve the projected equation T Y + Y S^T = c on the first basis
        vectors, with T = Q^T M^{-1} K Q.

        T, S and c are small dense matrices computed from inner products of
        distributed vectors, so every rank has the same copy and solves the
        same projected equation.

        :arg nb: the block size.
        :arg nvec: the number of basis vectors to use.
        :returns: the norms of the columns of the residual, relative to the
            norms of the columns of c.
        """
        H, L, c = self.H, self.L, self.c
        T = numpy.linalg.solve(L[:nvec, :nvec].T, H[:nvec + nb, :nvec].T).T
        self.Y = solve_sylvester(T[:nvec, :nvec], self.op.S.T, c[:nvec])
        r = T[nvec:nvec + nb, :nvec] @ self.Y
        cnorm = numpy.linalg.norm(c[:nb], axis=0)
        cnorm[cnorm == 0] = numpy.linalg.norm(c[:nb])
        eps = numpy.finfo(float).eps
        rnorms = numpy.linalg.norm(r, axis=0) / (cnorm * (1 + 2 * eps))
        self._rnorm_abs = numpy.linalg.norm(r)
        return rnorms

    def _check_convergence(self, ksp: PETSc.KSP, rnorm: float) -> bool:
        """Count an iteration, call the monitors and the convergence test,
        and return whether the solve stops."""
        ksp.its += 1
        ksp.norm = rnorm
        ksp.logConvergenceHistory(rnorm)
        ksp.monitor(ksp.its - 1, rnorm)
        reason = ksp.callConvergenceTest(ksp.its, rnorm)
        if reason == PETSc.KSP.ConvergedReason.CONVERGED_ITERATING and ksp.its >= ksp.max_it:
            reason = PETSc.KSP.ConvergedReason.DIVERGED_MAX_IT
        ksp.setConvergedReason(reason)
        return reason != PETSc.KSP.ConvergedReason.CONVERGED_ITERATING

    def solve(self, ksp: PETSc.KSP, b: PETSc.Vec, x: PETSc.Vec) -> None:
        ksp.its = 0
        ksp.setConvergedReason(PETSc.KSP.ConvergedReason.CONVERGED_ITERATING)
        self._compute_MinvB(b)
        nb = self._start_basis(ksp.max_it)
        self.block_size = nb
        if nb == 0:
            x.zeroEntries()
            ksp.norm = 0.0
            ksp.setConvergedReason(PETSc.KSP.ConvergedReason.CONVERGED_ATOL)
            return

        rtol_K = self.K_solver.ksp.rtol
        self._extend_with_Kinv_M(nb, 0)
        for i in range(ksp.max_it):
            # The K^{-1} M block that pairs with this one is only built if
            # the solve goes on.
            self._extend_with_Minv_K(nb, (2 * i + 1) * nb)
            rnorms = self._solve_projected(nb, (2 * i + 2) * nb)
            if self._check_convergence(ksp, numpy.linalg.norm(rnorms)):
                break
            self._extend_with_Kinv_M(nb, (2 * i + 2) * nb)
            if self.adaptive_tol:
                # Inexact Krylov: later basis vectors need less accuracy.
                self.K_solver.ksp.setTolerances(rtol=max(
                    rtol_K, min(rtol_K / numpy.max(rnorms), self.max_K_rtol)))
        if self.adaptive_tol:
            self.K_solver.ksp.setTolerances(rtol=rtol_K)
        self.buildSolution(ksp, x)

    def buildSolution(self, ksp: PETSc.KSP, x: PETSc.Vec) -> None:
        """Compute the current iterate vec(Q Y) into ``x``."""
        for i, xi in enumerate(self._work):
            self.basis.linear_combination(self.Y[:, i], xi)
        _set_stages(self._work, x)

    def view(self, ksp: PETSc.KSP, viewer: PETSc.Viewer | None = None) -> None:
        if viewer is None or viewer.type != PETSc.Viewer.Type.ASCII:
            return
        viewer.printfASCII("Extended Krylov subspace method for the Sylvester"
                           " equation K X + M X S^T = B\n")
        if self.block_size is not None:
            viewer.printfASCII(f"Block size of the last solve: {self.block_size}\n")
        if self.fuse:
            viewer.printfASCII("Solves with K and M applied to blocks\n")
        for name, inner in (("K", self.K_solver), ("M", self.M_solver)):
            if inner is None:
                continue
            viewer.printfASCII(f"KSP for the solves with {name}:\n")
            viewer.pushASCIITab()
            inner.view(viewer)
            viewer.popASCIITab()

    def destroy(self, ksp: PETSc.KSP) -> None:
        for inner in (self.K_solver, self.M_solver):
            if inner is not None:
                inner.destroy()


class _StageResidualTest:
    """A convergence test of the Sylvester solve on the residual of the stage
    system.

    The test keeps the iterate with the smallest residual, and stops when the
    residual has not decreased for ``stagnation_its`` iterations.

    :arg to_stage_unknowns: the function that converts, in place, a
        solution of the Sylvester equation to a correction of the stage
        unknowns.
    :arg x: a stage vector, used as a template for the work vectors.
    :arg stagnation_its: the number of iterations without a decrease of the
        residual after which the solve stops.
    """

    def __init__(self, to_stage_unknowns: Callable[[PETSc.Vec], None],
                 x: PETSc.Vec, stagnation_its: int):
        self.to_stage_unknowns = to_stage_unknowns
        self.stagnation_its = stagnation_its
        self._iterate = x.duplicate()
        self._correction = x.duplicate()
        self._residual = x.duplicate()
        self.best = x.duplicate()
        self.jacobian = None
        self.rhs = None
        self.rhs_norm = 1.0
        self.best_rnorm = numpy.inf
        self.best_its = 0

    def reset(self, jacobian: PETSc.Mat, rhs: PETSc.Vec) -> None:
        """Start the test for a new stage system.

        :arg jacobian: the matrix of the stage system.
        :arg rhs: the right-hand side of the stage system.
        """
        self.jacobian = jacobian
        self.rhs = rhs
        self.rhs_norm = rhs.norm() or 1.0
        self.best_rnorm = numpy.inf
        self.best_its = 0

    def residual(self, x: PETSc.Vec) -> tuple[float, float]:
        """Return the relative and the absolute residual of the stage system
        for a solution of the Sylvester equation.

        :arg x: the solution of the Sylvester equation. It is not modified.
        """
        dz, r = self._correction, self._residual
        x.copy(dz)
        self.to_stage_unknowns(dz)
        self.jacobian.mult(dz, r)
        r.aypx(-1.0, self.rhs)
        rabs = r.norm()
        return rabs / self.rhs_norm, rabs

    def __call__(self, ksp: PETSc.KSP, its: int,
                 rnorm: float) -> PETSc.KSP.ConvergedReason:
        x = ksp.buildSolution(self._iterate)
        rel, rabs = self.residual(x)
        if rel < self.best_rnorm:
            self.best_rnorm, self.best_its = rel, its
            x.copy(self.best)
        if rabs < ksp.atol:
            return PETSc.KSP.ConvergedReason.CONVERGED_ATOL
        if rel < ksp.rtol:
            return PETSc.KSP.ConvergedReason.CONVERGED_RTOL
        if its - self.best_its >= self.stagnation_its:
            # No progress: the residual is at its attainable level.
            return PETSc.KSP.ConvergedReason.CONVERGED_ITS
        return PETSc.KSP.ConvergedReason.CONVERGED_ITERATING

    def copy_best(self, ksp: PETSc.KSP, y: PETSc.Vec) -> None:
        """Copy the iterate with the smallest residual into ``y`` if it is
        not the last iterate."""
        if 0 < self.best_its < ksp.its:
            self.best.copy(y)


class IRKSylvesterPC(PCBase):
    """A preconditioner for the stage system of a fully implicit Runge-Kutta
    method that solves a Sylvester equation.

    The preconditioner uses one Jacobian for all the stages. The stage
    system is then equivalent to a Sylvester equation, which is solved with
    :class:`SylvesterEKSP` and needs only solves with a backward Euler
    matrix K and with the mass matrix M. For a linear problem with constant
    coefficients the preconditioner is a solver. Fields without a time
    derivative (differential-algebraic equations) are supported if their
    rows and columns of M and their diagonal block of the Jacobian are zero.

    It works with the stage-derivative and stage-value time steppers, and
    takes the time step from the stepper at each update. M and the Jacobian
    are computed from the form ``Jp``, ``J`` or ``F`` of the stepper, in this
    order of preference. The method and its options (prefix ``sylvester_``)
    are described in the manual page :doc:`/sylvester`.
    """

    _prefix = "sylvester_"

    # The truncation tolerance of the right-hand side, relative to the
    # tolerance of the Sylvester solve.
    rank_tol_factor = 0.1
    # With the residual "outer": stop when the residual has not decreased
    # for this many iterations.
    stagnation_its = 3

    def initialize(self, pc: PETSc.PC) -> None:
        _, P = pc.getOperators()
        octx = get_appctx(pc.getDM())
        stepper = octx.appctx["stepper"]
        if not isinstance(stepper, (StageDerivativeTimeStepper,
                                    StageValueTimeStepper)):
            raise TypeError("IRKSylvesterPC needs a stage-derivative or"
                            " stage-value time stepper")
        self.stepper = stepper
        num_stages = stepper.butcher_tableau.num_stages
        u0 = stepper.u0
        V = u0.function_space()
        if P.getSize()[0] != num_stages * V.dim():
            raise NotImplementedError(
                "IRKSylvesterPC does not support restrict=True")

        prefix = (pc.getOptionsPrefix() or "") + self._prefix
        opts = PETSc.Options(prefix)
        self.linearisation = opts.getString("linearisation", "mean")
        if self.linearisation not in ("start", "last", "mean"):
            raise ValueError(f"-{prefix}linearisation must be start, last"
                             " or mean")
        residual = opts.getString("residual", "outer")
        if residual not in ("outer", "sylvester"):
            raise ValueError(f"-{prefix}residual must be outer or sylvester")
        constraint_scale = opts.getReal("constraint_scale", 1e-2)

        # The Jacobian is evaluated at a combination of the stage values,
        # and the coefficients at the same combination of the stage times.
        if self.linearisation == "start":
            self.state, self._state_expr = u0, None
            time = stepper.t
        else:
            if self.linearisation == "last":
                weights = numpy.eye(num_stages)[-1]
            else:
                weights = numpy.full(num_stages, 1 / num_stages)
            self.state = Function(V)
            self._state_expr = sum(float(w) * U for w, U in
                                   zip(weights, stepper.stage_values()) if w)
            self.state.interpolate(self._state_expr)
            c = numpy.asarray(stepper.butcher_tableau.c, dtype=float)
            time = stepper.t + float(weights @ c) * stepper.dt

        Mform, Jform = self._mass_and_jacobian_forms(time)
        self.sigma = Constant(0.0)
        Kform = Jform + self.sigma * Mform
        bcs = stepper.orig_bcs
        self.algebraic_fields = algebraic_fields(V, Mform)
        if self.algebraic_fields:
            normM = assemble(Mform, bcs=bcs, mat_type="aij").petscmat.norm(
                PETSc.NormType.FROBENIUS)
            # beta = constraint_scale ||M||_F / ||K||_F, and K changes with
            # sigma.
            self._beta_scale = constraint_scale * normM
            # This is M_1; M_beta = D M_1 D is applied by scaling.
            Mform = Mform + algebraic_coupling(V, Jform, self.algebraic_fields)
        # M does not change if it has no coefficients and no constants.
        Mexpanded = expand_derivatives(Mform)
        self._M_constant = not Mexpanded.coefficients() and not Mexpanded.constants()

        appctx = dict(octx.appctx, sylvester_shift=self.sigma,
                      sylvester_state=self.state)
        Kctx, K, self._assemble_K = self._assembled_operator(
            pc, Kform, bcs, octx, prefix + "K_", appctx)
        Mctx, M, self._assemble_M = self._assembled_operator(
            pc, Mform, bcs, octx, prefix + "M_", appctx)
        algebraic_dofs = None
        if self.algebraic_fields:
            rstart = K.getOwnershipRange()[0]
            algebraic_dofs = numpy.concatenate(
                [V.field_ises[i].getIndices() - rstart
                 for i in self.algebraic_fields])
        self.op = SylvesterOperator(
            K, M, numpy.zeros((num_stages, num_stages)), dm=V.dm, Kctx=Kctx,
            Mctx=Mctx, algebraic_dofs=algebraic_dofs)

        self._assemble_M()
        self.dt = None
        self._set_time_step()
        self._assemble_K()
        if isinstance(stepper, StageValueTimeStepper):
            self._to_coefficients = to_coefficients(stepper.vandermonde)
        else:
            self._to_coefficients = None
        self._outer_test = None
        if residual == "outer":
            self._outer_test = _StageResidualTest(
                self._to_stage_unknowns, P.createVecLeft(), self.stagnation_its)
        self.ksp = self._create_ksp(pc, P, prefix, self._outer_test)
        self._sylvester_rhs = P.createVecLeft()
        # The numerical rank of the last right-hand side.
        self.rank = None

    def _mass_and_jacobian_forms(self, time: Expr) -> tuple[Form, Form]:
        """Return the mass and Jacobian forms of the stepper's problem.

        The semi-discrete form is evaluated at the given time, at the state
        of the linearisation and at a zero rate. M is its derivative with
        respect to the rate, and J its derivative with respect to the state.

        :arg time: the time at which the coefficients are evaluated.
        :returns: the tuple ``(Mform, Jform)``.
        """
        stepper = self.stepper
        F = as_form(stepper.Jp or stepper.J or stepper.F)
        _, u = extract_timedep_arguments(F, stepper.u0)
        if u is not stepper.u0:
            # A bilinear form: u is the trial function.
            z = zero(*u.ufl_shape)
            Mform = lhs(single_stage_form(F, stepper.t, u, time, z, u))
            Jform = lhs(single_stage_form(F, stepper.t, u, time, u, z))
        else:
            # The zero rate is a Function, so that M can be computed as a
            # derivative with respect to it.
            rate = Function(u.function_space())
            G = single_stage_form(F, stepper.t, u, time, self.state, rate)
            Mform = derivative(G, rate)
            Jform = derivative(G, self.state)
        return Mform, Jform

    def _assembled_operator(self, pc: PETSc.PC, form: Form, bcs: list,
                            octx, prefix: str, appctx: dict) -> tuple:
        """Create the matrix of a bilinear form.

        :returns: a tuple ``(ctx, mat, assemble)``. ``ctx`` is the Firedrake
            application context of the solves with the matrix, ``mat`` the
            PETSc matrix and ``assemble`` the function that assembles the
            form into the matrix.
        """
        mat_type = PETSc.Options(prefix).getString("mat_type", "aij")
        ctx = self.new_snes_ctx(pc, form, bcs, mat_type, fcp=octx.fcp,
                                options_prefix=prefix, appctx=appctx)
        tensor = ctx._assembler_jac.allocate()

        def assemble_form() -> None:
            ctx._assembler_jac.assemble(tensor=tensor)

        return ctx, tensor.petscmat, assemble_form

    def _create_ksp(self, pc: PETSc.PC, P: PETSc.Mat, prefix: str,
                    outer_test: _StageResidualTest | None) -> PETSc.KSP:
        opmat = PETSc.Mat().createPython(P.getSizes(), self.op, comm=pc.comm)
        opmat.setUp()
        ksp = PETSc.KSP().create(comm=pc.comm)
        ksp.setOperators(opmat)
        ksp.setOptionsPrefix(prefix)
        ksp.setType(PETSc.KSP.Type.PYTHON)
        ksp.setPythonType(f"{__name__}.SylvesterEKSP")
        ksp.getPC().setType(PETSc.PC.Type.NONE)
        ksp.setTolerances(rtol=1e-8, max_it=100)
        ksp.incrementTabLevel(1, parent=pc)
        ksp.setFromOptions()
        if outer_test is not None:
            ksp.setConvergenceTest(outer_test)
        return ksp

    def _set_time_step(self) -> None:
        """Compute S, sigma, beta and the stage transformation for the
        current time step, if it has changed."""
        stepper = self.stepper
        dt = float(stepper.dt)
        if dt == self.dt:
            return
        self.dt = dt
        A = numpy.asarray(stepper.butcher_tableau.A, dtype=float)
        A1, _ = stepper.splitting(A)
        Ainv = numpy.linalg.inv(dt * A)
        sigma = numpy.min(numpy.linalg.eigvals(Ainv).real)
        self.sigma.assign(sigma)
        self.op.S = Ainv - sigma * numpy.eye(len(A))
        # The stage system is premultiplied by (dt A1)^{-1} x I.
        self.A1inv = numpy.linalg.inv(dt * numpy.asarray(A1, dtype=float))
        if self.algebraic_fields:
            self._assemble_K()
            self.op.set_beta(self._beta_scale
                             / self.op.K.norm(PETSc.NormType.FROBENIUS))

    def update(self, pc: PETSc.PC) -> None:
        if self._state_expr is not None:
            self.state.interpolate(self._state_expr)
        self._set_time_step()
        if not self._M_constant:
            self._assemble_M()
        self._assemble_K()

    def _algebraic_transform(self) -> numpy.ndarray:
        """Return C = I + beta S, the transformation of the algebraic
        unknowns between the stage system and the Sylvester equation."""
        S = self.op.S
        return numpy.eye(len(S)) + self.op.beta * S

    def _to_stage_unknowns(self, x: PETSc.Vec) -> None:
        """Convert, in place, a solution of the Sylvester equation to a
        correction of the stage unknowns.

        The algebraic unknowns are Z = Zt C^T. For a stage-value stepper with
        a basis other than Lagrange, the stage unknowns are the coefficients
        of the stage values in that basis.
        """
        if self.algebraic_fields:
            _stage_matmul(self._algebraic_transform(), x,
                          self.op.algebraic_dofs)
        if self._to_coefficients is not None:
            _stage_matmul(self._to_coefficients, x)

    def _truncated_svd(self, x: PETSc.Vec, y: PETSc.Vec) -> int:
        """Compute y = vec(R_r), where x = vec(R) and R_r is the truncated
        singular value decomposition of R.

        :returns: the rank r of R_r.
        """
        vecs = [self.op.K.createVecRight() for _ in range(len(self.op.S))]
        _get_stages(x, vecs)
        s = len(vecs)
        rhs_basis, U, sv, Wt = _thin_svd(vecs)
        r = _numerical_rank(sv, self.rank_tol_factor * self.ksp.rtol)
        if r in (0, s):
            x.copy(y)
            return r
        coefficients = U[:, :r] @ (sv[:r, None] * Wt[:r])
        for j, v in enumerate(vecs):
            rhs_basis.linear_combination(coefficients[:, j], v)
        _set_stages(vecs, y)
        return r

    def apply(self, pc: PETSc.PC, x: PETSc.Vec, y: PETSc.Vec) -> None:
        b = self._sylvester_rhs
        self.rank = self._truncated_svd(x, b)
        _stage_matmul(self.A1inv, b)
        if self.algebraic_fields:
            # The constraint equations are multiplied by C^T.
            _stage_matmul(self._algebraic_transform(), b,
                          self.op.algebraic_dofs)
        if self._outer_test is not None:
            self._outer_test.reset(pc.getOperators()[0], x)
        self.ksp.solve(b, y)
        if self._outer_test is not None:
            self._outer_test.copy_best(self.ksp, y)
        self._to_stage_unknowns(y)

    def applyTranspose(self, pc: PETSc.PC, x: PETSc.Vec, y: PETSc.Vec) -> None:
        raise NotImplementedError("IRKSylvesterPC has no transpose")

    def view(self, pc: PETSc.PC, viewer: PETSc.Viewer | None = None) -> None:
        super().view(pc, viewer)
        viewer.printfASCII("Sylvester equation K X + M X S^T = B for the"
                           " IRK stages\n")
        viewer.printfASCII(f"Jacobian evaluated at: {self.linearisation}\n")
        viewer.printfASCII(f"Shift sigma: {float(self.sigma)}\n")
        if self.algebraic_fields:
            viewer.printfASCII(f"Algebraic fields {self.algebraic_fields},"
                               f" beta: {self.op.beta}\n")
        if self.rank is not None:
            viewer.printfASCII(f"Rank of the last right-hand side: {self.rank}\n")
        viewer.printfASCII("KSP for the Sylvester equation:\n")
        viewer.pushASCIITab()
        self.ksp.view(viewer)
        viewer.popASCIITab()
