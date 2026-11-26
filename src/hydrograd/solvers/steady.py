"""Steady states R(U; theta) = 0 by Newton, with implicit-function-theorem gradients.

Here R(U; theta) = dU/dt is the semi-discrete residual (``physics.rhs``) and U the state
[xi, q_x, q_y], shape [3, n_cells]. A steady state is a root U* of R.

Forward solve: pseudo-transient continuation
--------------------------------------------
Plain Newton (J dU = -R) diverges from a poor initial guess, so each iteration solves an
implicit pseudo-time step of size dtau (switched evolution relaxation, SER):

    (I/dtau - J) dU = R(U),     U <- U + dU,
    dtau_k = min(f_k dtau_0 (|R_0| / |R_k|)^p, dtau_max),

with J = dR/dU the exact sparse Jacobian (graph coloring + JVPs, ``solvers.jacobian``),
|R| = max|R| the residual norm, p the SER exponent and f_k <= 1 a safeguard factor. As
the residual falls, dtau grows and the iteration becomes pure Newton (quadratic
convergence). A step that makes the residual non-finite or raises it by more than a
factor ``max_growth`` is rejected and f_k is cut by ``shrink``; f_k doubles back towards
1 after accepted steps.

Thin cells: per-cell pseudo-time step (``thin_depth > 0``)
---------------------------------------------------------
On a wetting-and-drying mesh, cells with a film of water (depth well below a centimetre)
have a strongly nonlinear momentum residual: a Newton step that changes their depth from
0.1 mm to 1 mm can raise max|R| by orders of magnitude. With one global dtau, these few
cells cause rejected steps whenever dtau grows past ~10-100 s, the safeguard factor f_k
ratchets down (x0.1 per rejection, x2 per accepted step), and the whole reach is advanced
with dtau of a few seconds: hundreds of steps for a warm start (North Santiam wet/dry
reach, 24,542 cells of which ~8,900 are thinner than 1 cm). With ``thin_depth > 0`` the
shift is per cell, (diag(1/dtau_i) - J) dU = R, with dtau_i = min(dtau, ``thin_dtau``) on
cells with h < ``thin_depth`` and dtau elsewhere: the deep cells go to pure Newton while
the film cells relax with a bounded step. The root R = 0, and hence the IFT gradient, does
not depend on the shift; only the path of the forward solve does.

Dry cells carry no discharge
----------------------------
In a cell at the depth floor the residual does not depend on the discharge, so its q rows
of the Newton matrix are only the shift 1/dtau, and each step adds dq ~ dtau R_q there; with
dtau up to ``dtau_max`` (pure Newton) q drifts to arbitrary values (up to 229 m^2/s at
the end of a North Santiam assimilation, where wet cells carry at most 1.5). It does no harm
while the cell stays dry, but when a later solve wets it (a rising water level), the cell
gets a film of depth h with that q, q/h ~ 1e4 m/s, and the residual jumps by orders of
magnitude: the safeguard collapses dtau and the solve stalls. So the discharge (and k,
eps) of every cell at the floor (within ``DRY_DEPTH_TOL``, the dry rule of the gradient) is
set to zero in the initial guess and after every step. The depth is left as it is. This
changes no steady state (a dry cell's q is not part of the problem, and the gradient holds
it fixed); on the North Santiam reach a warm solve at Q +5 % went from 270 steps to 27.

Active set: Newton on the wet cells only (``active_set=True``)
-------------------------------------------------------------
On a wetting-and-drying mesh most of the cost of the plain loop is spent on cells at or
near the depth floor: the clamp h >= floor makes the iteration bounce, and their state is
not unique, so the safeguard keeps dtau small for the whole reach. With ``active_set`` the
dry cells are taken out of the solve instead:

1. The dry set D = {cells with h <= floor + DRY_DEPTH_TOL} of the initial guess is held
   fixed at h = floor, q = 0 (rows and columns of the identity in the Newton matrix, as in
   the adjoint); the residual norm is taken over the wet cells W only.
2. Pseudo-transient Newton on W. A wet cell that an accepted step takes to the floor joins
   D at once (except cells wetted in this pass, which may start at the floor).
3. When the pass converges, wet cells at the floor join D, and every dry cell gaining
   water, R_xi > ``tol``, joins W (it can only gain water from a wet neighbour, since dry
   cells carry none). If any cell was wetted, go to 2 with a fresh SER ramp.

There is no depth or speed parameter: a cell is wet or it is not. A dry cell cannot lose
water, so at the end every cell satisfies |R| <= tol (W) or R_xi <= tol (D), which is the
returned residual norm. The momentum residual of a dry cell is not part of the problem.
On the North Santiam wet/dry reach a warm start converged in 20 steps instead of 269. The
pass count is capped by ``max_passes``, and all passes share ``max_iter``.

The Newton loop runs in JAX (``lax.while_loop``); only the sparse LU solve is done on the
host (SciPy, through ``jax.pure_callback``), so the whole solve can sit inside a jitted
loss.

Inlet coupling: Woodbury identity
---------------------------------
The Jacobian is J = J_local + A C^T (sparse plus rank 2 n_in, see ``solvers.jacobian``).
For a sparse M and thin dense U_w, V_w,

    (M + U_w V_w^T)^{-1} b = x - M^{-1} U_w (I + V_w^T M^{-1} U_w)^{-1} V_w^T x,
    x = M^{-1} b,

so one sparse factorization of M (applied to [b, U_w]) plus a small r x r dense solve
gives the exact solution.

Gradient: implicit function theorem
-----------------------------------
``steady_state`` is a ``jax.custom_vjp``. At the converged state R(U*, theta) = 0, so
dU*/dtheta = -J^{-1} R_theta. For a cotangent g = dL/dU*:

    J^T lambda = g,     dL/dtheta = -lambda^T dR/dtheta     (one transposed solve).

Only reverse mode is supported (the IFT adjoint costs one solve for any number of
parameters). The closure must be local (no whole-array LayerNorm), so that J is sparse.

Dry cells: active-set adjoint
-----------------------------
A dry cell (h <= the scheme's depth floor) has no influence on the residual: h =
max(xi + h_still, 0) and the desingularized velocities have zero derivative there, so its
columns of J are zero and J is singular. Its state is also not unique (any xi below the
bed and any q give R = 0). The gradient therefore holds the dry set D fixed: with W the
wet unknowns,

    J_WW^T lambda_W = g_W,   lambda_D = 0,

implemented by replacing the rows and columns of the D unknowns by the identity and
zeroing g_D. This is the exact derivative as long as a small change of theta wets or
dries no cell; at a parameter value where a cell is just wetting it is one of the
one-sided derivatives. ``steady_jacobian`` uses the same rule (dU_D/dtheta = 0).

Ponds are held fixed too: water in a closed depression (a wet component of the cell graph
that reaches no inlet or exit cell) is at rest at whatever level it was left, and any level
below its rim is a root, so J is singular there as well (column norms of 1e-24 and less on
the North Santiam wet/dry reach). A pond exchanges no water with the river, so its state
does not depend on theta and dU_pond/dtheta = 0 exactly. Models without inlet and exit
faces (closed basins) have no ponds by this rule.
(``dry_smoothing > 0`` is no substitute: it leaves a film on dry cells that drains down
any emerged slope, so the steady problem has no exact root there.)

Units: dtau in s; R in m/s (xi row) and m^2/s^2 (momentum rows).
"""

from __future__ import annotations

import hashlib
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from jax import Array

from scipy.sparse.csgraph import connected_components

from hydrograd.physics.model import KIND_EXIT, KIND_INLET, SWEModel
from hydrograd.physics.rhs import rhs
from hydrograd.solvers.jacobian import jacobian_pattern, linearize

logger = logging.getLogger(__name__)

# Depth (m) above the scheme's floor below which a cell counts as dry for the gradient. A cell
# clamped to the floor by the Newton update comes out with h = xi + h_still of about 1e-14 m
# (round-off), not exactly the floor; its Jacobian columns are then nearly zero and the
# adjoint nearly singular (gradients of 1e27 and more on the North Santiam reach).
DRY_DEPTH_TOL = 1.0e-6

__all__ = ["NewtonSettings", "newton_solve", "steady_state"]

# Differentiable parameters, e.g. {"n_zone": ..., "zb": ..., "Q": ..., "nn": ...}.
Theta = dict[str, Any]


@dataclass(frozen=True)
class NewtonSettings:
    """Pseudo-transient Newton settings.

    Attributes:
        dtau0: initial pseudo-time step dtau_0 (s).
        dtau_max: cap on the pseudo-time step (s); large -> pure Newton.
        power: SER exponent p (dimensionless).
        tol: convergence on max|dU/dt| (m/s and m^2/s^2).
        max_iter: iteration cap.
        max_growth: a step is rejected if it raises max|R| by more than this factor
            (or makes it non-finite); the pseudo-time step is then multiplied by ``shrink``.
        shrink: factor (< 1) applied to the pseudo-time step after a rejected step.
        thin_depth: depth (m) below which a cell's pseudo-time step is capped at
            ``thin_dtau`` (see "Thin cells" in the module doc); 0 = one global step.
        thin_dtau: cap (s) on the pseudo-time step of the cells thinner than ``thin_depth``.
        active_set: Newton on the wet cells only, wetting dry cells that gain water
            between passes (see "Active set" in the module doc).
        max_passes: cap on the active-set passes (each pass is one Newton solve).
    """

    dtau0: float = 1.0
    dtau_max: float = 1.0e12
    power: float = 1.5
    tol: float = 1.0e-10
    max_iter: int = 300
    max_growth: float = 10.0
    shrink: float = 0.1
    thin_depth: float = 0.0
    thin_dtau: float = 10.0
    active_set: bool = False
    max_passes: int = 20


# ----------------------------------------------------------------------
# Host-side sparse linear algebra (SciPy / PARDISO)
# ----------------------------------------------------------------------
try:  # optional multithreaded direct solver (Intel MKL PARDISO)
    import pypardiso as _pardiso
except ImportError:  # pragma: no cover - optional dependency
    _pardiso = None

PARDISO_MIN_ROWS = 30_000  # below this SciPy's SuperLU is as fast


# Cache of SuperLU factorizations, keyed by a hash of the matrix (oldest evicted first).
# A reused (chord) Jacobian in the implicit stepper is then factorized only once.
_FACTOR_CACHE: dict[bytes, Any] = {}
_FACTOR_CACHE_SIZE = 4
# All host factorizations and solves run on this one persistent Python thread. XLA calls
# host callbacks from C++ worker threads, each with a temporary Python thread state, and
# SciPy's SuperLU wrapper tracks its allocations per thread state: a cached SuperLU object
# freed in a later callback is never released (~3 MB leaked per factorization; implicit
# Savannah inversions ran out of 48 GB in 40 min). On a persistent thread the cached
# factorizations are created and freed under one thread state.
_SOLVER_THREAD = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hydrograd-solve")


def _factorized(M: sp.spmatrix) -> Any:
    """Cached SuperLU factorization of M (keyed by a hash of its values and pattern).

    Call only on ``_SOLVER_THREAD`` (via ``_sparse_solve``).

    Args:
        M: square sparse matrix, shape [N, N].

    Returns:
        SciPy ``SuperLU`` object of M (its ``solve`` method applies M^{-1}).
    """
    Mc = M.tocsc()

    # Key: 128-bit hash of the values and the sparsity pattern.
    digest = hashlib.blake2b(Mc.data.tobytes(), digest_size=16)
    digest.update(Mc.indices.tobytes())
    digest.update(Mc.indptr.tobytes())
    key = digest.digest()

    # Factorize on a miss; evict the oldest entry when the cache is full.
    lu = _FACTOR_CACHE.get(key)
    if lu is None:
        lu = spla.splu(Mc)
        if len(_FACTOR_CACHE) >= _FACTOR_CACHE_SIZE:
            _FACTOR_CACHE.pop(next(iter(_FACTOR_CACHE)))
        _FACTOR_CACHE[key] = lu

    return lu


def _sparse_solve(M: sp.spmatrix, B: np.ndarray) -> np.ndarray:
    """Solve M X = B (B: [N] or [N, k]) with one factorization (PARDISO if available).

    A singular or non-finite system returns NaN instead of raising: the error then
    propagates as a non-finite state/loss (which optimizers and step control can reject)
    rather than aborting the whole traced computation inside a host callback.

    Args:
        M: square sparse matrix, shape [N, N].
        B: right-hand side(s), shape [N] or [N, k].

    Returns:
        Solution X, same shape as ``B`` (NaN if the solve failed).
    """
    # Run on the persistent solver thread (see the comment at ``_SOLVER_THREAD``).
    return _SOLVER_THREAD.submit(_sparse_solve_impl, M, B).result()


def _sparse_solve_impl(M: sp.spmatrix, B: np.ndarray) -> np.ndarray:
    """Body of ``_sparse_solve``; runs on ``_SOLVER_THREAD``.

    Args:
        M: square sparse matrix, shape [N, N].
        B: right-hand side(s), shape [N] or [N, k].

    Returns:
        Solution X, same shape as ``B`` (NaN if the inputs are non-finite or the
        solve failed).
    """
    # Non-finite input: return NaN without calling the factorization.
    if not (np.all(np.isfinite(M.data)) and np.all(np.isfinite(B))):
        return np.full(np.shape(B), np.nan)

    # PARDISO for large systems when installed, otherwise cached SuperLU.
    try:
        if _pardiso is not None and M.shape[0] >= PARDISO_MIN_ROWS:
            return _pardiso.spsolve(M.tocsr(), np.ascontiguousarray(B))
        return _factorized(M).solve(B)
    except (RuntimeError, ValueError) as e:
        logger.warning("sparse solve failed (%s); returning NaN", e)
        return np.full(np.shape(B), np.nan)


def _woodbury_solve(M: sp.spmatrix, Uw: np.ndarray, Vw: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve (M + Uw Vw^T) x = b with one sparse factorization of M (Woodbury identity).

    x = y - M^{-1} Uw (I + Vw^T M^{-1} Uw)^{-1} Vw^T y,   with y = M^{-1} b.

    Args:
        M: sparse matrix, shape [N, N].
        Uw, Vw: dense low-rank factors, shape [N, r].
        b: right-hand sides, shape [N, k].

    Returns:
        Solution x, shape [N, k].
    """
    # No low-rank term (e.g. no inlet): a plain sparse solve.
    if not np.any(Uw):
        return _sparse_solve(M, b)

    # One factorization applied to [b, Uw] gives y = M^{-1} b and M^{-1} Uw.
    k = b.shape[1]
    X = _sparse_solve(M, np.hstack([b, Uw]))            # [M^{-1} b, M^{-1} Uw]
    x = X[:, :k]
    MiU = X[:, k:]

    # Small dense capacitance system (I + Vw^T M^{-1} Uw) z = Vw^T y, then correct y.
    small = np.eye(Uw.shape[1]) + Vw.T @ MiU             # [r, r]
    return x - MiU @ np.linalg.solve(small, Vw.T @ x)


def _host_solve(m: SWEModel, comp: np.ndarray, A: np.ndarray, C: np.ndarray, rhs_vec: np.ndarray,
                shift: float, transpose: bool, frozen: np.ndarray | None = None) -> np.ndarray:
    """Solve (shift I - J) x = b, or J^T x = b if ``transpose`` (host, SciPy).

    J = J_local + A C^T (see ``solvers.jacobian``); b may be a vector or a matrix.

    Args:
        m: the model (selects the cached Jacobian pattern).
        comp: compressed JVPs of J_local, shape [3 n_colors, 3, n].
        A: dR/dK, shape [3n, 2 n_in].
        C: (dK/dU)^T, shape [3n, 2 n_in].
        rhs_vec: right-hand side b, shape [3, n] (or any shape with 3n rows when flattened
            row-major, e.g. [3n, k]).
        shift: diagonal shift 1/dtau (1/s), a scalar or one value per unknown (shape
            [3, n], e.g. a per-cell pseudo-time step); ignored when ``transpose`` is True.
        transpose: solve J^T x = b (adjoint) instead of (shift I - J) x = b.
        frozen: optional mask of held-fixed unknowns (dry cells), any shape with 3n
            entries when flattened row-major; nonzero = frozen. Their rows and columns of
            the matrix become the identity and their right-hand side zero, so x = 0 there.

    Returns:
        Solution x, float64, same shape as ``rhs_vec``.
    """
    Jl = jacobian_pattern(m).assemble(np.asarray(comp))
    A = np.asarray(A)
    C = np.asarray(C)

    # Right-hand side as columns: [3n, k].
    b = np.asarray(rhs_vec)
    b2 = b.reshape(Jl.shape[0], -1)

    if transpose:   # (J_l^T + C A^T) x = b
        M, Uw, Vw = Jl.T, C, A
    else:           # (diag(shift) - J_l - A C^T) x = b
        shift = np.asarray(shift, dtype=np.float64)
        D = sp.identity(Jl.shape[0], format="csc") * float(shift) if shift.ndim == 0 \
            else sp.diags(shift.reshape(-1), format="csc")
        M, Uw, Vw = D - Jl, -A, C

    # Frozen unknowns: identity rows and columns (also in the low-rank inlet term), zero b.
    if frozen is not None:
        fz = np.asarray(frozen).reshape(-1) != 0
        if fz.any():
            keep = sp.diags((~fz).astype(np.float64))
            M = (keep @ M @ keep + sp.diags(fz.astype(np.float64))).tocsc()
            Uw = Uw * (~fz)[:, None]
            Vw = Vw * (~fz)[:, None]
            b2 = b2 * (~fz)[:, None]

    x = _woodbury_solve(M, Uw, Vw, b2)

    return x.reshape(b.shape).astype(np.float64)


def _dry_unknowns(m: SWEModel, theta: Theta, U: Array) -> Array:
    """Mask of the unknowns of dry cells, which the gradient holds fixed (see module doc).

    A cell is dry when its depth h = xi + h_still is at or below the scheme's depth floor
    (0 for ``hr_hllc``, h_small for ``julia_xi_roe``), where R does not depend on it, plus
    ``DRY_DEPTH_TOL`` for the round-off of h at the floor.

    Args:
        m: the model.
        theta: differentiable parameters (``theta["zb"]`` changes h_still).
        U: state, shape [n_vars, n_cells].

    Returns:
        1.0 for every unknown (all rows) of a dry cell, else 0.0; shape of ``U``.
    """
    hfloor = m.h_small if m.scheme == "julia_xi_roe" else 0.0
    hs = m.hstill if "zb" not in theta else m.wstill - theta["zb"]
    dry = (U[0] + hs <= hfloor + DRY_DEPTH_TOL).astype(U.dtype)
    return jnp.broadcast_to(dry, U.shape)


def _pond_cells_host(m: SWEModel, wet: np.ndarray) -> np.ndarray:
    """Wet cells not connected (through faces between wet cells) to an inlet or exit cell.

    Args:
        m: the model.
        wet: bool [n_cells], the wet cells.

    Returns:
        bool [n_cells], True on pond cells; all False if the model has no inlet or exit.
    """
    wet = np.asarray(wet, dtype=bool)
    kind = np.asarray(m.fb_kind)
    open_cells = np.unique(np.asarray(m.fb_c)[(kind == KIND_INLET) | (kind == KIND_EXIT)])
    if open_cells.size == 0:
        return np.zeros_like(wet)
    o, r = np.asarray(m.fi_o), np.asarray(m.fi_r)
    both = wet[o] & wet[r]
    graph = sp.coo_matrix((np.ones(both.sum()), (o[both], r[both])), shape=(m.n_cells,) * 2)
    _, label = connected_components(graph, directed=False)
    river = np.isin(label, np.unique(label[open_cells[wet[open_cells]]]))
    return wet & ~river


def _held_unknowns(m: SWEModel, theta: Theta, U: Array) -> Array:
    """Mask of the unknowns held fixed by the gradient: dry cells and ponds (module doc).

    Args:
        m: the model.
        theta: differentiable parameters.
        U: state, shape [n_vars, n_cells].

    Returns:
        1.0 for every unknown (all rows) of a dry or pond cell, else 0.0; shape of ``U``.
    """
    dry = _dry_unknowns(m, theta, U)[0] > 0.0

    def host(d):
        """Pond mask from the dry mask (host, SciPy)."""
        return _pond_cells_host(m, ~np.asarray(d))

    pond = jax.pure_callback(host, jax.ShapeDtypeStruct(dry.shape, jnp.bool_), dry,
                             vmap_method="sequential")
    return jnp.broadcast_to((dry | pond).astype(U.dtype), U.shape)


def _solve(
    m: SWEModel, lin: tuple[Array, Array, Array], b: Array, shift: Array, transpose: bool,
    frozen: Array | None = None,
) -> Array:
    """JAX wrapper of ``_host_solve`` (host callback; traceable, not differentiable).

    Args:
        m: the model.
        lin: linearization (comp, A, C) from ``solvers.jacobian.linearize``.
        b: right-hand side, shape [3, n].
        shift: diagonal shift 1/dtau (1/s), scalar or shape [3, n].
        transpose: solve J^T x = b instead of (shift I - J) x = b.
        frozen: optional mask of held-fixed unknowns, shape of ``b`` (see ``_host_solve``).

    Returns:
        Solution x, float64, same shape as ``b``.
    """
    out = jax.ShapeDtypeStruct(b.shape, jnp.float64)

    if frozen is None:
        def host_callback(c, a, cc, v, s):
            """Host-side call with NumPy arguments (comp, A, C, b, shift)."""
            return _host_solve(m, c, a, cc, v, s, transpose)

        return jax.pure_callback(host_callback, out, *lin, b, shift, vmap_method="sequential")

    def host_callback_frozen(c, a, cc, v, s, f):
        """Host-side call with NumPy arguments (comp, A, C, b, shift, frozen mask)."""
        return _host_solve(m, c, a, cc, v, s, transpose, f)

    return jax.pure_callback(host_callback_frozen, out, *lin, b, shift, frozen,
                             vmap_method="sequential")


# ----------------------------------------------------------------------
# Newton loop and the IFT custom VJP
# ----------------------------------------------------------------------
def newton_solve(
    m: SWEModel, theta: Theta, U0: Array, s: NewtonSettings,
) -> tuple[Array, Array, Array]:
    """Run the Newton loop (no custom gradient).

    Args:
        m: the model.
        theta: differentiable parameters.
        U0: initial guess, state [xi, q_x, q_y], shape [3, n_cells].
        s: Newton settings.

    Returns:
        (U*, iterations, final max|R|): the state, shape [3, n_cells]; the iteration
        count (int scalar, all passes); and the residual norm (m/s or m^2/s^2, scalar;
        with ``active_set``, over the wet cells and the water gain of the dry ones).
    """
    def f(U: Array) -> Array:
        """Residual R(U) = dU/dt, shape [3, n_cells]."""
        return rhs(m, theta, U)

    # Lower bound on xi that keeps the depth h = xi + h_still above the scheme's floor.
    hfloor = m.h_small if m.scheme == "julia_xi_roe" else 0.0     # depth floor of the scheme
    hs = m.hstill if "zb" not in theta else m.wstill - theta["zb"]
    xi_min = hfloor - hs

    def is_dry(U: Array) -> Array:
        """Cells at the depth floor (within DRY_DEPTH_TOL), bool [n_cells]."""
        return U[0] + hs <= hfloor + DRY_DEPTH_TOL

    def drain(U: Array) -> Array:
        """Zero discharge (and k, eps) in the cells at the floor; h is left as it is."""
        return U.at[1:].set(jnp.where(is_dry(U)[None, :], 0.0, U[1:]))

    def clear(U: Array, dry: Array) -> Array:
        """Set the dry cells to h = floor and zero discharge (and k, eps)."""
        return jnp.where(dry[None, :], jnp.zeros_like(U).at[0].set(xi_min), U)

    def norm(R: Array, dry: Array | None) -> Array:
        """max|R| over the wet cells (all cells if ``dry`` is None)."""
        return jnp.max(jnp.abs(R)) if dry is None else jnp.max(jnp.where(dry[None, :], 0.0, jnp.abs(R)))

    def newton_pass(U0: Array, dry0: Array | None, protect: Array | None, it0: Array):
        """Pseudo-transient Newton from U0 with the dry cells held fixed (None: no cell).

        Wet cells (other than ``protect``) that an accepted step takes to the floor join
        the dry set. Returns (U, dry set, iterations so far, max|R| over wet cells, rejected).
        """
        def cond(c):
            """Continue while not converged and below the iteration cap."""
            _, _, it, rn, _, _, _ = c
            return (rn > s.tol) & (it < s.max_iter)

        def body(c):
            """One pseudo-transient Newton iteration.

            Carry: (U, dry set, iteration, max|R(U)|, max|R(U0)|, safeguard factor f_k,
            rejected steps).
            """
            U, dry, it, rn, r0, fac, n_rej = c

            # 1. Residual and Jacobian at the current state.
            R = f(U)
            lin = linearize(m, theta, U)

            # 2. SER pseudo-time step: grows as the residual falls.
            residual_ratio = r0 / jnp.maximum(rn, 1e-300)
            dtau_ser = fac * s.dtau0 * residual_ratio ** s.power
            dtau = jnp.minimum(dtau_ser, s.dtau_max)

            # 3. Solve (I/dtau - J) dU = R and update; keep h >= floor. With thin_depth > 0,
            #    the cells thinner than thin_depth take a step of at most thin_dtau.
            if s.thin_depth > 0.0:
                thin = U[0] + hs < s.thin_depth
                dtau_cell = jnp.where(thin, jnp.minimum(dtau, s.thin_dtau), dtau)
                shift = jnp.broadcast_to(1.0 / dtau_cell, U.shape)
            else:
                shift = 1.0 / dtau
            frozen = None if dry is None else jnp.broadcast_to(dry, U.shape).astype(U.dtype)
            dU = _solve(m, lin, R, shift, transpose=False, frozen=frozen)
            U_new = U + dU
            U_new = U_new.at[0].set(jnp.maximum(U_new[0], xi_min))   # keep h >= floor
            if U_new.shape[0] > 3:
                U_new = U_new.at[3:].set(jnp.maximum(U_new[3:], 0.0))  # keep h k, h eps >= 0
            U_new = drain(U_new)                                     # dry cells: q = 0
            dry_new = dry
            if dry is not None:   # wet cells taken to the floor dry out
                dry_new = dry | (is_dry(U_new) & ~protect)
                U_new = clear(U_new, dry_new)
            rn_new = norm(f(U_new), dry_new)

            # 4. Safeguard: reject steps that blow up the residual and shrink the pseudo-time
            #    step; after accepted steps the factor recovers towards 1.
            ok = jnp.isfinite(rn_new) & (rn_new < s.max_growth * rn)
            U = jnp.where(ok, U_new, U)
            if dry is not None:
                dry = jnp.where(ok, dry_new, dry)
            rn = jnp.where(ok, rn_new, rn)
            fac = jnp.where(ok, jnp.minimum(2.0 * fac, 1.0), fac * s.shrink)

            return U, dry, it + 1, rn, r0, fac, n_rej + jnp.where(ok, 0, 1)

        # Initial residual norm (also the SER reference |R_0|), then iterate.
        r0 = norm(f(U0), dry0)
        init = (U0, dry0, it0, r0, r0, jnp.asarray(1.0), jnp.asarray(0))
        U, dry, it, rn, _, _, n_rej = jax.lax.while_loop(cond, body, init)
        return U, dry, it, rn, r0, n_rej

    if not s.active_set:
        U, _, it, rn, r0, n_rej = newton_pass(drain(U0), None, None, jnp.asarray(0))
        jax.debug.callback(_log_newton, it, n_rej, r0, rn, s.tol, s.max_iter)
        return U, it, rn

    # Active set: passes of Newton on the wet cells; dry cells that gain water are wetted.
    def outer_cond(c):
        """Another pass while cells were wetted, the last pass converged, and below the caps."""
        _, _, wetted, it, rn, _, _, passes = c
        return (passes == 0) | (jnp.any(wetted) & (rn <= s.tol) & (passes < s.max_passes)
                                & (it < s.max_iter))

    def outer_body(c):
        """One pass: Newton on W, then wet cells at the floor dry out and dry gainers wet.

        Carry: (U, dry set, cells wetted for this pass, iterations, max|R| over W,
        max|R| at the start, rejected steps, passes).
        """
        U, dry, wetted, it, _, r0, n_rej, passes = c
        U, dry, it, rn, r0_pass, rej = newton_pass(U, dry, wetted, it)
        dry = dry | is_dry(U)                  # e.g. wetted cells that stayed at the floor
        U = clear(U, dry)
        gain = dry & (f(U)[0] > s.tol)         # dry cells gaining water (from wet neighbours)
        r0 = jnp.where(passes == 0, r0_pass, r0)
        return U, dry & ~gain, gain, it, rn, r0, n_rej + rej, passes + 1

    dry0 = is_dry(U0)
    init = (clear(U0, dry0), dry0, jnp.zeros_like(dry0), jnp.asarray(0), jnp.asarray(jnp.inf),
            jnp.asarray(0.0, U0.dtype), jnp.asarray(0), jnp.asarray(0))
    U, dry, wetted, it, rn, r0, n_rej, passes = jax.lax.while_loop(outer_cond, outer_body, init)

    # Residual of the problem: |R| on the wet cells, the water gain of the dry ones.
    R = f(U)
    rn = jnp.maximum(norm(R, dry), jnp.max(jnp.where(dry, jnp.maximum(R[0], 0.0), 0.0)))
    jax.debug.callback(_log_newton, it, n_rej, r0, rn, s.tol, s.max_iter, passes,
                       jnp.sum(~dry), jnp.sum(wetted))
    return U, it, rn


def _log_newton(it, n_rej, r0, rn, tol: float, max_iter: int, passes=None, n_wet=None,
                n_wetted=None) -> None:
    """Host-side log line of one Newton solve (logger ``hydrograd.solvers.steady``, INFO)."""
    it, n_rej, r0, rn = int(it), int(n_rej), float(r0), float(rn)
    status = "converged" if rn <= tol else ("NOT converged (cap)" if it >= max_iter
                                             else "NOT converged")
    extra = "" if passes is None else (f", active set: {int(passes)} passes, {int(n_wet)} wet "
                                       f"cells, {int(n_wetted)} still to wet")
    logger.info("newton: %d steps (%d rejected), max|R| %.2e -> %.2e, %s%s",
                it, n_rej, r0, rn, status, extra)


@partial(jax.custom_vjp, nondiff_argnums=(0, 3))
def steady_state(m: SWEModel, theta: Theta, U0: Array, s: NewtonSettings) -> Array:
    """Steady state U*(theta) with IFT gradients w.r.t. ``theta`` (U0 is a guess).

    Args:
        m: the model (static).
        theta: differentiable parameters.
        U0: initial guess, shape [3, n_cells]; it gets a zero gradient.
        s: Newton settings (static).

    Returns:
        Steady state U*, shape [3, n_cells].
    """
    return newton_solve(m, theta, U0, s)[0]


def _fwd(m: SWEModel, theta: Theta, U0: Array, s: NewtonSettings):
    """Forward pass of ``steady_state``: solve and save (theta, U*, U0) for the backward pass."""
    U = newton_solve(m, theta, U0, s)[0]
    return U, (theta, U, U0)


def _bwd(m: SWEModel, s: NewtonSettings, res, g: Array):
    """Backward pass of ``steady_state`` (IFT adjoint).

    Solves J^T lambda = g at U*, then dL/dtheta = -lambda^T dR/dtheta by one VJP.

    Args:
        m: the model.
        s: Newton settings (unused).
        res: residuals (theta, U*, U0) saved by ``_fwd``.
        g: cotangent dL/dU*, shape [3, n_cells].

    Returns:
        (dL/dtheta, dL/dU0 = 0).
    """
    theta, U, U0 = res

    # Adjoint solve J^T lambda = g on the wet unknowns; lambda = 0 on dry and pond cells.
    lam = _solve(m, linearize(m, theta, U), g, jnp.asarray(0.0), transpose=True,
                 frozen=_held_unknowns(m, theta, U))

    # dL/dtheta = VJP of R(U*; theta) with -lambda.
    def residual_of_theta(th: Theta) -> Array:
        """R(U*; th), shape [3, n_cells]."""
        return rhs(m, th, U)

    _, vjp_theta = jax.vjp(residual_of_theta, theta)
    (g_theta,) = vjp_theta(-lam)

    return g_theta, jnp.zeros_like(U0)


steady_state.defvjp(_fwd, _bwd)


def steady_jacobian(m: SWEModel, theta: Theta, U: Array) -> np.ndarray:
    """Sensitivities dU*/dtheta = -J^{-1} dR/dtheta at a steady state (host, one LU).

    Args:
        m: the model.
        theta: parameters, a dict with one flat array, e.g. {"n_zone": p}.
        U: converged steady state, shape [3, n_cells].

    Returns:
        [3 n_cells, n_params] array (flat state index k * n_cells + i).
    """
    ((key, p),) = theta.items()

    # Linearization (comp, A, C) of R at U.
    def linearize_at(X: Array) -> tuple[Array, Array, Array]:
        """``linearize`` at state X with the given theta."""
        return linearize(m, theta, X)

    comp, A, C = jax.jit(linearize_at)(U)

    # dR/dtheta by forward mode: [3 n_cells, n_params].
    def flat_residual_of_param(q: Array) -> Array:
        """Flat R(U; {key: q}), shape [3 n_cells]."""
        return rhs(m, {key: q}, U).reshape(-1)

    R_theta = np.asarray(jax.jacfwd(flat_residual_of_param)(p))

    # J x = -R_theta  <=>  (0 I - J) x = R_theta, with x = 0 on dry and pond cells
    frozen = np.asarray(_held_unknowns(m, theta, U))
    return _host_solve(m, comp, A, C, R_theta, 0.0, transpose=False, frozen=frozen)
