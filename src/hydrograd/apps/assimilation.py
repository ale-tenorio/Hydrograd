"""Data assimilation: the whole unsteady field from sparse velocities and one stage gauge.

The inlet discharge Q(t) and the exit stage WSE(t) are unknown. They are the controls,
piecewise linear in time between knots, and are found by minimizing the misfit to

- velocities (u, v) at a set of observed cells and times (no depth data), and
- the water-surface elevation at one gauge cell, at all gauge times.

Known: mesh and walls, bed, Manning's n, and which boundaries are the inlet and the exit.

Model
-----
The assimilation model is the implicit theta-scheme (:mod:`hydrograd.solvers.implicit`) with
fixed steps: the loss is smooth in the controls and the adjoint costs about 1.5 forward runs.
The initial state is not observed. It is taken as the steady state of the first-knot
boundary values (``initial_state = "steady"``; gradients by the implicit function theorem,
:func:`hydrograd.solvers.steady.steady_state`), i.e. the flow is assumed steady at the
start of the window.

Steady flow: :func:`assimilate_steady` fits one discharge and one exit stage to a single
velocity snapshot and one gauge reading, with the steady solver as the model. Manning's n can
be given a (wrong) assumed value, or be an extra unknown (one factor on all zones, one value
per zone or per cell, or a spatially correlated field); it is then told apart from the exit
stage mainly by the water-surface slope, i.e. by a second gauge.
With ``surface_law = "log"`` the velocity data are surface velocities and the model compares
its own surface velocity with them (:func:`log_law_surface_factor`): the surface-to-mean ratio
then follows from the fitted n and the depth instead of being assumed.

Loss (dimensionless)
--------------------
Every datum is weighted by its own standard deviation (``weighting = "datum"``, default):

    J = [sum_{t, cells} ((u - u_o)^2 + (v - v_o)^2) / sigma_u^2
         + sum_{t, gauges} (wse - wse_o)^2 / sigma_wse^2] / N
        + w_s * (mean[(d2 Q / Q_ref)^2] + mean[(d2 WSE / wse_scale)^2]),

with N the number of data (two per velocity sample, one per gauge reading) and d2 the second
difference along the knots. This is the Gaussian negative log-likelihood per datum: with
correct sigmas J is about 1 at the noise level. Velocities are u = q / (h + eps) as in
:mod:`hydrograd.apps.losses`.

``weighting = "type"`` instead adds the mean over the velocity samples and the mean over the
gauge readings (the first version of this module). All gauge readings together then weigh as
much as all velocity samples together, whatever their numbers, so a few noisy gauge readings
can dominate many velocity data.

Controls
--------
    Q(t_k)   = Q_ref * exp(p_Q[k])          (m^3/s), positive,
    WSE(t_k) = wse_ref + wse_scale * p_W[k]  (m),

with Q_ref and wse_ref the first guesses (from the data only) and wse_scale a stage scale
(m) that brings both control groups to order one for L-BFGS.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import Array

from hydrograd.io.lspiv import _inside_polygon, locate_cells
from hydrograd.mesh import Mesh
from hydrograd.physics.model import KIND_INLET, SWEModel
from hydrograd.physics.rhs import rhs
from hydrograd.solvers.implicit import ImplicitSettings, solve_implicit
from hydrograd.solvers.steady import NewtonSettings, steady_state

logger = logging.getLogger(__name__)

__all__ = [
    "AssimilationSettings",
    "Observations",
    "Problem",
    "assimilate",
    "assimilate_steady",
    "assimilation_loss",
    "field_errors",
    "first_guess",
    "knot_smoothness",
    "log_law_surface_factor",
    "make_problem",
    "manning_field_modes",
    "sample_observations",
    "select_cells",
    "velocities",
]

# Loss value returned for a failed (non-finite) solve, so that the line search rejects it.
FAILED_LOSS = 1.0e12

# von Karman constant, and the smallest depth (m) used in the surface-to-mean ratio.
KAPPA = 0.41
SURFACE_MIN_DEPTH = 0.1

# A steady solve whose final max|R| exceeds this multiple of the Newton tolerance (it stopped
# at the iteration cap) counts as failed: its loss is FAILED_LOSS, so the line search backs
# off instead of accepting a state that is not a steady state (and its IFT gradient).
UNCONVERGED_FACTOR = 1.0e3

# A gradient whose norm exceeds this multiple of the norm at the first iterate counts as
# failed, like a non-finite one. A converged steady state with a nearly singular Jacobian
# (e.g. wet cells of almost zero depth) gives a finite but meaningless IFT gradient: on the
# North Santiam wet/dry reach |grad| went from 166 to 2.7e107, and the L-BFGS step along it
# threw the controls back to the first guess.
GRAD_BLOWUP_FACTOR = 1.0e6

# Newton settings of the steady solves inside the optimization. They start from the steady
# state of the first guess, which is close to the solution, so the pseudo-time step can start
# large: 4-5 Newton steps per solve on the Savannah twin (1,306 cells) for changes of Q of up to
# 20 % and of n of up to a factor 2, against 33 with the default start of 1 s, and the same
# state to 1e-8.
WARM_NEWTON = NewtonSettings(dtau0=100.0)

# Correlated field of log n (``fit_manning = "field"``): default standard deviation of log n
# (n within a factor 1.65, the spread of handbook values), fraction of the prior variance
# held by the modes that are kept, and the largest mesh (the covariance is a dense matrix:
# about 5 n_cells^2 x 8 bytes of memory, 7 GB at 13,000 cells).
FIELD_SD = 0.5
FIELD_VARIANCE = 0.99
FIELD_MAX_CELLS = 20000


# ----------------------------------------------------------------------
# Observations
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class Observations:
    """Velocity observations at cells and one stage gauge.

    Attributes:
        t_vel: velocity observation times (s), shape [n_tv].
        cells: observed cells (0-based), shape [n_obs]; may be empty.
        u, v: observed velocity components (m/s), shape [n_tv, n_obs].
        sigma_u: velocity standard deviation (m/s) used to weight the misfit: one value, or
            one per observed cell, shape [n_obs].
        t_gauge: gauge times (s), shape [n_tg].
        gauge_cell: cell that contains the gauge; with several gauges, cells of shape [n_g].
        gauge_wse: water-surface elevation at the gauge (m), shape [n_tg]; with several
            gauges, shape [n_tg, n_g].
        sigma_wse: gauge standard deviation (m) used to weight the misfit.
    """

    t_vel: np.ndarray
    cells: np.ndarray
    u: np.ndarray
    v: np.ndarray
    sigma_u: float | np.ndarray
    t_gauge: np.ndarray
    gauge_cell: int | np.ndarray
    gauge_wse: np.ndarray
    sigma_wse: float

    def save(self, path: str | Path) -> None:
        """Write all fields to one ``.npz`` file."""
        np.savez(path, **dataclasses.asdict(self))

    @classmethod
    def load(cls, path: str | Path) -> Observations:
        """Read observations written by :meth:`save`."""
        data = np.load(path)
        return cls(
            t_vel=data["t_vel"], cells=data["cells"], u=data["u"], v=data["v"],
            sigma_u=float(sigma) if (sigma := data["sigma_u"]).ndim == 0 else sigma,
            t_gauge=data["t_gauge"],
            gauge_cell=int(gauge) if (gauge := data["gauge_cell"]).ndim == 0 else gauge,
            gauge_wse=data["gauge_wse"],
            sigma_wse=float(data["sigma_wse"]),
        )


def select_cells(
    mesh: Mesh,
    *,
    fraction: float | None = None,
    n_points: int | None = None,
    points: np.ndarray | None = None,
    fov: Sequence[float] | np.ndarray | None = None,
    mask: np.ndarray | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Cells with velocity observations.

    Give exactly one of ``fraction``, ``n_points`` and ``points``.

    Args:
        mesh: the mesh.
        fraction: fraction (0 to 1) of the candidate cells, drawn at random.
        n_points: number of candidate cells, drawn at random.
        points: measurement locations (m), shape [n, 2]; each maps to the cell that
            contains it (points outside the mesh are dropped).
        fov: field of view that limits the candidate cells: a box (x0, x1, y0, y1) (m) or
            polygon vertices (m), shape [n_vertices, 2]. Default: the whole mesh.
        mask: further limit on the candidate cells, bool of shape [n_cells] (e.g. the cells
            of some roughness zones). Default: no limit.
        seed: seed of the random draw.

    Returns:
        Sorted unique cell indices, shape [n_obs] (possibly empty).
    """
    if sum(option is not None for option in (fraction, n_points, points)) != 1:
        raise ValueError("give exactly one of fraction, n_points and points")

    # Cells whose centroid lies in the field of view.
    centroid = np.asarray(mesh.centroid)
    in_view = np.ones(mesh.n_cells, dtype=bool)
    if fov is not None:
        polygon = np.asarray(fov, dtype=float)
        if polygon.ndim == 1:
            x0, x1, y0, y1 = polygon
            polygon = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        in_view = _inside_polygon(centroid[:, 0], centroid[:, 1], polygon)
    if mask is not None:
        in_view = in_view & np.asarray(mask, dtype=bool)

    # Explicit measurement points.
    if points is not None:
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        cells = locate_cells(mesh, points[:, 0], points[:, 1])
        cells = cells[cells >= 0]
        return np.unique(cells[in_view[cells]])

    # Random subset of the candidate cells.
    candidates = np.flatnonzero(in_view)
    if fraction is not None:
        n_points = int(round(fraction * len(candidates)))
    n_points = min(int(n_points), len(candidates))
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(candidates, size=n_points, replace=False))


def velocities(m: SWEModel, U: Array) -> tuple[Array, Array, Array]:
    """Depth and velocities of states ``U`` (any leading axes).

    Args:
        m: the model.
        U: states [xi, q_x, q_y], shape [..., 3, n_cells].

    Returns:
        (h (m), u (m/s), v (m/s)), each of shape [..., n_cells]; u = q_x / (h + eps).
    """
    eps = m.h_small if m.loss_velocity_eps is None else m.loss_velocity_eps
    h = U[..., 0, :] + m.hstill
    return h, U[..., 1, :] / (h + eps), U[..., 2, :] / (h + eps)


def sample_observations(
    m: SWEModel,
    mesh: Mesh,
    t: np.ndarray,
    U: np.ndarray,
    cells: np.ndarray,
    t_vel: np.ndarray,
    gauge_xy: Sequence[float],
    *,
    t_gauge: np.ndarray | None = None,
    noise_u: float = 0.0,
    noise_wse: float = 0.0,
    sigma_u: float = 0.01,
    sigma_wse: float = 0.001,
    seed: int = 0,
) -> Observations:
    """Synthetic observations from the saved frames of a truth run.

    Args:
        m: the model of the truth run (still-water depth and bed).
        mesh: its mesh.
        t: frame times (s), shape [n_t].
        U: frames [xi, q_x, q_y], shape [n_t, 3, n_cells].
        cells: observed cells (from :func:`select_cells`).
        t_vel: velocity observation times (s); each must be a frame time.
        gauge_xy: gauge location (x, y) (m), or several locations, shape [n_g, 2].
        t_gauge: gauge times (s); each must be a frame time. Default: all frames.
        noise_u: standard deviation (m/s) of the Gaussian noise added to u and v.
        noise_wse: standard deviation (m) of the Gaussian noise added to the gauge.
        sigma_u: velocity weight (m/s) for noise-free data; with noise, ``noise_u``.
        sigma_wse: gauge weight (m) for noise-free data; with noise, ``noise_wse``.
        seed: seed of the noise.

    Returns:
        The observations.
    """
    t = np.asarray(t, dtype=float)
    t_gauge = t if t_gauge is None else np.asarray(t_gauge, dtype=float)
    t_vel = np.asarray(t_vel, dtype=float)
    cells = np.asarray(cells, dtype=int)

    def frames(times: np.ndarray) -> np.ndarray:
        """Indices of the frames at ``times`` (s)."""
        idx = np.searchsorted(t, times - 1e-6)
        if np.any(idx >= len(t)) or np.any(np.abs(t[np.minimum(idx, len(t) - 1)] - times) > 1e-6):
            raise ValueError("observation times must be frame times of the truth run")
        return idx

    # Truth depth, velocities and water-surface elevation.
    h, u, v = (np.asarray(a) for a in velocities(m, jnp.asarray(U)))
    wse = h + np.asarray(m.zb)

    # Gauge cells.
    gauges = np.atleast_2d(np.asarray(gauge_xy, dtype=float))
    gauge_cells = locate_cells(mesh, gauges[:, 0], gauges[:, 1])
    if np.any(gauge_cells < 0):
        raise ValueError(f"a gauge of {gauges.tolist()} is outside the mesh")

    # Samples, with optional noise.
    rng = np.random.default_rng(seed)
    iv = frames(t_vel)
    u_obs = u[np.ix_(iv, cells)] + noise_u * rng.normal(size=(len(iv), len(cells)))
    v_obs = v[np.ix_(iv, cells)] + noise_u * rng.normal(size=(len(iv), len(cells)))
    wse_obs = wse[frames(t_gauge)][:, gauge_cells]
    wse_obs = wse_obs + noise_wse * rng.normal(size=wse_obs.shape)

    # One gauge: scalar cell and a series of shape [n_tg].
    gauge_cell = int(gauge_cells[0]) if len(gauge_cells) == 1 else gauge_cells
    if len(gauge_cells) == 1:
        wse_obs = wse_obs[:, 0]

    return Observations(
        t_vel=t_vel, cells=cells, u=u_obs, v=v_obs,
        sigma_u=noise_u if noise_u > 0 else sigma_u,
        t_gauge=t_gauge, gauge_cell=gauge_cell, gauge_wse=wse_obs,
        sigma_wse=noise_wse if noise_wse > 0 else sigma_wse,
    )


# ----------------------------------------------------------------------
# Loss
# ----------------------------------------------------------------------
def log_law_surface_factor(n: Array, h: Array, g: float = 9.81) -> Array:
    """Surface velocity / depth-averaged velocity of a logarithmic profile with Manning friction.

    For u(z) = (u* / kappa) ln(z / z0) the surface velocity exceeds the depth average by
    u* / kappa, and Manning's formula gives u* = sqrt(g) n U / h^(1/6), so

        u_surface / U = 1 + sqrt(g) n / (kappa h^(1/6)).

    Args:
        n: Manning's n (s/m^(1/3)); SI units.
        h: depth (m), same shape as ``n`` or broadcastable; depths below 0.1 m count as 0.1 m.
        g: gravity (m/s^2).

    Returns:
        The ratio (-), e.g. 1.185 (= 1 / 0.84) for n = 0.03 and h = 3.6 m.
    """
    return 1.0 + jnp.sqrt(g) * n / (KAPPA * jnp.maximum(h, SURFACE_MIN_DEPTH) ** (1.0 / 6.0))


def assimilation_loss(
    m: SWEModel, ys: Array, obs: Observations, idx_vel: Array, idx_gauge: Array,
    weighting: str = "datum",
    surface_n: Array | None = None,
    surface_coefficient: float | None = None,
    surface_scale: Array | None = None,
    hstill: Array | None = None,
) -> tuple[Array, Array]:
    """Velocity and gauge misfits of the saved frames ``ys``.

    Args:
        m: the model.
        ys: saved frames, shape [n_frames, 3, n_cells].
        obs: the observations.
        idx_vel: frame index of each velocity observation time, shape [n_tv].
        idx_gauge: frame index of each gauge time, shape [n_tg].
        weighting: ``"datum"`` (every datum weighted by its own standard deviation; the two
            terms are the contributions of the velocities and of the gauges to the mean over
            all data) or ``"type"`` (each term is the mean over its own data).
        surface_n: Manning's n at the observed cells (s/m^(1/3)), shape [n_obs]. If given,
            the velocity data are surface velocities, and the modelled depth-averaged
            velocity is multiplied by :func:`log_law_surface_factor` (with this n and the
            modelled depth) before the comparison. Default: depth-averaged data.
        surface_coefficient: if given (and ``surface_n`` is not), the velocity data are
            surface velocities and the depth-averaged velocity is this fixed fraction of the
            surface velocity (e.g. 0.85): the modelled velocity is divided by it before the
            comparison.
        surface_scale: with ``surface_n`` or ``surface_coefficient``, a factor on the
            depth-averaged / surface ratio of each observed cell, shape [n_obs] (or scalar):
            the modelled surface velocity is divided by it (a fitted surface coefficient).
        hstill: still-water depth per cell (m), shape [n_cells], when the bed is a parameter
            (``w_still - zb``): the depth is then ``xi + hstill``. Default: ``m.hstill``. The
            water surface ``xi + w_still`` does not depend on it.

    Returns:
        (velocity term, gauge term), both dimensionless; their sum is the data misfit. The
        velocity term is 0 without observed cells.
    """
    if weighting not in ("datum", "type"):
        raise ValueError("weighting must be 'datum' or 'type'")

    # Gauges: water-surface elevation at the gauge cells, [n_tg, n_g].
    g = jnp.atleast_1d(jnp.asarray(obs.gauge_cell))
    wse_gauge = ys[idx_gauge][:, 0, g] + m.hstill[g] + m.zb[g]
    wse_obs = jnp.asarray(obs.gauge_wse).reshape(wse_gauge.shape)
    gauge_sum = jnp.sum(((wse_gauge - wse_obs) / obs.sigma_wse) ** 2)
    n_gauge = wse_gauge.size

    # Velocities at the observed cells.
    if len(obs.cells) == 0:
        return jnp.zeros(()), gauge_sum / n_gauge
    cells = jnp.asarray(obs.cells)
    frames = ys[idx_vel][:, :, cells]                    # [n_tv, 3, n_obs]
    eps = m.h_small if m.loss_velocity_eps is None else m.loss_velocity_eps
    h = frames[:, 0] + (m.hstill if hstill is None else hstill)[cells]
    u = frames[:, 1] / (h + eps)
    v = frames[:, 2] / (h + eps)
    if surface_n is not None:
        factor = log_law_surface_factor(surface_n, h, m.g)
        u, v = factor * u, factor * v
    elif surface_coefficient is not None:
        u, v = u / surface_coefficient, v / surface_coefficient
    if surface_scale is not None and (surface_n is not None or surface_coefficient is not None):
        u, v = u / surface_scale, v / surface_scale
    misfit = (u - jnp.asarray(obs.u)) ** 2 + (v - jnp.asarray(obs.v)) ** 2
    vel_sum = jnp.sum(misfit / jnp.asarray(obs.sigma_u) ** 2)   # sigma: scalar or [n_obs]
    n_vel = 2 * u.size                                   # u and v of every sample

    if weighting == "type":
        return vel_sum / u.size, gauge_sum / n_gauge
    n_data = n_vel + n_gauge
    return vel_sum / n_data, gauge_sum / n_data


def knot_smoothness(p: dict[str, Array]) -> Array:
    """Mean squared second difference of the control knots (dimensionless).

    Args:
        p: controls ``{"logQ": [n_in, n_k], "wse": [n_ex, n_k]}``.

    Returns:
        mean[(d2 exp(logQ))^2] + mean[(d2 wse)^2]; 0 with fewer than 3 knots.
    """
    q = jnp.exp(p["logQ"])
    w = p["wse"]
    if q.shape[-1] < 3:
        return jnp.zeros(())
    d2q = q[..., 2:] - 2.0 * q[..., 1:-1] + q[..., :-2]
    d2w = w[..., 2:] - 2.0 * w[..., 1:-1] + w[..., :-2]
    return jnp.mean(d2q**2) + jnp.mean(d2w**2)


# ----------------------------------------------------------------------
# Assimilation
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class AssimilationSettings:
    """Settings of :func:`assimilate`.

    Attributes:
        t0, t1: assimilation window (s).
        dt: implicit time step (s).
        dt_save: interval of the saved frames (s); observation times must lie on
            t0 + k dt_save.
        theta: implicitness (0.5 = Crank-Nicolson, 1 = backward Euler).
        dt_knot: spacing of the control knots (s).
        n_iter: L-BFGS iterations.
        smooth_weight: weight w_s of the knot smoothness term.
        wse_scale: stage scale (m) of the exit-stage controls.
        initial_state: ``"steady"`` (steady state of the first-knot boundary values) or
            ``"given"`` (the ``U0`` passed to :func:`assimilate`).
        newton_tol: Newton tolerance of the implicit steps.
        grad_tol: stop when the gradient norm falls below this value.
        weighting: data weighting of the loss, ``"datum"`` or ``"type"``
            (:func:`assimilation_loss`).
    """

    t0: float
    t1: float
    dt: float = 1.0
    dt_save: float = 1.0
    theta: float = 0.5
    dt_knot: float = 10.0
    n_iter: int = 40
    smooth_weight: float = 1.0e-3
    wse_scale: float = 0.01
    initial_state: str = "steady"
    newton_tol: float = 1.0e-8
    grad_tol: float = 1.0e-8
    weighting: str = "datum"

    def knots(self) -> np.ndarray:
        """Control knot times (s): t0, t0 + dt_knot, ..., t1."""
        n = max(1, int(round((self.t1 - self.t0) / self.dt_knot)))
        return np.linspace(self.t0, self.t1, n + 1)

    def frame_index(self, times: np.ndarray) -> np.ndarray:
        """Saved-frame index of each time (s); the times must lie on the save grid."""
        k = (np.asarray(times, dtype=float) - self.t0) / self.dt_save
        idx = np.rint(k).astype(int)
        n_save = int(round((self.t1 - self.t0) / self.dt_save))
        if np.any(np.abs(k - idx) > 1e-6) or np.any(idx < 0) or np.any(idx > n_save):
            raise ValueError("observation times must lie on t0 + k dt_save within the window")
        return idx


def first_guess(m: SWEModel, obs: Observations, default_speed: float = 0.1) -> tuple[float, float]:
    """First guesses of the inlet discharge and exit stage, from the data only.

    Q = (mean observed speed at the first velocity time) x (gauge stage - mean inlet bed)
    x (inlet width), split equally over the inlets; stage = first gauge reading (mean over
    the gauges).

    Args:
        m: the model.
        obs: the observations.
        default_speed: speed (m/s) used when there are no velocity observations.

    Returns:
        (discharge per inlet (m^3/s), exit stage (m)).
    """
    wse0 = float(np.mean(obs.gauge_wse[0]))
    speed = float(np.mean(np.hypot(obs.u[0], obs.v[0]))) if len(obs.cells) else default_speed

    # Inlet width and mean bed elevation of the inlet cells.
    inlet = np.asarray(m.fb_kind) == KIND_INLET
    width = float(np.sum(np.asarray(m.fb_L)[inlet]))
    bed = float(np.mean(np.asarray(m.zb)[np.asarray(m.fb_c)[inlet]]))

    discharge = max(speed, 1e-3) * max(wse0 - bed, 1e-3) * width / max(m.n_inlets, 1)
    return discharge, wse0


@dataclass(frozen=True)
class Problem:
    """The assimilation problem as functions of the controls p.

    Attributes:
        model: the model with knot time series on both boundaries.
        t_knots: knot times (s), shape [n_k].
        q_ref, wse_ref: first guesses (m^3/s per inlet, m).
        p0: initial controls ``{"logQ": zeros [n_in, n_k], "wse": zeros [n_ex, n_k]}``.
        boundary: p -> (Q [n_in, n_k] (m^3/s), WSE [n_ex, n_k] (m)).
        forward: p -> saved frames [n_save + 1, 3, n_cells].
        loss_terms: p -> (total loss, (velocity, gauge, smoothness terms)).
        n_save: number of save intervals.
    """

    model: SWEModel
    t_knots: np.ndarray
    q_ref: float
    wse_ref: float
    p0: dict[str, Array]
    boundary: Callable[[dict[str, Array]], tuple[Array, Array]]
    forward: Callable[[dict[str, Array]], Array]
    loss_terms: Callable[[dict[str, Array]], tuple[Array, tuple[Array, Array, Array]]]
    n_save: int


def make_problem(
    m: SWEModel, obs: Observations, s: AssimilationSettings, U0: Array | None = None,
    guess: tuple[float, float] | None = None,
) -> Problem:
    """Build the forward model and the loss as functions of the controls.

    Args:
        m: the model (its own Q and WSE values are not used).
        obs: the observations.
        s: settings.
        U0: initial state, shape [3, n_cells], for ``initial_state = "given"``.
        guess: first guesses (discharge per inlet (m^3/s), exit stage (m)); default
            :func:`first_guess`.

    Returns:
        The problem.
    """
    if s.initial_state not in ("steady", "given"):
        raise ValueError("initial_state must be 'steady' or 'given'")
    if s.initial_state == "given" and U0 is None:
        raise ValueError("initial_state = 'given' needs U0")

    # 1. Knots, first guesses and the model with knot time series on both boundaries.
    t_knots = s.knots()
    n_k = len(t_knots)
    q_ref, wse_ref = first_guess(m, obs) if guess is None else guess
    model = dataclasses.replace(
        m,
        Q=jnp.full((m.n_inlets, n_k), q_ref), Q_times=jnp.asarray(t_knots),
        WSE=jnp.full((m.n_exits, n_k), wse_ref), WSE_times=jnp.asarray(t_knots),
    )

    # 2. Time stepping and observation frames.
    n_save = int(round((s.t1 - s.t0) / s.dt_save))
    si = ImplicitSettings(s.t0, s.t1, s.dt, theta=s.theta, n_save=n_save, tol=s.newton_tol)
    idx_vel = jnp.asarray(s.frame_index(obs.t_vel))
    idx_gauge = jnp.asarray(s.frame_index(obs.t_gauge))

    # Water at rest at the first gauge reading: the guess of the steady solve.
    U_rest = jnp.zeros((3, m.n_cells)).at[0].set(wse_ref - m.wstill)

    def boundary(p: dict[str, Array]) -> tuple[Array, Array]:
        """Controls -> (Q [n_in, n_k] (m^3/s), WSE [n_ex, n_k] (m))."""
        return q_ref * jnp.exp(p["logQ"]), wse_ref + s.wse_scale * p["wse"]

    def forward(p: dict[str, Array]) -> Array:
        """Saved frames [n_save + 1, 3, n_cells] for the controls p."""
        Q, W = boundary(p)
        if s.initial_state == "steady":
            start = steady_state(model, {"Q": Q[:, 0], "WSE": W[:, 0]}, U_rest, NewtonSettings())
        else:
            start = U0
        return solve_implicit(model, {"Q": Q, "WSE": W}, start, si)[1]

    def loss_terms(p: dict[str, Array]) -> tuple[Array, tuple[Array, Array, Array]]:
        """Total loss and its (velocity, gauge, smoothness) terms."""
        vel, gauge = assimilation_loss(model, forward(p), obs, idx_vel, idx_gauge, s.weighting)
        smooth = s.smooth_weight * knot_smoothness(p)
        total = vel + gauge + smooth
        total = jnp.where(jnp.isfinite(total), total, FAILED_LOSS)
        return total, (vel, gauge, smooth)

    p0 = {"logQ": jnp.zeros((m.n_inlets, n_k)), "wse": jnp.zeros((m.n_exits, n_k))}
    return Problem(model, t_knots, q_ref, wse_ref, p0, boundary, forward, loss_terms, n_save)


def _finite(tree: Any) -> bool:
    """True if every leaf of the pytree is finite (None counts as finite)."""
    return all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree.leaves(tree))


def _minimize(
    loss_terms: Callable, boundary: Callable, p0: dict[str, Array], n_iter: int, grad_tol: float,
    callback: Callable[[dict[str, Any]], None] | None,
    extras: Callable[[dict[str, Array]], dict[str, Any]] | None = None,
    start: Any = None,
    stall_tol: float | None = None,
    stall_iters: int = 3,
    grad_rtol: float | None = None,
) -> tuple[dict[str, Array], list[dict[str, Any]], float, Any]:
    """L-BFGS with a zoom (strong Wolfe) line search on the controls.

    Args:
        loss_terms: without ``start``: p -> (total loss, (velocity, gauge, smoothness terms)).
            With ``start``: (p, start) -> (total loss, ((velocity, gauge, smoothness), state)),
            where ``start`` is the starting point of the model solve (it gets no gradient)
            and ``state`` the solved state.
        boundary: p -> (Q (m^3/s), WSE (m)), for the progress records.
        p0: initial controls.
        n_iter: iteration cap.
        grad_tol: stop when the gradient norm falls below this value.
        callback: called after every iteration with the progress record.
        extras: p -> further entries of the progress record (e.g. the current Manning's n).
        start: starting point of the first model solve. Every later solve (the gradient and
            the line-search trials of an iteration) starts from the state of the last
            accepted iterate, which is close to the trial points, so each solve needs few
            Newton steps. A failed evaluation from a warm start is redone from ``start``.
        stall_tol: stop when the lowest loss has fallen by less than this fraction over the
            last ``stall_iters`` iterations. Default: no such stop.
        stall_iters: see ``stall_tol``.
        grad_rtol: stop when the gradient norm has fallen below this fraction of its value
            at the first iterate (a dimensionless test of being near a minimum: unlike the
            stall test it does not stop while the loss is still steep, e.g. when the line
            search takes short steps). Default: no such stop.

    Returns:
        (controls with the lowest loss, per-iteration records, start time (perf_counter),
        solved state of the lowest-loss iterate or None). The last record has a ``"stop"``
        entry: why the iterations ended.
    """
    if start is None:
        def terms_and_state(p, _start):
            """Old-style loss_terms with no warm start: no state."""
            total, terms = loss_terms(p)
            return total, (terms, None)
    else:
        terms_and_state = loss_terms
    start0 = start

    value_and_grad = jax.jit(jax.value_and_grad(terms_and_state, has_aux=True))
    opt = optax.lbfgs(linesearch=optax.scale_by_zoom_linesearch(max_linesearch_steps=8))

    def update(p, state, value, grad, start):
        """One L-BFGS update: (parameter increment, new optimizer state)."""
        def loss(q: dict[str, Array]) -> Array:
            """Total loss (for the line search), solved from the warm start."""
            return terms_and_state(q, start)[0]
        return opt.update(grad, state, p, value=value, grad=grad, value_fn=loss)

    update = jax.jit(update)

    grad_norm0 = []   # gradient norm at the first iterate (reference for GRAD_BLOWUP_FACTOR)

    def evaluate(p, start):
        """(loss, terms, solved state, gradient, ok).

        ok if the loss is not FAILED_LOSS and the gradient is finite and not blown up
        (norm <= GRAD_BLOWUP_FACTOR x the norm at the first iterate).
        """
        (value, (terms, solved)), grad = value_and_grad(p, start)
        value = float(value)
        ok = value < FAILED_LOSS and _finite(grad)
        if ok:
            norm = float(optax.tree.norm(grad))
            if not grad_norm0:
                grad_norm0.append(max(norm, 1e-300))
            elif norm > GRAD_BLOWUP_FACTOR * grad_norm0[0]:
                logger.warning("gradient norm %.3g > %.0e x the first (%.3g): counted as failed",
                               norm, GRAD_BLOWUP_FACTOR, grad_norm0[0])
                ok = False
        return value, terms, solved, grad, ok

    p = p0
    state = opt.init(p)
    history: list[dict[str, Any]] = []
    best = (np.inf, p, None)
    best_losses: list[float] = []
    t_start = time.perf_counter()

    for k in range(n_iter + 1):
        value, terms, solved, grad, ok = evaluate(p, start)
        if not ok and start is not start0:
            logger.info("iteration %d failed from the warm start; redone from the first state", k)
            value, terms, solved, grad, ok = evaluate(p, start0)
        if value < best[0] and _finite(solved):
            best = (value, p, solved)
        if ok and solved is not None and _finite(solved):
            start = solved                       # warm start of the next iteration's solves
        best_losses.append(best[0])

        # Progress record.
        vel, gauge, smooth = terms
        Q, W = boundary(p)
        record = {
            "iteration": k, "loss": value, "velocity": float(vel), "gauge": float(gauge),
            "smoothness": float(smooth), "grad_norm": float(optax.tree.norm(grad)),
            "Q": np.asarray(Q).tolist(), "WSE": np.asarray(W).tolist(),
            "elapsed_s": time.perf_counter() - t_start,
        }
        if extras is not None:
            record.update(extras(p))

        # Stop on the iteration cap, a vanishing gradient, a failed solve or gradient (never
        # step along a non-finite or blown-up gradient), or a stalled loss.
        stop = None
        if k == n_iter:
            stop = "iteration cap"
        elif value >= FAILED_LOSS:
            stop = "failed solve"
        elif not ok:
            stop = "non-finite or blown-up gradient"
        elif record["grad_norm"] < grad_tol:
            stop = "gradient below grad_tol"
        elif grad_rtol is not None and record["grad_norm"] <= grad_rtol * grad_norm0[0]:
            stop = f"gradient fell below {grad_rtol:g} x the first"
        elif (stall_tol is not None and k >= stall_iters
              and best_losses[k - stall_iters] - best[0]
              < stall_tol * abs(best_losses[k - stall_iters])):
            stop = f"loss fell by < {stall_tol:g} over {stall_iters} iterations"
        if stop is None:
            increment, new_state = update(p, state, value, grad, start)
            if not _finite(increment):
                stop = "non-finite step"
        if stop is not None:
            record["stop"] = stop
        history.append(record)
        if callback is not None:
            callback(record)
        if stop is not None:
            break
        state = new_state
        p = optax.apply_updates(p, increment)

    return best[1], history, t_start, best[2]


def assimilate(
    m: SWEModel,
    obs: Observations,
    s: AssimilationSettings,
    *,
    U0: Array | None = None,
    guess: tuple[float, float] | None = None,
    callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Find Q(t) and WSE(t) at the knots that best fit the observations.

    Args:
        m: the model (its own Q and WSE values are not used).
        obs: the observations.
        s: settings.
        U0: initial state, shape [3, n_cells], for ``initial_state = "given"``.
        guess: first guesses (discharge per inlet (m^3/s), exit stage (m)); default
            :func:`first_guess`.
        callback: called after every iteration with the progress dict (iteration, loss
            terms, current Q and WSE knots, elapsed time).

    Returns:
        Dict with ``t_knots`` (s), ``Q`` [n_in, n_k] (m^3/s), ``WSE`` [n_ex, n_k] (m),
        ``Q_first_guess``, ``WSE_first_guess``, ``ts`` (s) and ``ys`` (frames of the best
        iterate, [n_frames, 3, n_cells]), ``ys_first_guess``, ``history`` (list of per-iteration
        dicts) and ``wall_s``.
    """
    problem = make_problem(m, obs, s, U0, guess)
    boundary, forward, loss_terms = problem.boundary, problem.forward, problem.loss_terms
    t_knots, q_ref, wse_ref, n_save = (problem.t_knots, problem.q_ref, problem.wse_ref,
                                       problem.n_save)

    p_best, history, t_start, _ = _minimize(loss_terms, boundary, problem.p0, s.n_iter,
                                            s.grad_tol, callback)

    # 4. Frames of the best iterate and of the first guess.
    forward_jit = jax.jit(forward)
    Q, W = boundary(p_best)
    ys = np.asarray(forward_jit(p_best))
    ys_first = np.asarray(forward_jit(jax.tree.map(jnp.zeros_like, p_best)))
    return {
        "t_knots": t_knots, "Q": np.asarray(Q), "WSE": np.asarray(W),
        "Q_first_guess": q_ref, "WSE_first_guess": wse_ref,
        "ts": s.t0 + s.dt_save * np.arange(n_save + 1), "ys": ys, "ys_first_guess": ys_first,
        "history": history, "wall_s": time.perf_counter() - t_start,
    }


def manning_field_modes(
    m: SWEModel, length: float, sd: float, variance: float = FIELD_VARIANCE,
    cells: np.ndarray | None = None,
) -> np.ndarray:
    """Modes of a spatially correlated field of log n (``fit_manning = "field"``).

    The field is delta = log n - log n_assumed, one value per cell, Gaussian with zero mean,
    standard deviation ``sd`` in every cell and a correlation that falls with the distance
    measured through the mesh. Its covariance is that of the solution of

        (1 - length^2 Laplacian) delta = white noise,

    discretized on the cells with zero-gradient walls: C = A^-1 M A^-1, A = M + length^2 K,
    with M the cell areas and K the finite-volume Laplacian (face length over centroid
    distance). C is then scaled to the variance ``sd``^2 in every cell. On a mesh much finer
    than ``length`` the correlation in open water is (r / length) K_1(r / length): about 0.6,
    0.3 and 0.1 at r = 1, 2 and 3 lengths; along a channel narrower than ``length`` it is
    (1 + r / length) exp(-r / length): 0.74, 0.41 and 0.20. Correlation spreads through
    neighbouring cells only: it does not cross a wall or dry land, unlike a function of the
    straight-line distance.

    With C = Phi Lambda Phi^T, the returned modes are L = Phi sqrt(Lambda), largest
    eigenvalues first, so delta = L z with z independent standard normal values. Only the
    modes that hold ``variance`` of the total variance are kept. Their number follows the area
    over ``length``^2, not the mesh, once the cells are a few times smaller than ``length``:
    about 4 times that ratio in a channel narrower than ``length``, and more in open water,
    where the variance falls slowly with the wavenumber (554 modes for 99 % on the Savannah
    reach, 1,306 cells and 128,000 m^2, with a length of 40 m).

    Args:
        m: the model (areas, interior faces and their centroid vectors).
        length: correlation length (m).
        sd: standard deviation of log n (-), e.g. 0.5: n within a factor 1.65 (one sd).
        variance: fraction of the total variance kept (0 to 1].
        cells: optional bool mask [n_cells]: build the field on these cells only (e.g. the
            wet cells of a wetting-and-drying reach, where n matters); faces to the other
            cells act as walls (zero gradient), and the modes are zero on the other cells,
            which keep the assumed n. Default: all cells.

    Returns:
        L, shape [n_cells, n_modes].
    """
    if not length > 0.0 or not sd > 0.0:
        raise ValueError("the correlation length and the standard deviation must be positive")
    keep = np.ones(m.n_cells, bool) if cells is None else np.asarray(cells, dtype=bool)
    if keep.shape != (m.n_cells,) or not keep.any():
        raise ValueError(f"cells must be a non-empty bool mask of shape ({m.n_cells},)")
    n_kept = int(keep.sum())
    if n_kept > FIELD_MAX_CELLS:
        raise ValueError(f"fit_manning = 'field' builds a dense {n_kept} x {n_kept} "
                         f"covariance; it is limited to {FIELD_MAX_CELLS} cells")
    if m.fi_ro is None or m.fi_rr is None:
        raise ValueError("the model has no centroid vectors (fi_ro, fi_rr)")

    # A = M + length^2 K on the kept cells (faces between two kept cells only).
    index = np.full(m.n_cells, -1)
    index[keep] = np.arange(n_kept)
    owner, neighbour = np.asarray(m.fi_o), np.asarray(m.fi_r)
    inside = keep[owner] & keep[neighbour]
    owner, neighbour = index[owner[inside]], index[neighbour[inside]]
    distance = np.linalg.norm(np.asarray(m.fi_ro) - np.asarray(m.fi_rr), axis=1)[inside]
    weight = length**2 * np.asarray(m.fi_L)[inside] / distance
    area = np.asarray(m.area, dtype=float)[keep]
    A = np.diag(area)
    np.add.at(A, (owner, owner), weight)
    np.add.at(A, (neighbour, neighbour), weight)
    np.add.at(A, (owner, neighbour), -weight)
    np.add.at(A, (neighbour, owner), -weight)

    # C = A^-1 M A^-1, scaled to the variance sd^2 in every cell (near a wall the unscaled
    # variance is larger: the zero-gradient condition reflects the correlation).
    A_inv = np.linalg.inv(A)
    C = (A_inv * area) @ A_inv
    scale = sd / np.sqrt(np.diag(C))
    C = C * np.outer(scale, scale)

    # Leading modes, zero on the cells left out.
    values, vectors = np.linalg.eigh(C)
    values, vectors = values[::-1], vectors[:, ::-1]
    kept = np.cumsum(values) / np.sum(values)
    n_modes = min(int(np.searchsorted(kept, variance - 1e-12)) + 1, len(values))
    L = np.zeros((m.n_cells, n_modes))
    L[keep] = vectors[:, :n_modes] * np.sqrt(values[:n_modes])
    return L


def assimilate_steady(
    m: SWEModel,
    obs: Observations,
    *,
    n_iter: int = 30,
    wse_scale: float = 0.01,
    grad_tol: float = 1.0e-8,
    guess: tuple[float | Sequence[float] | np.ndarray, float] | None = None,
    manning: float | Sequence[float] | np.ndarray | None = None,
    fit_manning: bool | str = False,
    manning_reg: float = 1.0e-2,
    manning_bounds: tuple[float, float] | None = None,
    manning_prior: float | None = None,
    manning_length: float | None = None,
    manning_field_cells: np.ndarray | None = None,
    weighting: str = "datum",
    surface_law: str | None = None,
    surface_coefficient: float = 0.85,
    fit_surface: bool = False,
    surface_prior: float | None = None,
    surface_groups: Sequence[int] | np.ndarray | None = None,
    wse_prior: float | None = None,
    q_prior: float | None = None,
    fit_bed: bool = False,
    bed_length: float | None = None,
    bed_sd: float | Sequence[float] | np.ndarray = 0.2,
    bed_reference: Sequence[float] | np.ndarray | None = None,
    stall_tol: float | None = None,
    stall_iters: int = 3,
    grad_rtol: float | None = None,
    newton: NewtonSettings = WARM_NEWTON,
    initial_state: Array | np.ndarray | None = None,
    callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Steady flow from one velocity snapshot and one reading per gauge.

    The unknowns are one discharge per inlet and one stage per exit, and with ``fit_manning``
    Manning's n: one factor on all zones, one value per zone, one value per cell (no zones
    assumed; regularized by the total variation of log n), or a spatially correlated field
    (no zones assumed; n varies smoothly over ``manning_length``). The model is the steady
    state (:func:`hydrograd.solvers.steady.steady_state`; gradients by the implicit function
    theorem, one transposed solve per gradient). The loss is that of :func:`assimilation_loss`
    with one frame.

    Args:
        m: the model (its own Q and WSE values are not used).
        obs: observations with one velocity time and one gauge time (the first of each is used).
        n_iter: L-BFGS iterations.
        wse_scale: stage scale (m) of the exit-stage controls.
        grad_tol: stop when the gradient norm falls below this value.
        guess: first guesses (discharge per inlet (m^3/s): one value for all inlets or one
            per inlet; exit stage (m)); default :func:`first_guess`.
        manning: assumed Manning's n (s/m^(1/3)), one value for all zones or one per zone
            (shape [n_zones], as ``m.n_zone``): the fixed value, or with ``fit_manning`` the
            first guess. Default: the model's own values.
        fit_manning: also fit Manning's n, as n = (assumed n) * exp(p_n): ``True`` or
            ``"uniform"`` for one p_n shared by all zones, ``"zones"`` for one p_n per zone
            (a zone without cells keeps its assumed value), ``"cells"`` for one p_n per cell
            (the zone map is not used, except to spread a per-zone ``manning`` over the cells),
            ``"field"`` for a correlated field: p_n = L z per cell, with L the modes of
            :func:`manning_field_modes` and z the unknowns, one per mode (the zone map is
            used as for ``"cells"``). Nearby cells then change together, so a velocity datum
            informs n over about one ``manning_length`` around it, and cells farther than
            that from any datum keep the assumed n. The loss gains ``sum(z^2)`` (z is standard
            normal under the prior), weighted as the data (divided by n_data with
            ``weighting = "datum"``, by the number of modes with ``"type"``), reported as the
            smoothness term.
        manning_reg: with ``fit_manning = "cells"``, weight of the regularization term
            ``manning_reg * mean over interior faces of sqrt(d^2 + eps^2) - eps``, with d the
            difference of log n between the two cells of a face and eps = 0.01 (a smoothed
            total variation: it favours patches of uniform n with sharp edges). It is
            reported as the smoothness term of the loss.
        manning_bounds: (lowest, highest) Manning's n (s/m^(1/3)) allowed when fitting. The
            fit then uses n = lowest + (highest - lowest) * sigmoid(s_0 + p_n), with s_0 set so
            that p_n = 0 is the assumed n, which must lie strictly inside the bounds. n cannot
            leave the bounds, whatever the optimizer does. Default: no bounds.
        manning_prior: standard deviation of log n around the assumed n (e.g. 0.3: n is
            expected within about 30 % of the assumed value). The loss gains
            ``sum((log n - log n_assumed)^2) / manning_prior^2``, weighted as the data: with
            ``weighting = "datum"`` each fitted n counts as one more datum (divided by
            n_data, the number of velocity components and gauge readings); with ``"type"``
            the prior is a term of its own (divided by the number of fitted n). It is
            reported in the smoothness term of the loss. Default: no prior. With
            ``fit_manning = "field"`` it is instead the standard deviation of the field
            (default 0.5: n within a factor 1.65 of the assumed value).
        manning_length: with ``fit_manning = "field"``, the correlation length (m) of log n
            (required). It should not be shorter than the spacing of the velocity data or
            than a few cells.
        manning_field_cells: with ``fit_manning = "field"``, optional bool mask [n_cells] of
            the cells the field lives on (see :func:`manning_field_modes`); the other cells
            keep the assumed n. Default: all cells.
        weighting: data weighting of the loss, ``"datum"`` or ``"type"``
            (:func:`assimilation_loss`).
        surface_law: ``"log"`` if the velocity data are surface velocities: the model then
            compares its depth-averaged velocity times :func:`log_law_surface_factor` with
            them, with the current Manning's n of each observed cell and the modelled depth
            (the roughness that fits the data also sets the surface-to-mean ratio). Default:
            the data are depth-averaged velocities. ``"fixed"``: surface velocities with a
            fixed depth-averaged / surface ratio ``surface_coefficient``, whatever n and depth.
        surface_coefficient: the ratio of ``surface_law = "fixed"`` (-).
        fit_surface: also fit the depth-averaged / surface ratio (needs ``surface_law``): it
            is multiplied by exp(p_s), one p_s per group of observed cells (e.g. per video),
            so with ``"fixed"`` the fitted coefficient is ``surface_coefficient * exp(p_s)``
            and with ``"log"`` the log-law ratio is scaled by exp(p_s). Q and the ratio trade
            off (the PIV constrain about Q times the ratio), so they are separated only by
            the stage data, the friction and ``surface_prior``.
        surface_prior: standard deviation of p_s around 0 (e.g. 0.1: the ratio within about
            10 % of its assumed value), weighted as the data like ``wse_prior``. Reported in
            the smoothness term. Default: no prior.
        surface_groups: group of each observed cell (integers 0..k-1, shape [n_obs]), one
            p_s per group. Default: one group.
        wse_prior: standard deviation (m) of the exit stage around its first guess (e.g. a
            measured water surface at the exit). The loss gains the mean over the exits of
            ((WSE - first guess) / wse_prior)^2, weighted as the data (``weighting``): with
            ``"datum"`` it counts as one datum per exit (divided by n_data), with ``"type"``
            it is a term of its own like the gauges. Reported in the smoothness term.
            Default: no prior.
        q_prior: standard deviation of the log of the TOTAL discharge (sum over the inlets)
            around the sum of the first guesses (e.g. 0.05 for a discharge measured to about
            5 %, passed as the first guess with ``guess``), weighted as the data like
            ``wse_prior`` (one datum). The split between inlets is left to the data.
            Default: no prior.
        fit_bed: also fit the bed elevation, as a correlated correction to a reference bed:
            zb = zb_ref + L_b z_b per cell, with L_b the modes of
            :func:`manning_field_modes` (correlation length ``bed_length``, standard deviation
            ``bed_sd``) and z_b the unknowns, standard normal under the prior. The loss gains
            ``sum(z_b^2)``, weighted as the data (as the Manning field), reported in the
            smoothness term. The bed enters the steady state (``theta["zb"]``) and the depth
            of the velocity terms; the water surface of the gauges does not depend on it.
            Velocities tell the depth apart from the friction mostly through continuity
            (unit discharge = depth x velocity), so the discharge must be constrained (by
            its first guess and the stage data) for the depth to be.
        bed_length: correlation length (m) of the bed correction (required with ``fit_bed``).
        bed_sd: standard deviation (m) of the bed correction: one value, or one per cell
            (e.g. proportional to the prior depth, so that the bed near the walls, where the
            prior depth is small, moves less and does not rise above the water surface).
        bed_reference: reference (prior) bed per cell (m), shape [n_cells]. Default: the bed
            of the model, ``m.zb``.
        stall_tol, stall_iters: stop when the lowest loss has fallen by less than the
            fraction ``stall_tol`` over the last ``stall_iters`` iterations. Default: no such
            stop.
        grad_rtol: stop when the gradient norm has fallen below this fraction of its value
            at the first guess. Default: no such stop.
        newton: Newton settings of the steady solves of the optimization. The first solve
            starts from the steady state of the first guess, every later one from the state
            of the last accepted iterate. ``NewtonSettings()`` is the cautious default of the
            solver (pseudo-time step from 1 s; about 7 times the Newton steps).
        initial_state: state [3, n_cells] from which the steady state of the first guess is
            computed. Default: water at rest at the gauge reading, which suits a reach with
            little head drop; on a steep reach a level pool leaves the upstream cells dry,
            so pass a wet state there, e.g. a measured water surface at rest.
        callback: called after every iteration with the progress record.

    Returns:
        Dict with ``Q`` [n_in] (m^3/s), ``WSE`` [n_ex] (m), ``surface_scale`` [n_groups]
        (the fitted factor on the surface ratio; None without ``fit_surface``),
        ``manning`` [n_zones]
        (s/m^(1/3)), ``manning_cells`` [n_cells] (the same per cell), ``Q_first_guess``, ``WSE_first_guess``, ``U`` (steady state of the best
        iterate, [3, n_cells]), ``U_first_guess``, ``history`` and ``wall_s``. With
        ``fit_manning`` ``"cells"`` or ``"field"``, ``manning`` is per cell; with ``"field"``
        there is also ``manning_modes``, the number of unknowns of the field. With
        ``fit_bed``: ``zb`` (fitted bed per cell, m), ``zb_reference`` and ``bed_modes``.
    """
    q_ref, wse_ref = first_guess(m, obs) if guess is None else guess
    # One first-guess discharge per inlet (a single value is used for every inlet).
    q_ref = jnp.broadcast_to(jnp.asarray(q_ref, dtype=m.zb.dtype), (m.n_inlets,))
    if fit_bed and bed_length is None:
        raise ValueError("fit_bed needs bed_length")
    if fit_bed:
        zb_ref = m.zb if bed_reference is None else jnp.asarray(bed_reference, dtype=m.zb.dtype)
        if zb_ref.shape != (m.n_cells,):
            raise ValueError(f"bed_reference must have shape ({m.n_cells},)")
        sd_cells = np.broadcast_to(np.asarray(bed_sd, dtype=float), (m.n_cells,))
        if not np.all(sd_cells > 0.0):
            raise ValueError("bed_sd must be positive")
        # Modes of unit variance, then scaled per cell: delta_zb_i = sd_i (L z)_i.
        bed_modes = jnp.asarray(sd_cells[:, None] * manning_field_modes(m, bed_length, 1.0))
    if fit_manning not in (False, True, "uniform", "zones", "cells", "field"):
        raise ValueError("fit_manning must be False, True, 'uniform', 'zones', 'cells' or "
                         "'field'")
    if (fit_manning == "field") != (manning_length is not None):
        raise ValueError("manning_length goes with fit_manning = 'field' (and is required)")
    per_cell = fit_manning in ("cells", "field")
    if surface_law not in (None, "log", "fixed"):
        raise ValueError("surface_law must be None, 'log' or 'fixed'")
    if fit_surface and surface_law is None:
        raise ValueError("fit_surface needs surface_law 'log' or 'fixed'")
    groups = jnp.zeros(len(obs.cells), dtype=int) if surface_groups is None else \
        jnp.asarray(surface_groups, dtype=int)
    if groups.shape != (len(obs.cells),):
        raise ValueError("surface_groups must have one entry per observed cell")
    n_groups = int(groups.max()) + 1 if groups.size else 1
    if weighting not in ("datum", "type"):
        raise ValueError("weighting must be 'datum' or 'type'")
    n_data = 2 * len(obs.cells) + np.size(obs.gauge_cell)

    def weigh_prior(sum_sq: Array, n_terms: int) -> Array:
        """A prior's sum of squares, weighted as the data (see ``weighting``)."""
        return sum_sq / (n_data if weighting == "datum" else n_terms)
    n_base = m.n_zone if manning is None else jnp.broadcast_to(
        jnp.asarray(manning, dtype=m.n_zone.dtype), m.n_zone.shape)
    mat_id = m.mat_id                                    # zone of each cell, for the output
    if per_cell:
        # Every cell becomes its own zone, so that "n_zone" is Manning's n per cell.
        n_base = n_base[m.mat_id]
        m = dataclasses.replace(m, mat_id=jnp.arange(m.n_cells), n_zone=n_base)
    if fit_manning == "field":
        modes = jnp.asarray(manning_field_modes(
            m, manning_length, FIELD_SD if manning_prior is None else manning_prior,
            cells=manning_field_cells))

    if manning_bounds is not None and fit_manning:
        n_low, n_high = manning_bounds
        if not bool(jnp.all((n_base > n_low) & (n_base < n_high))):
            raise ValueError(f"the assumed Manning's n must lie inside manning_bounds "
                             f"{manning_bounds}")
        fraction = (n_base - n_low) / (n_high - n_low)
        logit_base = jnp.log(fraction) - jnp.log1p(-fraction)

    def regularization(p: dict[str, Array]) -> Array:
        """Priors on the exit stage, the discharge, the surface ratio, the bed field and log n,
        and (per-cell n) smoothed total variation of log n over the faces."""
        prior = jnp.zeros(())
        if wse_prior is not None:
            prior = weigh_prior(jnp.sum((wse_scale * p["wse"] / wse_prior) ** 2), m.n_exits)
        if fit_surface and surface_prior is not None:
            prior = prior + weigh_prior(jnp.sum((p["log_surface"] / surface_prior) ** 2),
                                        n_groups)
        if q_prior is not None:
            total = jnp.log(jnp.sum(q_ref * jnp.exp(p["logQ"])) / jnp.sum(q_ref))
            prior = prior + weigh_prior((total / q_prior) ** 2, 1)
        if fit_bed:
            prior = prior + weigh_prior(jnp.sum(p["zb"] ** 2), p["zb"].size)
        if not fit_manning:
            return prior
        if fit_manning == "field":
            return prior + weigh_prior(jnp.sum(p["logn"] ** 2), p["logn"].size)
        log_n = jnp.log(roughness(p))
        if manning_prior is not None:
            prior = prior + weigh_prior(
                jnp.sum((log_n - jnp.log(n_base)) ** 2) / manning_prior**2, log_n.size)
        if fit_manning != "cells":
            return prior
        d = log_n[m.fi_o] - log_n[m.fi_r]
        return prior + manning_reg * jnp.mean(jnp.sqrt(d**2 + 1.0e-4) - 1.0e-2)

    def roughness(p: dict[str, Array]) -> Array:
        """Manning's n per zone (s/m^(1/3)) for the controls p."""
        if not fit_manning:
            return n_base
        p_n = modes @ p["logn"] if fit_manning == "field" else p["logn"]
        if manning_bounds is None:
            return n_base * jnp.exp(p_n)
        return n_low + (n_high - n_low) * jax.nn.sigmoid(logit_base + p_n)
    first = jnp.zeros(1, dtype=int)
    obs_cells = jnp.asarray(obs.cells, dtype=int)
    one = dataclasses.replace(obs, t_vel=obs.t_vel[:1], u=obs.u[:1], v=obs.v[:1],
                              t_gauge=obs.t_gauge[:1], gauge_wse=obs.gauge_wse[:1])

    # Starting point of every steady solve: the steady state of the first guess (computed once,
    # from water at rest at the gauge reading, or from ``initial_state``). It is much closer to
    # the solutions met during the optimization than water at rest, so each solve needs few
    # Newton iterations. The starting point does not enter the gradient (implicit function
    # theorem).
    if initial_state is None:
        U_rest = jnp.zeros((3, m.n_cells)).at[0].set(wse_ref - m.wstill)
    else:
        U_rest = jnp.asarray(initial_state, dtype=m.zb.dtype)
        if U_rest.shape != (3, m.n_cells):
            raise ValueError(f"initial_state must have shape (3, {m.n_cells})")
    first_guess_theta = {"Q": q_ref, "WSE": jnp.full(m.n_exits, wse_ref), "n_zone": n_base}
    if fit_bed:
        first_guess_theta["zb"] = zb_ref
    U_start = steady_state(m, first_guess_theta, U_rest, NewtonSettings())
    if not bool(jnp.all(jnp.isfinite(U_start))):
        U_start = U_rest

    def boundary(p: dict[str, Array]) -> tuple[Array, Array]:
        """Controls -> (Q [n_in] (m^3/s), WSE [n_ex] (m))."""
        return q_ref * jnp.exp(p["logQ"]), wse_ref + wse_scale * p["wse"]

    def bed(p: dict[str, Array]) -> Array:
        """Bed elevation per cell (m) for the controls p."""
        return zb_ref + bed_modes @ p["zb"] if fit_bed else m.zb

    def theta_of(p: dict[str, Array]) -> dict[str, Array]:
        """Model parameters (Q, WSE, n per zone, and the bed with ``fit_bed``) for the
        controls p."""
        Q, W = boundary(p)
        theta = {"Q": Q, "WSE": W, "n_zone": roughness(p)}
        if fit_bed:
            theta["zb"] = bed(p)
        return theta

    def forward(p: dict[str, Array], start: Array = U_start) -> Array:
        """Steady state [3, n_cells] for the controls p, solved from ``start``."""
        return steady_state(m, theta_of(p), start, newton)

    def loss_terms(p: dict[str, Array], start: Array) -> tuple[Array, tuple[Any, Array]]:
        """Total loss, its (velocity, gauge, regularization) terms and the steady state."""
        surface_n = None if surface_law != "log" else jnp.broadcast_to(
            roughness(p), m.n_zone.shape)[m.mat_id][obs_cells]
        U = forward(p, start)
        vel, gauge = assimilation_loss(
            m, U[None], one, first, first, weighting, surface_n,
            surface_coefficient if surface_law == "fixed" else None,
            jnp.exp(p["log_surface"])[groups] if fit_surface else None,
            m.wstill - bed(p) if fit_bed else None)
        reg = regularization(p)
        total = vel + gauge + reg
        # A solve that did not converge is a failed point (see UNCONVERGED_FACTOR).
        residual = jax.lax.stop_gradient(jnp.max(jnp.abs(rhs(m, theta_of(p), U))))
        converged = residual <= UNCONVERGED_FACTOR * newton.tol
        total = jnp.where(jnp.isfinite(total) & converged, total, FAILED_LOSS)
        return total, ((vel, gauge, reg), U)

    p0 = {"logQ": jnp.zeros(m.n_inlets), "wse": jnp.zeros(m.n_exits)}
    if fit_manning == "field":
        p0["logn"] = jnp.zeros(modes.shape[1])
    elif fit_manning:
        p0["logn"] = jnp.zeros(m.n_zone.shape if fit_manning in ("zones", "cells") else ())
    if fit_surface:
        p0["log_surface"] = jnp.zeros(n_groups)
    if fit_bed:
        p0["zb"] = jnp.zeros(bed_modes.shape[1])

    def extras(p: dict[str, Array]) -> dict[str, Any]:
        """Current Manning's n for the progress record (per-cell n: its range only)."""
        n = np.asarray(roughness(p))
        out = {"surface_scale": np.exp(np.asarray(p["log_surface"])).tolist()} \
            if fit_surface else {}
        if fit_bed:
            change = np.asarray(bed(p) - zb_ref)
            out["bed_change_range"] = [float(change.min()), float(change.max())]
        if per_cell:
            return {**out, "manning_range": [float(n.min()), float(n.max())]}
        return {**out, "manning": n.tolist()}

    p_best, history, t_start, U_best = _minimize(
        loss_terms, boundary, p0, n_iter, grad_tol, callback, extras, start=U_start,
        stall_tol=stall_tol, stall_iters=stall_iters, grad_rtol=grad_rtol)

    forward_jit = jax.jit(forward)
    Q, W = boundary(p_best)
    field = {"manning_modes": int(modes.shape[1])} if fit_manning == "field" else {}
    if fit_bed:
        field.update(zb=np.asarray(bed(p_best)), zb_reference=np.asarray(zb_ref),
                     bed_modes=int(bed_modes.shape[1]))
    return {
        **field,
        "Q": np.asarray(Q), "WSE": np.asarray(W), "manning": np.asarray(roughness(p_best)),
        "manning_cells": np.asarray(roughness(p_best))[np.asarray(
            m.mat_id if per_cell else mat_id)],
        "surface_scale": np.exp(np.asarray(p_best["log_surface"])) if fit_surface else None,
        "Q_first_guess": np.asarray(q_ref), "WSE_first_guess": wse_ref,
        "U": np.asarray(forward_jit(p_best) if U_best is None else U_best),
        "U_first_guess": np.asarray(forward_jit(jax.tree.map(jnp.zeros_like, p_best))),
        "history": history, "wall_s": time.perf_counter() - t_start,
    }


# ----------------------------------------------------------------------
# Errors against a known truth
# ----------------------------------------------------------------------
def field_errors(
    m: SWEModel, ys: np.ndarray, ys_truth: np.ndarray, cells: np.ndarray,
    m_truth: SWEModel | None = None,
) -> dict[str, float]:
    """Errors of reconstructed frames against truth frames at the same times.

    Args:
        m: the model.
        ys: reconstructed frames, shape [n_frames, 3, n_cells].
        ys_truth: truth frames, same shape.
        cells: cells with velocity observations (to split observed / unobserved cells).
        m_truth: the model of the truth frames, if it differs from ``m`` (e.g. another bed
            on the same mesh). Default: ``m``.

    Returns:
        RMSE over all frames and cells of u, v, the velocity vector (``rmse_U``, m/s) and
        the depth (``rmse_h``, m); ``rmse_U_observed`` / ``rmse_U_unobserved`` over the
        observed / unobserved cells (NaN if that set is empty); ``rel_U``: ``rmse_U`` over
        the truth RMS speed; ``rmse_h_mm``.
    """
    h, u, v = (np.asarray(a) for a in velocities(m, jnp.asarray(ys)))
    ht, ut, vt = (np.asarray(a) for a in velocities(m if m_truth is None else m_truth,
                                                    jnp.asarray(ys_truth)))
    err2 = (u - ut) ** 2 + (v - vt) ** 2                 # squared vector error, [n_frames, n]

    observed = np.zeros(m.n_cells, dtype=bool)
    observed[np.asarray(cells, dtype=int)] = True

    def rms(values: np.ndarray) -> float:
        """Root mean of ``values`` (NaN if empty)."""
        return float(np.sqrt(np.mean(values))) if values.size else float("nan")

    return {
        "rmse_u": rms((u - ut) ** 2),
        "rmse_v": rms((v - vt) ** 2),
        "rmse_U": rms(err2),
        "rmse_U_observed": rms(err2[:, observed]),
        "rmse_U_unobserved": rms(err2[:, ~observed]),
        "rel_U": rms(err2) / rms(ut**2 + vt**2),
        "rmse_h": rms((h - ht) ** 2),
        "rmse_h_mm": 1000.0 * rms((h - ht) ** 2),
    }
