"""Data assimilation from sparse velocities and one stage gauge (``apps.assimilation``).

The test channel is 200 m x 20 m (flat bed, n = 0.03, 20 x 4 quads) with an inlet-Q boundary
and an exit-H boundary, run with the implicit scheme over 120 s. The truth has an inflow pulse
(10 -> 16 -> 10 m^3/s) and a slowly rising exit stage (1.00 -> 1.03 m).

What is checked:
- ``select_cells``: a fraction, a number of cells, explicit points and a field-of-view box
  return the expected cells.
- ``sample_observations`` returns the truth velocities and gauge stage at the requested times,
  and the loss of the truth frames is zero.
- Reverse-mode gradients of the loss with respect to one discharge knot and one exit-stage knot
  match central finite differences to 1e-3 (relative). This is also the first check of the
  exit-stage series gradient.
- Slow: from velocities at 10 % of the cells and one gauge, 40 L-BFGS iterations from the
  data-only first guess recover the hydrograph to 0.5 m^3/s (pulse height 6 m^3/s) and the
  exit stage to 10 mm (rise 30 mm) (RMSE at the knots), and cut the velocity error of the whole
  field to less than a quarter of the first guess's. L-BFGS is still converging at that point
  (inflow and exit stage trade off in this short channel), hence the loose bounds.
- Surface velocities with the log-law ratio: the ratio is 1 / 0.844 for n = 0.03 and h = 3.6 m;
  the loss of the truth frames is zero when the data are the truth times the ratio, and above
  1 when they are taken as depth-averaged.
- Slow: a steady fit of Q, exit stage and one n to surface velocities and two gauges recovers
  Q to 1 % and n to 5 % from a first guess of n 33 % too high, where the same fit with the
  depth-averaged operator (surface velocities taken as depth-averaged) is more than 10 % too
  high in Q.
- ``manning_field_modes`` (correlated field of log n, 200 m x 20 m channel, length 30 m):
  every cell has the variance sd^2 to 4 %; the correlation along the channel is
  (1 + r / length) exp(-r / length) to 0.05; two cells 2.5 m apart are correlated above 0.95,
  and below 0.1 with a wall between them; the number of modes is the same to 3 on a mesh
  twice as fine. ``fit_manning = "field"`` without a length is an error.
- Slow: a smooth n field (0.016 to 0.057) in a 200 m x 60 m channel, from velocities with
  3 cm/s noise at 15 % of the cells and three gauges, 80 iterations from n = 0.03. With
  ``fit_manning = "field"`` (length 20 m) the RMS error of log n at the cells without data is
  less than half the first guess's and less than 0.8 times that of ``"cells"`` (measured:
  0.129 against 0.194, first guess 0.339).
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import hydrograd  # noqa: F401
from hydrograd.apps.assimilation import (
    AssimilationSettings,
    assimilate,
    assimilate_steady,
    assimilation_loss,
    field_errors,
    log_law_surface_factor,
    make_problem,
    manning_field_modes,
    sample_observations,
    select_cells,
    velocities,
)
from hydrograd.apps.setup import setup_case
from hydrograd.io.control import read_control
from hydrograd.io.synthetic import write_channel_case
from hydrograd.solvers.implicit import ImplicitSettings, solve_implicit
from hydrograd.solvers.steady import NewtonSettings, steady_state

T_END = 120.0                                        # window length (s)
T_KNOTS = np.arange(0.0, T_END + 1.0, 20.0)          # knot times (s)
Q_TRUE = np.array([10.0, 10.0, 16.0, 13.0, 10.0, 10.0, 10.0])   # inlet discharge (m^3/s)
WSE_TRUE = np.linspace(1.00, 1.03, len(T_KNOTS))     # exit stage (m)
DT = 2.0                                             # implicit step and frame interval (s)


def _truth(tmp_path):
    """Set up the channel and run the truth.

    Returns:
        (case, frame times (s) [61], frames [61, 3, n_cells]); the truth starts from the
        steady state of the first-knot boundary values.
    """
    write_channel_case(tmp_path, 20, 4, length=200.0, width=20.0, slope=0.0, bump=0.0,
                       n_manning=0.03, wse_out=1.0, t_end=T_END,
                       Q_series=(T_KNOTS, Q_TRUE), WSE_series=(T_KNOTS, WSE_TRUE))
    case = setup_case(read_control(tmp_path / "run_control.json"))
    m = case.model
    start = steady_state(m, {"Q": jnp.asarray(Q_TRUE[:1]), "WSE": jnp.asarray(WSE_TRUE[:1])},
                         case.U0, NewtonSettings())
    settings = ImplicitSettings(0.0, T_END, DT, theta=0.5, n_save=int(T_END / DT))
    ts, ys = solve_implicit(m, {}, start, settings)
    return case, np.asarray(ts), np.asarray(ys)


def _settings(**changes) -> AssimilationSettings:
    """Assimilation settings on the truth's time grid and knots."""
    base = AssimilationSettings(0.0, T_END, dt=DT, dt_save=DT, dt_knot=20.0, smooth_weight=0.0)
    return dataclasses.replace(base, **changes)


def test_select_cells(tmp_path) -> None:
    """Fraction, count, points and field-of-view selections."""
    write_channel_case(tmp_path, 20, 4, length=200.0, width=20.0)
    mesh = setup_case(read_control(tmp_path / "run_control.json")).mesh
    x = np.asarray(mesh.centroid)[:, 0]

    # Fraction and count of all 80 cells; the same seed gives the same cells.
    assert len(select_cells(mesh, fraction=1.0)) == 80
    assert len(select_cells(mesh, fraction=0.25, seed=1)) == 20
    np.testing.assert_array_equal(select_cells(mesh, n_points=7, seed=3),
                                  select_cells(mesh, n_points=7, seed=3))
    assert len(select_cells(mesh, n_points=0)) == 0

    # Field of view x in [50, 100]: 5 columns x 4 rows; a fraction applies inside it.
    in_view = select_cells(mesh, fraction=1.0, fov=(50.0, 100.0, 0.0, 20.0))
    assert len(in_view) == 20 and x[in_view].min() > 50.0 and x[in_view].max() < 100.0
    half = select_cells(mesh, fraction=0.5, fov=(50.0, 100.0, 0.0, 20.0))
    assert len(half) == 10 and set(half) <= set(in_view)

    # Points: the cell that contains each point; a point outside the mesh is dropped.
    cells = select_cells(mesh, points=np.array([[5.0, 2.5], [5.5, 2.0], [195.0, 17.5], [-5.0, 1.0]]))
    assert len(cells) == 2
    np.testing.assert_allclose(np.asarray(mesh.centroid)[cells], [[5.0, 2.5], [195.0, 17.5]])

    with pytest.raises(ValueError):
        select_cells(mesh, fraction=0.5, n_points=3)


def test_observations_and_loss_gradient(tmp_path) -> None:
    """Sampling returns the truth; zero loss at the truth; gradients vs finite differences."""
    case, ts, ys = _truth(tmp_path)
    m, mesh = case.model, case.mesh

    # Observations: 8 cells every 10 s, gauge at (150, 2.5) m every frame.
    cells = select_cells(mesh, n_points=8, seed=0)
    t_vel = np.arange(0.0, T_END + 1.0, 10.0)
    obs = sample_observations(m, mesh, ts, ys, cells, t_vel, (150.0, 2.5))
    _, u, _ = velocities(m, jnp.asarray(ys))
    np.testing.assert_allclose(obs.u, np.asarray(u)[::5][:, cells])
    assert np.asarray(mesh.centroid)[obs.gauge_cell].tolist() == [155.0, 2.5]
    np.testing.assert_allclose(obs.gauge_wse, ys[:, 0, obs.gauge_cell] + 1.0)

    # Save / load round trip.
    obs.save(tmp_path / "obs.npz")
    again = type(obs).load(tmp_path / "obs.npz")
    np.testing.assert_array_equal(again.v, obs.v)
    assert again.gauge_cell == obs.gauge_cell and again.sigma_u == obs.sigma_u

    # The truth frames have zero misfit.
    s = _settings()
    vel, gauge = assimilation_loss(m, jnp.asarray(ys), obs, jnp.asarray(s.frame_index(obs.t_vel)),
                                   jnp.asarray(s.frame_index(obs.t_gauge)))
    assert float(vel) == 0.0 and float(gauge) == 0.0

    # Gradient at perturbed controls (first guess 9 m^3/s and 1.01 m) vs central FD.
    problem = make_problem(m, obs, s, guess=(9.0, 1.01))
    rng = np.random.default_rng(0)
    p = {key: jnp.asarray(0.1 * rng.normal(size=value.shape)) for key, value in problem.p0.items()}

    def loss(p):
        """Total loss for the controls p."""
        return problem.loss_terms(p)[0]

    gradient = jax.jit(jax.grad(loss))(p)
    loss_jit = jax.jit(loss)
    step = 1e-5
    for key, knot in (("logQ", 0), ("logQ", 2), ("wse", 0), ("wse", 3)):
        bump = jnp.zeros_like(p[key]).at[0, knot].set(step)
        fd = (float(loss_jit({**p, key: p[key] + bump}))
              - float(loss_jit({**p, key: p[key] - bump}))) / (2 * step)
        value = float(gradient[key][0, knot])
        assert abs(value - fd) <= 1e-3 * abs(fd), (key, knot, value, fd)


def _surface_truth(tmp_path):
    """Steady channel flow (12 m^3/s, exit stage 1 m, n = 0.03) seen as surface velocities.

    Returns:
        (model, frame [1, 3, n_cells], observations with log-law surface velocities at the
        cells of two columns and gauges near both ends, n at the observed cells).
    """
    write_channel_case(tmp_path, 20, 4, length=200.0, width=20.0, slope=0.0, bump=0.0,
                       n_manning=0.03, wse_out=1.0, t_end=T_END)
    case = setup_case(read_control(tmp_path / "run_control.json"))
    m, mesh = case.model, case.mesh
    truth = steady_state(m, {"Q": jnp.asarray([12.0]), "WSE": jnp.asarray([1.0])}, case.U0,
                         NewtonSettings())
    frames = np.asarray(truth)[None]

    # Surface velocities at all cells of two columns; gauges near both ends.
    x = np.asarray(mesh.centroid)[:, 0]
    cells = np.flatnonzero((x > 90.0) & (x < 110.0))
    obs = sample_observations(m, mesh, np.zeros(1), frames, cells, np.zeros(1),
                              [[25.0, 2.5], [175.0, 2.5]])
    h, _, _ = velocities(m, jnp.asarray(frames))
    n_cells = jnp.full(len(cells), 0.03)
    ratio = np.asarray(log_law_surface_factor(n_cells, h[0, cells], m.g))
    assert 1.2 < ratio.mean() < 1.3                      # depth about 1 m: coefficient about 0.8
    return m, frames, dataclasses.replace(obs, u=obs.u * ratio, v=obs.v * ratio), n_cells


def test_surface_velocity_log_law(tmp_path) -> None:
    """Log-law surface operator: its value, and zero loss at the truth."""
    np.testing.assert_allclose(1.0 / float(log_law_surface_factor(0.03, 3.6)), 0.844, atol=5e-4)
    m, frames, surface, n_cells = _surface_truth(tmp_path)
    first = jnp.zeros(1, dtype=int)
    vel, gauge = assimilation_loss(m, jnp.asarray(frames), surface, first, first,
                                   surface_n=n_cells)
    assert float(vel) < 1e-20 and float(gauge) == 0.0
    # Taken as depth-averaged velocities, the same data do not fit.
    assert float(assimilation_loss(m, jnp.asarray(frames), surface, first, first)[0]) > 1.0


@pytest.mark.slow
def test_surface_velocity_log_law_fit(tmp_path) -> None:
    """Steady fit of Q, exit stage and n from n = 0.04 to surface velocities and two gauges."""
    m, _, surface, _ = _surface_truth(tmp_path)
    # With the log law, and taking the surface velocities as depth-averaged ones.
    fit = assimilate_steady(m, surface, n_iter=30, manning=0.04, fit_manning=True,
                            surface_law="log")
    assert abs(fit["Q"][0] - 12.0) < 0.12, fit["Q"]
    assert abs(fit["manning"][0] - 0.03) < 0.0015, fit["manning"]
    plain = assimilate_steady(m, surface, n_iter=30, manning=0.04, fit_manning=True)
    assert plain["Q"][0] > 13.2, plain["Q"]


@pytest.mark.slow
def test_assimilation_recovers_boundaries_and_field(tmp_path) -> None:
    """10 % velocity cells + 1 gauge -> hydrograph, exit stage and the whole velocity field."""
    case, ts, ys = _truth(tmp_path)
    m, mesh = case.model, case.mesh
    cells = select_cells(mesh, fraction=0.1, seed=0)
    obs = sample_observations(m, mesh, ts, ys, cells, np.arange(0.0, T_END + 1.0, 10.0),
                              (150.0, 2.5))

    result = assimilate(m, obs, _settings(n_iter=40))
    errors = field_errors(m, result["ys"], ys, cells)
    q_rmse = float(np.sqrt(np.mean((result["Q"][0] - Q_TRUE) ** 2)))
    wse_rmse = float(np.sqrt(np.mean((result["WSE"][0] - WSE_TRUE) ** 2)))
    first = field_errors(m, result["ys_first_guess"], ys, cells)
    print(f"Q RMSE {q_rmse:.3f} m^3/s, exit stage RMSE {1000 * wse_rmse:.2f} mm, velocity RMSE "
          f"{100 * errors['rmse_U']:.3f} cm/s (first guess {100 * first['rmse_U']:.3f} cm/s)")
    assert q_rmse < 0.5, q_rmse
    assert wse_rmse < 1e-2, wse_rmse
    assert errors["rmse_U"] < 0.25 * first["rmse_U"], (errors, first)


def _channel(tmp_path, nx: int, ny: int, width: float = 20.0):
    """A 200 m long flat channel of ``nx`` x ``ny`` quads (n = 0.03, exit stage 1 m)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    write_channel_case(tmp_path, nx, ny, length=200.0, width=width, slope=0.0, bump=0.0,
                       n_manning=0.03, wse_out=1.0, t_end=T_END)
    return setup_case(read_control(tmp_path / "run_control.json"))


def test_manning_field_modes(tmp_path) -> None:
    """Correlated field of log n: variance, correlation with distance, walls, mode count."""
    case = _channel(tmp_path / "fine", 40, 8)            # cells of 5 m x 2.5 m
    m = case.model
    x, y = np.asarray(case.mesh.centroid).T
    length, sd = 30.0, 0.5
    modes = manning_field_modes(m, length, sd)
    cov = modes @ modes.T

    # Every cell has the variance sd^2, less the 1 % of the variance in the dropped modes.
    np.testing.assert_allclose(np.diag(cov), sd**2, rtol=0.04)
    assert np.all(np.diag(cov) <= sd**2 * (1 + 1e-9))

    def correlation(i: int, j: int, c: np.ndarray = cov) -> float:
        """Correlation of the field between cells i and j."""
        return float(c[i, j] / np.sqrt(c[i, i] * c[j, j]))

    def cell(x0: float, y0: float) -> int:
        """The cell with its centroid nearest to (x0, y0) (m)."""
        return int(np.argmin((x - x0) ** 2 + (y - y0) ** 2))

    # Along a channel narrower than the length: (1 + r / length) exp(-r / length).
    start = cell(52.5, 8.75)
    for lengths in (1.0, 2.0, 3.0):
        expected = (1.0 + lengths) * np.exp(-lengths)
        found = correlation(start, cell(52.5 + lengths * length, 8.75))
        assert abs(found - expected) < 0.05, (lengths, found, expected)

    # A wall along the channel axis from x = 0 to 150 m (its faces removed): the two cells
    # across it at x = 52.5 m, 2.5 m apart, are joined only around its end, 100 m away.
    owner, neighbour = np.asarray(m.fi_o), np.asarray(m.fi_r)
    crosses = ((y[owner] - 10.0) * (y[neighbour] - 10.0) < 0.0) & (x[owner] < 150.0)
    assert crosses.sum() == 30
    keep = jnp.asarray(~crosses)
    walled = dataclasses.replace(m, fi_o=m.fi_o[keep], fi_r=m.fi_r[keep], fi_L=m.fi_L[keep],
                                 fi_ro=m.fi_ro[keep], fi_rr=m.fi_rr[keep])
    modes_walled = manning_field_modes(walled, length, sd)
    below, above = cell(52.5, 8.75), cell(52.5, 11.25)
    assert correlation(below, above) > 0.95
    assert correlation(below, above, modes_walled @ modes_walled.T) < 0.1

    # The number of modes follows the length, not the mesh.
    coarse = manning_field_modes(_channel(tmp_path / "coarse", 20, 4).model, length, sd)
    assert modes.shape[1] < 25 and abs(modes.shape[1] - coarse.shape[1]) <= 3
    assert manning_field_modes(m, 2 * length, sd).shape[1] < modes.shape[1]

    # A fraction of the variance kept: fewer modes.
    assert manning_field_modes(m, length, sd, variance=0.9).shape[1] < modes.shape[1]
    with pytest.raises(ValueError, match="positive"):
        manning_field_modes(m, 0.0, sd)


def test_manning_field_modes_on_a_subset_of_cells(tmp_path) -> None:
    """A field on a subset of cells (e.g. the wet cells): zero outside, sd^2 inside, and the
    subset's edge acts as a wall; a mask of all cells gives the full field."""
    case = _channel(tmp_path / "fine", 40, 8)
    m = case.model
    x, y = np.asarray(case.mesh.centroid).T
    length, sd = 30.0, 0.5
    np.testing.assert_allclose(manning_field_modes(m, length, sd, cells=np.ones(m.n_cells, bool)),
                               manning_field_modes(m, length, sd))
    # Left out: a dry bank strip (y > 15 m) and a dry island in the middle of the channel.
    left_out = (y > 15.0) | ((np.abs(x - 200.0) < 20.0) & (np.abs(y - 7.5) < 5.0))
    modes = manning_field_modes(m, length, sd, cells=~left_out)
    assert np.all(modes[left_out] == 0.0)
    cov = modes @ modes.T
    np.testing.assert_allclose(np.diag(cov)[~left_out], sd**2, rtol=0.04)
    with pytest.raises(ValueError, match="mask"):
        manning_field_modes(m, length, sd, cells=np.zeros(m.n_cells, bool))


def test_manning_field_arguments(tmp_path) -> None:
    """``fit_manning = "field"`` needs a length, and the length needs ``"field"``."""
    m, _, surface, _ = _surface_truth(tmp_path)
    with pytest.raises(ValueError, match="manning_length"):
        assimilate_steady(m, surface, fit_manning="field")
    with pytest.raises(ValueError, match="manning_length"):
        assimilate_steady(m, surface, fit_manning="cells", manning_length=30.0)


@pytest.mark.slow
def test_manning_field_fit(tmp_path) -> None:
    """A smooth n field from noisy velocities at 15 % of the cells: "field" against "cells"."""
    case = _channel(tmp_path, 20, 6, width=60.0)         # cells of 10 m x 10 m
    m, mesh = case.model, case.mesh
    x, y = np.asarray(mesh.centroid).T
    n_true = 0.03 * np.exp(0.4 * np.sin(2 * np.pi * x / 200.0) + 0.25 * np.cos(np.pi * y / 60.0))
    m_true = dataclasses.replace(m, mat_id=jnp.arange(m.n_cells), n_zone=jnp.asarray(n_true))
    truth = steady_state(m_true, {"Q": jnp.asarray([36.0]), "WSE": jnp.asarray([1.0])},
                         case.U0, NewtonSettings())

    # Velocities at 18 cells with 3 cm/s noise (speeds about 0.6 m/s), three gauges (1 mm).
    cells = select_cells(mesh, fraction=0.15, seed=0)
    obs = sample_observations(m_true, mesh, np.zeros(1), np.asarray(truth)[None], cells,
                              np.zeros(1), [[25.0, 5.0], [100.0, 35.0], [175.0, 55.0]],
                              noise_u=0.03, noise_wse=0.001, seed=0)
    unobserved = np.ones(m.n_cells, dtype=bool)
    unobserved[cells] = False

    def error(fit: dict) -> float:
        """RMS error of log n over the cells without velocity data."""
        return float(np.sqrt(np.mean(np.log(fit["manning_cells"] / n_true)[unobserved] ** 2)))

    first = float(np.sqrt(np.mean(np.log(0.03 / n_true)[unobserved] ** 2)))
    field = assimilate_steady(m, obs, n_iter=80, manning=0.03, fit_manning="field",
                              manning_length=20.0)
    per_cell = assimilate_steady(m, obs, n_iter=80, manning=0.03, fit_manning="cells")
    print(f"log n error at unobserved cells: first guess {first:.3f}, field {error(field):.3f} "
          f"({field['manning_modes']} modes), cells {error(per_cell):.3f}")

    # The fitted field is a combination of the modes.
    modes = manning_field_modes(m, 20.0, 0.5)
    assert field["manning_modes"] == modes.shape[1] < m.n_cells
    delta = np.log(field["manning"] / 0.03)
    z = np.linalg.lstsq(modes, delta, rcond=None)[0]
    np.testing.assert_allclose(modes @ z, delta, atol=1e-8)

    assert error(field) < 0.5 * first, (error(field), first)
    assert error(field) < 0.8 * error(per_cell), (error(field), error(per_cell))


def test_bed_field_arguments(tmp_path) -> None:
    """``fit_bed`` needs a correlation length, a reference of the right shape, a positive sd."""
    m, _, surface, _ = _surface_truth(tmp_path)
    with pytest.raises(ValueError, match="bed_length"):
        assimilate_steady(m, surface, fit_bed=True)
    with pytest.raises(ValueError, match="bed_reference"):
        assimilate_steady(m, surface, fit_bed=True, bed_length=30.0, bed_reference=[0.0])
    with pytest.raises(ValueError, match="bed_sd"):
        assimilate_steady(m, surface, fit_bed=True, bed_length=30.0, bed_sd=0.0)


def _bed_twin(tmp_path):
    """Flat 200 m x 60 m channel (model bed 0) whose true bed has a pool and a bar.

    Returns:
        (model, mesh, true bed per cell, observations: velocities with 2 cm/s noise at 30 %
        of the cells and three gauges with 2 mm noise).
    """
    case = _channel(tmp_path, 20, 6, width=60.0)         # cells of 10 m x 10 m
    m, mesh = case.model, case.mesh
    x, y = np.asarray(mesh.centroid).T
    zb_true = (-0.3 * np.exp(-((x - 70.0) ** 2 + (y - 20.0) ** 2) / (2 * 25.0**2))
               + 0.25 * np.exp(-((x - 140.0) ** 2 + (y - 40.0) ** 2) / (2 * 25.0**2)))
    truth = steady_state(m, {"Q": jnp.asarray([36.0]), "WSE": jnp.asarray([1.0]),
                             "zb": jnp.asarray(zb_true)}, case.U0, NewtonSettings())
    m_true = dataclasses.replace(m, zb=jnp.asarray(zb_true),
                                 hstill=m.wstill - jnp.asarray(zb_true))
    cells = select_cells(mesh, fraction=0.3, seed=1)
    obs = sample_observations(m_true, mesh, np.zeros(1), np.asarray(truth)[None], cells,
                              np.zeros(1), [[25.0, 5.0], [100.0, 35.0], [175.0, 55.0]],
                              noise_u=0.02, noise_wse=0.002, seed=0)
    return m, mesh, zb_true, obs


def test_bed_field_loss_uses_bed(tmp_path) -> None:
    """The velocity term with ``hstill`` of the true bed is at the noise level, with the
    model's flat bed it is not; the gauge term does not depend on the bed."""
    m, _, zb_true, obs = _bed_twin(tmp_path)
    truth = steady_state(m, {"Q": jnp.asarray([36.0]), "WSE": jnp.asarray([1.0]),
                             "zb": jnp.asarray(zb_true)}, jnp.zeros((3, m.n_cells)).at[0].set(
                                 1.0 - m.wstill), NewtonSettings())
    first = jnp.zeros(1, dtype=int)
    right = assimilation_loss(m, truth[None], obs, first, first,
                              hstill=m.wstill - jnp.asarray(zb_true))
    wrong = assimilation_loss(m, truth[None], obs, first, first)
    assert float(right[0]) < 0.5 * float(wrong[0]), (right, wrong)
    assert float(right[1]) == pytest.approx(float(wrong[1]))


@pytest.mark.slow
def test_bed_field_fit(tmp_path) -> None:
    """The bed from velocities and gauges, with a measured discharge (prior 3 %)."""
    m, mesh, zb_true, obs = _bed_twin(tmp_path)
    fit = assimilate_steady(m, obs, n_iter=80, guess=(36.0 * 1.02, 1.0), q_prior=0.03,
                            fit_bed=True, bed_length=30.0, bed_sd=0.3)
    first = float(np.sqrt(np.mean(zb_true**2)))
    error = float(np.sqrt(np.mean((fit["zb"] - zb_true) ** 2)))
    print(f"bed RMSE: flat first guess {first:.3f} m, fitted {error:.3f} m "
          f"({fit['bed_modes']} modes); Q {fit['Q'][0]:.2f} m^3/s")
    assert fit["zb"].shape == (m.n_cells,)
    np.testing.assert_allclose(fit["zb_reference"], 0.0)
    assert error < 0.4 * first, (error, first)
    assert abs(fit["Q"][0] - 36.0) < 1.0, fit["Q"]


def test_minimize_stops_on_relative_gradient() -> None:
    """grad_rtol stops L-BFGS once |grad| <= grad_rtol x |grad at the first iterate|.

    An ill-scaled quadratic (curvatures 1 and 1e4): the run must stop for that reason,
    before the iteration cap, with the gradient below the threshold, and not one iteration
    before it got there.
    """
    from hydrograd.apps.assimilation import _minimize

    def loss_terms(p):
        x = p["x"]
        total = (x[0] - 1.0) ** 2 + 1e4 * (x[1] + 2.0) ** 2
        return total, (total, jnp.asarray(0.0), jnp.asarray(0.0))

    def boundary(p):
        return p["x"][:1], p["x"][1:]

    rtol = 1e-6
    _, history, _, _ = _minimize(loss_terms, boundary, {"x": jnp.asarray([3.0, 1.0])}, 100,
                                 1e-300, None, grad_rtol=rtol)
    g0 = history[0]["grad_norm"]
    assert history[-1]["stop"].startswith("gradient fell below")
    assert len(history) < 101
    assert history[-1]["grad_norm"] <= rtol * g0
    assert all(r["grad_norm"] > rtol * g0 for r in history[:-1])


def test_minimize_stops_on_blown_up_gradient() -> None:
    """A finite but blown-up gradient (norm > GRAD_BLOWUP_FACTOR x the first) stops L-BFGS.

    Loss x^2 plus a term of value ~1e-12 whose derivative is ~1e8 x larger than the first
    gradient wherever x < 0.5 (a stand-in for the IFT gradient of a nearly singular steady
    state). The first step goes towards x = 0; the run must stop there and not step on.
    """
    from hydrograd.apps.assimilation import GRAD_BLOWUP_FACTOR, _minimize

    def loss_terms(p):
        x = p["x"][0]
        spike = jnp.where(x < 0.5, 1e-12 * jnp.sin(1e21 * x), 0.0)
        total = x * x + spike
        return total, (total, jnp.asarray(0.0), jnp.asarray(0.0))

    def boundary(p):
        return p["x"], p["x"]

    _, history, _, _ = _minimize(loss_terms, boundary, {"x": jnp.asarray([1.0])}, 10, 1e-12,
                                 None)
    assert history[-1]["stop"] == "non-finite or blown-up gradient"
    assert history[-1]["grad_norm"] > GRAD_BLOWUP_FACTOR * history[0]["grad_norm"]
    assert len(history) <= 3
