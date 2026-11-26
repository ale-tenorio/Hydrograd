"""Wet/dry scheme (hydrostatic reconstruction + HLLC, SSPRK3): exact solutions and invariants.

What is checked:
- 1D dam break on a flat frictionless bed (h_L = 1 m, x0 = 500 m, t = 60 s) against the exact
  Stoker (wet downstream, h_R = 0.1 m) and Ritter (dry downstream, h_R = 0) solutions:
  h >= 0 (to -1e-12 m), mass conserved to 1e-10 (relative), mean absolute depth error below
  4 mm. For Ritter, the wet front (h > 1 mm) is within 50 m of the exact position; for Stoker,
  no expansion shock at the sonic point (max error below 2 cm within 30 m of x0).
- Lake at rest over an emerged island: the residual vanishes to 1e-12 (well balanced across
  wet/dry fronts).
- (slow) Gradient of a weighted depth sum with respect to a hydrograph knot while floodplain
  cells wet up, vs a central finite difference (relative 1e-3). The CFL step choice is not
  differentiated.
- Steady IFT gradient (reverse mode and ``steady_jacobian``) with respect to Manning's n in
  a channel with an emerged bank (dry cells held fixed): finite, and equal to a central
  finite difference to 1e-6 (relative). Without the dry-cell rule J is singular (NaN).
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import hydrograd  # noqa: F401
from hydrograd.apps.setup import setup_case
from hydrograd.io.control import read_control
from hydrograd.io.synthetic import write_channel_case
from hydrograd.physics.rhs import rhs
from hydrograd.solvers.ode import solve_swe
from hydrograd.solvers.steady import (
    NewtonSettings,
    newton_solve,
    steady_jacobian,
    steady_state,
)
from hydrograd.validation.dambreak import dam_break

T = 60.0  # dam-break end time (s)


def _dam_break_case(tmp_path, h_r: float):
    """1000 m x 10 m frictionless channel with walls; 1 m depth left of x = 500 m, h_r right.

    Args:
        tmp_path: folder where the synthetic case is written.
        h_r: initial downstream depth (m); 0 gives a dry bed.

    Returns:
        The set-up case (SSPRK3, t_end = T).
    """

    def initial_wse(x, y):
        """Initial WSE (m): 1 m upstream of the dam at x = 500 m, h_r downstream."""
        return np.where(x < 500.0, 1.0, h_r)

    write_channel_case(
        tmp_path,
        1000,
        2,
        length=1000.0,
        width=10.0,
        slope=0.0,
        bump=0.0,
        n_manning=0.0,
        inlet="WALL",
        outlet="WALL",
        wse_out=h_r,
        wstill=0.5,
        t_end=T,
        dt=0.05,
        solver="SSPRK3()",
        ic_wse=initial_wse,
    )
    return setup_case(read_control(tmp_path / "run_control.json"))


@pytest.mark.parametrize("h_r", [0.1, 0.0])
def test_dam_break_matches_exact_solution(tmp_path, h_r: float) -> None:
    """Stoker (h_r = 0.1 m) and Ritter (h_r = 0) dam breaks vs the exact solution at t = T."""
    case = _dam_break_case(tmp_path, h_r)
    model = case.model

    # Run to t = T and take the final depth h = xi + h_still (m)
    solution = jax.jit(lambda U0: solve_swe(model, {}, U0, case.ode))(case.U0)
    U = np.asarray(solution.ys[-1])
    h = U[0] + np.asarray(model.hstill)
    assert h.min() > -1e-12                                     # positivity

    # Mass conservation (closed channel)
    area = np.asarray(model.area)
    mass0 = np.sum((np.asarray(case.U0[0]) + np.asarray(model.hstill)) * area)
    assert abs(np.sum(h * area) - mass0) <= 1e-10 * mass0      # exact mass conservation

    # Depth error against the exact solution
    x = case.mesh.centroid[:, 0]
    h_exact, _ = dam_break(x, T, 1.0, h_r, x0=500.0)
    assert np.mean(np.abs(h - h_exact)) < 4e-3                  # L1 depth error (m)

    if h_r == 0.0:
        # Ritter: wet-front position, where the exact h = 1 mm
        front_speed = 2 * np.sqrt(9.81) - 3 * np.sqrt(9.81 * 1e-3)
        exact_front = 500.0 + front_speed * T
        assert abs(x[h > 1e-3].max() - exact_front) < 50.0
    else:  # no expansion shock at the sonic point (x = x0)
        near = np.abs(x - 500.0) < 30.0
        assert np.abs(h - h_exact)[near].max() < 0.02


@pytest.mark.parametrize("wave_speeds", ["dry_bed", "continuous"])
def test_lake_at_rest_with_emerged_island_is_exact(tmp_path, wave_speeds: str) -> None:
    """Lake at rest (WSE 0.5 m) over a bump that emerges: the residual is zero to 1e-12."""

    def flat_wse(x, y):
        """Flat initial WSE of 0.5 m (shape of x)."""
        return 0.5 + 0 * x

    write_channel_case(
        tmp_path,
        200,
        10,
        length=1000.0,
        width=100.0,
        slope=0.0,
        bump=1.0,
        n_manning=0.03,
        inlet="WALL",
        outlet="WALL",
        wse_out=0.5,
        ic_wse=flat_wse,
    )
    case = setup_case(read_control(tmp_path / "run_control.json"))

    # The case must contain both wet and dry cells
    h = np.asarray(case.U0[0] + case.model.hstill)
    assert (h <= 0.0).sum() > 0 and (h > 0.1).sum() > 0         # wet and dry cells

    # Residual at the initial state
    model = dataclasses.replace(case.model, wave_speeds=wave_speeds)
    residual = np.asarray(rhs(model, {}, case.U0))
    assert np.abs(residual).max() < 1e-12


@pytest.mark.slow
def test_gradient_through_wetting_front_matches_finite_differences(tmp_path) -> None:
    """Hydrograph gradient while floodplain cells wet up (CFL step choice not differentiated)."""
    import dataclasses

    def bed(X, Y):
        """Valley bed (m): slope 1e-3, 20 m channel, 5 m banks rising 2 m, gentle floodplains."""
        r = np.abs(Y - 50.0)
        floodplain = 2.0 + 0.01 * (r - 15.0)
        cross_section = np.where(r <= 10.0, 0.0, np.where(r <= 15.0, 0.4 * (r - 10.0), floodplain))
        return 1e-3 * (500.0 - X) + cross_section

    def initial_wse(x, y):
        """Initial WSE (m): 1 m above a plane with the bed slope."""
        return 1e-3 * (500.0 - x) + 1.0

    # Inflow hydrograph rising 10 -> 150 m^3/s over 600 s, then constant; wall outlet
    write_channel_case(
        tmp_path,
        50,
        10,
        length=500.0,
        width=100.0,
        n_manning=0.035,
        zb_fn=bed,
        wstill=0.0,
        inlet="INLET-Q",
        outlet="WALL",
        dt=0.1,
        solver="SSPRK3()",
        t_end=1200.0,
        Q_series=([0.0, 600.0, 1200.0], [10.0, 150.0, 150.0]),
        ic_wse=initial_wse,
    )
    case = setup_case(read_control(tmp_path / "run_control.json"))
    model = case.model
    settings = dataclasses.replace(case.ode, n_save=1)

    # Forward run: the wet front must advance (more than 50 extra cells wetter than 1 cm)
    h0 = np.asarray(case.U0[0] + model.hstill)
    U = np.asarray(jax.jit(lambda U0: solve_swe(model, {}, U0, settings))(case.U0).ys[-1])
    n_wet_final = (U[0] + np.asarray(model.hstill) > 0.01).sum()
    assert n_wet_final > (h0 > 0.01).sum() + 50                                      # front advanced

    # Scalar loss: random weighted sum of the final depths
    weights = jnp.asarray(np.random.default_rng(0).normal(size=model.n_cells))

    def loss_fn(q):
        """Weighted sum of the final depths (m) for the hydrograph values q (m^3/s)."""
        U_final = solve_swe(model, {"Q": q}, case.U0, settings).ys[-1]
        return jnp.sum(weights * (U_final[0] + model.hstill))

    loss = jax.jit(loss_fn)

    # Reverse-mode gradient vs central FD on hydrograph entry [0, 1] (step 0.1 m^3/s)
    q0 = jnp.asarray(model.Q)
    gradient = np.asarray(jax.jit(jax.grad(loss_fn))(q0))
    perturbation = jnp.zeros_like(q0).at[0, 1].set(0.1)
    fd = (float(loss(q0 + perturbation)) - float(loss(q0 - perturbation))) / 0.2
    assert abs(gradient[0, 1] - fd) <= 1e-3 * abs(fd)


def test_steady_gradient_with_dry_bank_matches_finite_differences(tmp_path) -> None:
    """Steady IFT gradient wrt zone-1 Manning's n with a dry bank strip vs central FD."""

    def banked_bed(X, Y):
        """Bed (m): slope 1e-3 plus a bank rising 3 m from y = 28 m to y = 40 m."""
        return 1e-3 * (400 - X) + 3.0 * np.clip((Y - 28) / 12, 0, 1)

    write_channel_case(
        tmp_path, 40, 8, length=400.0, width=40.0, Q=20.0, wse_out=1.5, order=2,
        zb_fn=banked_bed, ic_wse=lambda x, y: 1.5 + 0 * x,
    )
    case = setup_case(read_control(tmp_path / "run_control.json"))
    model = case.model
    newton = NewtonSettings(dtau0=1.0)

    # The steady state has dry cells (the emerged bank) and converges
    U, _, residual = newton_solve(model, {}, case.U0, newton)
    h = np.asarray(U[0] + model.hstill)
    assert float(residual) < 1e-10
    assert (h <= 0.0).sum() > 0 and (h > 0.1).sum() > 0

    # Scalar loss: random weighted sum of the steady state
    weights = jnp.asarray(np.random.default_rng(0).normal(size=case.U0.shape))

    def loss_fn(n_zone):
        """Weighted sum of the steady state for zone Manning's n values n_zone."""
        return jnp.sum(weights * steady_state(model, {"n_zone": n_zone}, case.U0, newton))

    loss = jax.jit(loss_fn)
    n_zone = jnp.asarray(model.n_zone)
    perturbation = jnp.zeros_like(n_zone).at[1].set(1e-6)
    fd = (float(loss(n_zone + perturbation)) - float(loss(n_zone - perturbation))) / 2e-6

    # Reverse mode (adjoint)
    gradient = np.asarray(jax.jit(jax.grad(loss))(n_zone))
    assert np.all(np.isfinite(gradient))
    assert abs(gradient[1] - fd) <= 1e-6 * abs(fd)

    # Forward sensitivities dU*/dn (same dry-cell rule)
    sensitivities = steady_jacobian(model, {"n_zone": n_zone}, U)
    assert np.all(np.isfinite(sensitivities))
    dry = np.broadcast_to(h <= 0.0, U.shape).reshape(-1)
    assert np.all(sensitivities[dry] == 0.0)
    assert abs(np.asarray(weights).reshape(-1) @ sensitivities[:, 1] - fd) <= 1e-6 * abs(fd)


def test_dry_cells_carry_no_discharge_and_rewet_cleanly(tmp_path) -> None:
    """Plain Newton leaves q = 0 in dry cells, even from a start with junk q there.

    Channel with an emerged bank. The converged state has q = 0 in every dry cell. Then the
    dry cells get q = 100 m^2/s (what the pseudo-time drift left in a real run) and the
    exit stage is raised to 2.5 m, which wets part of the bank: the solve must converge to
    the same state as from the clean start, with q = 0 in the cells still dry.
    """

    def banked_bed(X, Y):
        """Bed (m): slope 1e-3 plus a bank rising 3 m from y = 28 m to y = 40 m."""
        return 1e-3 * (400 - X) + 3.0 * np.clip((Y - 28) / 12, 0, 1)

    write_channel_case(
        tmp_path, 40, 8, length=400.0, width=40.0, Q=20.0, wse_out=1.5, order=2,
        zb_fn=banked_bed, ic_wse=lambda x, y: 1.5 + 0 * x,
    )
    case = setup_case(read_control(tmp_path / "run_control.json"))
    model = case.model
    newton = NewtonSettings(dtau0=1.0, max_iter=600)
    U, _, residual = newton_solve(model, {}, case.U0, newton)
    hs = np.asarray(model.hstill)
    dry = np.asarray(U[0]) + hs <= 1e-6
    assert float(residual) < 1e-10 and dry.sum() > 0
    assert np.all(np.asarray(U)[1:, dry] == 0.0)

    theta = {"WSE": jnp.full(model.n_exits, 2.5)}
    U_ref, _, r_ref = newton_solve(model, theta, U, newton)
    U_junk = jnp.asarray(U).at[1:].set(jnp.where(jnp.asarray(dry)[None, :], 100.0, U[1:]))
    U_new, _, r_new = newton_solve(model, theta, U_junk, newton)
    assert float(r_ref) < 1e-10 and float(r_new) < 1e-10
    h_ref = np.asarray(U_ref[0]) + hs
    dry_new = np.asarray(U_new[0]) + hs <= 1e-6
    assert (dry & ~dry_new).sum() > 0                       # some bank cells were wetted
    assert np.array_equal(dry_new, h_ref <= 1e-6)
    assert np.all(np.asarray(U_new)[1:, dry_new] == 0.0)
    assert np.abs(np.asarray(U_new - U_ref)).max() < 1e-8


@pytest.mark.parametrize("ic_wse", [1.5, 0.8])
def test_active_set_steady_state_matches_plain_newton(tmp_path, ic_wse: float) -> None:
    """Active-set Newton (wet cells only) reaches the plain-Newton steady state.

    Channel with an emerged bank. With ic_wse = 1.5 m the start is already at the exit stage
    (the bank cells above it start dry); with ic_wse = 0.8 m the water must rise, so dry
    bank cells have to be wetted between passes. The result has the same wet set and the
    same state as the plain solve, its dry cells sit at h = 0 with q = 0, and the reported
    residual is below the tolerance.
    """

    def banked_bed(X, Y):
        """Bed (m): slope 1e-3 plus a bank rising 3 m from y = 28 m to y = 40 m."""
        return 1e-3 * (400 - X) + 3.0 * np.clip((Y - 28) / 12, 0, 1)

    write_channel_case(
        tmp_path, 40, 8, length=400.0, width=40.0, Q=20.0, wse_out=1.5, order=2,
        zb_fn=banked_bed, ic_wse=lambda x, y: ic_wse + 0 * x,
    )
    case = setup_case(read_control(tmp_path / "run_control.json"))
    model = case.model
    U_ref, _, r_ref = newton_solve(model, {}, case.U0, NewtonSettings(dtau0=1.0, max_iter=600))
    U, _, residual = newton_solve(model, {}, case.U0,
                                  NewtonSettings(dtau0=1.0, max_iter=600, active_set=True))
    assert float(r_ref) < 1e-10 and float(residual) < 1e-10
    h_ref = np.asarray(U_ref[0] + model.hstill)
    h = np.asarray(U[0] + model.hstill)
    dry = h <= 1e-6
    assert np.array_equal(dry, h_ref <= 1e-6) and dry.sum() > 0
    assert np.all(h[dry] == 0.0) and np.all(np.asarray(U)[1:, dry] == 0.0)
    wet = ~dry
    assert np.abs(h - h_ref)[wet].max() < 1e-8
    assert np.abs(np.asarray(U - U_ref)[1:, wet]).max() < 1e-8


@pytest.mark.parametrize("wave_speeds", ["dry_bed", "continuous"])
def test_active_set_gradient_matches_finite_differences(tmp_path, wave_speeds: str) -> None:
    """IFT gradient through the active-set solve wrt Manning's n vs central FD (1e-6).

    The solves run to 1e-12: at 1e-10 the active-set solve stops at max|R| ~ 2e-11 (the plain
    one happens to overshoot to 1e-15), which shifts the finite difference by ~3e-6.
    """

    def banked_bed(X, Y):
        """Bed (m): slope 1e-3 plus a bank rising 3 m from y = 28 m to y = 40 m."""
        return 1e-3 * (400 - X) + 3.0 * np.clip((Y - 28) / 12, 0, 1)

    write_channel_case(
        tmp_path, 40, 8, length=400.0, width=40.0, Q=20.0, wse_out=1.5, order=2,
        zb_fn=banked_bed, ic_wse=lambda x, y: 1.5 + 0 * x,
    )
    case = setup_case(read_control(tmp_path / "run_control.json"))
    model = case.model
    model = dataclasses.replace(model, wave_speeds=wave_speeds)
    newton = NewtonSettings(dtau0=1.0, active_set=True, tol=1e-12)
    weights = jnp.asarray(np.random.default_rng(0).normal(size=case.U0.shape))

    def loss_fn(n_zone):
        """Weighted sum of the steady state for zone Manning's n values n_zone."""
        return jnp.sum(weights * steady_state(model, {"n_zone": n_zone}, case.U0, newton))

    loss = jax.jit(loss_fn)
    n_zone = jnp.asarray(model.n_zone)
    perturbation = jnp.zeros_like(n_zone).at[1].set(1e-6)
    fd = (float(loss(n_zone + perturbation)) - float(loss(n_zone - perturbation))) / 2e-6
    gradient = np.asarray(jax.jit(jax.grad(loss))(n_zone))
    assert np.all(np.isfinite(gradient))
    assert abs(gradient[1] - fd) <= 1e-6 * abs(fd)


def test_steady_gradient_with_pond_matches_finite_differences(tmp_path) -> None:
    """A pond (filled bowl on the emerged bank, not connected to the river) is held fixed.

    The pond's level is whatever the initial state left (any level below its rim is a
    steady state, so J is singular there). The IFT gradient wrt Manning's n must be finite
    and equal to a central FD, the pond cells must get zero sensitivity, and the pond must
    be found as one (and only) component not connected to the inlet or exit.
    """
    from hydrograd.solvers.steady import _pond_cells_host

    def bed(X, Y):
        """Slope 1e-3, bank rising 3 m from y = 24 m to 28 m to a terrace, 1 m bowl at (200, 34)."""
        bowl = 1.0 * np.clip(1.0 - ((X - 200) ** 2 + (Y - 34) ** 2) / 5.0 ** 2, 0, 1)
        return 1e-3 * (400 - X) + 3.0 * np.clip((Y - 24) / 4, 0, 1) - bowl

    def ic(X, Y):
        """Main water at 1.5 m; the bowl filled to 3.1 m (below the terrace, ~3.2 m)."""
        in_bowl = (X - 200) ** 2 + (Y - 34) ** 2 < 5.0 ** 2
        return np.where(in_bowl, 3.1, 1.5)

    write_channel_case(
        tmp_path, 80, 16, length=400.0, width=40.0, Q=20.0, wse_out=1.5, order=2,
        zb_fn=bed, ic_wse=ic,
    )
    case = setup_case(read_control(tmp_path / "run_control.json"))
    model = case.model
    newton = NewtonSettings(dtau0=1.0, tol=1e-12, max_iter=600)
    U, _, residual = newton_solve(model, {}, case.U0, newton)
    assert float(residual) < 1e-12
    h = np.asarray(U[0] + model.hstill)
    pond = _pond_cells_host(model, h > 1e-6)
    assert pond.sum() > 0 and h[pond].max() > 0.1          # a real pond is left

    weights = jnp.asarray(np.random.default_rng(0).normal(size=case.U0.shape))

    def loss_fn(n_zone):
        """Weighted sum of the steady state for zone Manning's n values n_zone."""
        return jnp.sum(weights * steady_state(model, {"n_zone": n_zone}, U, newton))

    loss = jax.jit(loss_fn)
    n_zone = jnp.asarray(model.n_zone)
    perturbation = jnp.zeros_like(n_zone).at[1].set(1e-6)
    fd = (float(loss(n_zone + perturbation)) - float(loss(n_zone - perturbation))) / 2e-6
    gradient = np.asarray(jax.jit(jax.grad(loss))(n_zone))
    assert np.all(np.isfinite(gradient))
    assert abs(gradient[1] - fd) <= 1e-6 * abs(fd)

    sensitivities = steady_jacobian(model, {"n_zone": n_zone}, U)
    held = np.broadcast_to(pond, U.shape).reshape(-1)
    assert np.all(sensitivities[held] == 0.0)
