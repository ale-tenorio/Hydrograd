"""Which PIV nodes are measurements (shared by the observations and the figures).

A node is kept when
1. its correlation peak is clear (s2n > S2N_MIN) and the speed is the same across frame gaps
   (gap_consistent, tripod_piv.py / drone_piv.py);
2. drone only: it was inside the frame in >= 90 % of the frame pairs (covered);
3. its displacement at the longest frame gap used is at least one pixel (RESOLVABLE_PX).
   Below one pixel the correlation cannot tell a moving pattern from one that stays in place:
   in shallow, clear water the rippled surface makes the bed texture flicker in place, and
   the ensemble correlation then has a strong peak at zero lag (high s2n, speed ~0). At XS7
   (bar edge) 35 % of the nodes were such peaks before this rule. One pixel is the
   resolution of the method, not a tuned value: on the projected grids (0.05 m px, longest
   gap of the consistency check 0.20 s for the tripods and the UAS alike) it is 0.25 m/s; in
   image space it is one image pixel at the gap chosen for the node.
"""
from __future__ import annotations

import math

S2N_MIN = 1.5
RESOLVABLE_PX = 1.0
GRID_RES = 0.05
FPS = {"tripod": 30000 / 1001, "drone": 60000 / 1001}
# longest frame gap of the gap-consistency check (tripod_piv.export: gaps >= 2, first four of
# 1,2,3,4,6,8; drone_piv.export: gaps >= 4, first four of 2,4,6,8,12,16): 0.20 s for both
CHECK_GAP = {"tripod": 6, "drone": 12}


def num(v):
    """Float of a CSV field (csv.DictReader gives "" for a missing value, pandas NaN)."""
    return float(v) if v not in ("", None) else math.nan


def max_gap_disp_px(row, platform, space):
    """Displacement (px) of a node at the longest gap of its gap-consistency check (the
    node's gap-consistent speed over that gap); row: dict-like of the CSV."""
    if space == "image":
        return num(row["disp_px"])
    return num(row["speed_ms"]) * (CHECK_GAP[platform] / FPS[platform]) / GRID_RES


REASONS = ("no peak", "weak peak", "inconsistent across gaps", "partly outside frames", "below 1 px")


def reject_reason(row, platform, space):
    """None for a measurement, else the first rule it fails (one of REASONS)."""
    def true(v):
        return v is True or str(v) == "True"
    if not (math.isfinite(num(row["u_ms"])) and math.isfinite(num(row["v_ms"]))):
        return "no peak"
    if not num(row["s2n"]) > S2N_MIN:
        return "weak peak"
    if not true(row["gap_consistent"]):
        return "inconsistent across gaps"
    if "covered" in row.keys() and not true(row["covered"]):
        return "partly outside frames"
    d = max_gap_disp_px(row, platform, space)
    if not (math.isfinite(d) and d >= RESOLVABLE_PX):
        return "below 1 px"
    return None


def is_measurement(row, platform, space):
    return reject_reason(row, platform, space) is None
