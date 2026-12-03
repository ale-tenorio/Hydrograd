"""Publication figures of the Parkdale video PIV and bed inversion (style of paper/figstyle.py).

Fig. PK2  piv_maps          surface velocity (good PIV nodes, median per 1.5 m cell over the
                            clips) on the orthoimage: (a) XS5 tripod, 20 Mar; (b) XS5 UAS,
                            21 Mar; (c) upstream bar, XS7 and XS7aux tripods, 20-21 Mar;
                            (d) upstream bar, XS7 UAS, 21 Mar.
Fig. PK3  piv_consistency   (a) repeat clips of one site against each other (common nodes);
                            (b) UAS against tripod (common 1.5 m cells); (c) XS5 surface
                            velocity normal to the section: tripod, UAS, radar and the
                            near-surface ADV at the u_max vertical.
Fig. PK4  bed_xs5           held-out XS5 wading survey against the prior bed and the beds
                            fitted with the PIV of different sites; (b) error statistics.
Fig. PK5  bed_change        fitted minus prior bed over the reach, XS5 PIV only and all PIV,
                            with the observed cells.

Inputs: DATA/analysis/videos/piv/<clip>/piv_<clip>.csv (tripod_piv.py, drone_piv.py), the
inversion runs (assimilation/<group>/<run>/fit.npz, summary.json; RUNS below).
Usage (PIV environment):  /storage/work/axt5780/envs/piv/bin/python pub_figures_piv.py [pk2 pk3 pk4 pk5]
Writes PDF + 300 dpi PNG to DATA/analysis/publication/.
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
plt.rcParams["hatch.linewidth"] = 0.35
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon

from pub_figures import CASE, OKABE, PUB, draw_mesh, loc, mesh_boundary, ortho_local  # noqa: E402 (style)
from figstyle import FULL_WIDTH, panel_label  # noqa: E402
from camera import PIV_OUT, load as load_camera  # noqa: E402
from compare_xs5 import RADAR, YAXIS, survey  # noqa: E402
from plot_case import read_geom  # noqa: E402
from piv_select import is_measurement  # noqa: E402

ASSIM = CASE.parent / "assimilation"
TRIPOD = {"XS5": ["MVI_0176", "MVI_0177", "MVI_0178"],
          "XS7": ["MVI_0179", "MVI_0181", "MVI_0193", "MVI_0194", "MVI_0195"],
          "XS7aux": ["MVI_0185", "MVI_0186", "MVI_0187"]}
DRONE = {"XS5": ["GOPR0489", "GOPR0492"], "XS7": ["GOPR0493", "GOPR0494"]}
DAY = {"MVI_0179": 20, "MVI_0181": 20, "MVI_0193": 21, "MVI_0194": 21, "MVI_0195": 21}
BOX_XS5 = (349.0, 431.0, 287.0, 357.0)
BOX_BAR = (230.0, 300.0, 415.0, 470.0)
CELL = 1.5                      # m, model cell size: PIV binned on it for the maps
VMAX = 1.4
# inversion runs shown: (label, directory under assimilation/, colour, line style)
RUNS = [("XS5 tripod", "sites/x5_c079", OKABE["sky"], "--"),
        ("all tripods", "sites/all_c079", OKABE["vermillion"], "-"),
        ("all tripods + UAS", "sites/allu_c079", OKABE["green"], "-.")]
SITE_COL = {"XS5": OKABE["blue"], "XS7": OKABE["vermillion"], "XS7aux": OKABE["orange"]}


# ------------------------------------------------------------------ data
def nodes(clip, image=True):
    """Good PIV nodes of a clip (grid and, for tripods, image space), local coordinates."""
    out = []
    for sub in ("", "image") if image else ("",):
        f = PIV_OUT / clip / sub / f"piv_{clip}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        plat = "drone" if clip.startswith("GOPR") else "tripod"
        good = np.array([is_measurement(r, plat, sub or "grid") for r in d.to_dict("records")], bool)
        d = d[good & np.isfinite(d.u_ms) & np.isfinite(d.v_ms)].copy()
        d["mode"] = sub or "grid"
        out.append(d)
    if not out:
        return pd.DataFrame(columns=["x", "y", "u_ms", "v_ms", "speed_ms", "clip", "mode"])
    d = pd.concat(out, ignore_index=True)
    xy = loc(np.c_[d.East, d.North])
    d["x"], d["y"] = xy[:, 0], xy[:, 1]
    d["clip"] = clip
    return d


def binned(d, cell=CELL):
    """Median u, v per cell of a cell-sized grid (cell centres)."""
    if d.empty:
        return pd.DataFrame(columns=["x", "y", "u", "v", "n"])
    i = np.floor(d.x / cell).astype(int)
    j = np.floor(d.y / cell).astype(int)
    g = d.assign(i=i, j=j).groupby(["i", "j"])
    b = g.agg(u=("u_ms", "median"), v=("v_ms", "median"), n=("u_ms", "size")).reset_index()
    b["x"], b["y"] = (b.i + 0.5) * cell, (b.j + 0.5) * cell
    return b


def site_nodes(site, platform):
    clips = (TRIPOD if platform == "tripod" else DRONE).get(site, [])
    ds = [nodes(c, image=platform == "tripod") for c in clips]
    ds = [d for d in ds if not d.empty]
    return pd.concat(ds, ignore_index=True) if ds else nodes("none")


def save(fig, name):
    PUB.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(PUB / f"{name}.{ext}")
    plt.close(fig)
    print(PUB / f"{name}.pdf")


def frame(ax, box, label, xlabel=True, ylabel=True):
    ax.set_xlim(box[0], box[1]); ax.set_ylim(box[2], box[3])
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x$ (m)" if xlabel else ""); ax.set_ylabel(r"$y$ (m)" if ylabel else "")
    panel_label(ax, label, x=-0.16, y=1.01)


# ------------------------------------------------------------------ PK2
VIEW_RES_MAX = 1.0      # m per px: the whole image below the horizon, to ~85 m from the camera


def tripod_footprint(view):
    """What a tripod camera sees of the water surface: the image projected on the water plane
    (camera.water_footprint) out to VIEW_RES_MAX m per px, beyond the map panels; local coords,
    camera position, label."""
    from camera import water_footprint
    cam = load_camera(view)
    xy = loc(water_footprint(cam, res_max=VIEW_RES_MAX))
    return xy[np.isfinite(xy).all(1)], loc([cam["camera_E"], cam["camera_N"]]), cam["label"]


def uas_footprint(clip, box, res=0.2, step_s=0.25):
    """Water-surface area seen during the hover segments used for the PIV of a UAS clip: union
    of the frame outlines (lens-corrected) of the frames registered in the scan, one per
    step_s. Returns (x, y, mask) on a res grid over box (local coordinates)."""
    import json as _json
    from matplotlib.path import Path as MPath
    import drone_piv as dp
    ref, _ = dp.ref_image(clip)
    h, w = ref.shape
    L = dp.Lens(dp.lens_k(clip), w, h)
    Hwr, _, _ = dp.water_homography(clip, L)
    Hrw = np.linalg.inv(Hwr)
    sc = _json.loads((PIV_OUT / clip / "scan.json").read_text())
    rows = np.load(PIV_OUT / clip / "scan.npz")["rows"]
    t = np.linspace(0, 1, 30)
    border = np.r_[np.c_[t * (w - 1), 0 * t], np.c_[(w - 1) + 0 * t, t * (h - 1)],
                   np.c_[(1 - t) * (w - 1), (h - 1) + 0 * t], np.c_[0 * t, (1 - t) * (h - 1)]]
    x = np.arange(box[0], box[1], res) + res / 2
    y = np.arange(box[2], box[3], res) + res / 2
    X, Y = np.meshgrid(x, y)
    pts = np.c_[X.ravel(), Y.ravel()]
    mask = np.zeros(X.size, bool)
    every = max(1, int(round(step_s * sc["fps"] / dp.SCAN_STEP)))
    in_seg = np.zeros(len(rows), bool)
    for s in sc["segments"]:
        in_seg |= (rows[:, 0] >= s["k0"]) & (rows[:, 0] <= s["k1"])
    use = np.flatnonzero(in_seg & (rows[:, 3] >= dp.MIN_INLIERS))[::every]
    for i in use:
        Hf = rows[i, 5:].reshape(3, 3)                     # frame px -> GCP image px (distorted)
        q = L.undistort(dp.apply_h(Hf, border))
        mask |= MPath(loc(dp.apply_h(Hrw, q))).contains_points(pts)
    return x, y, mask.reshape(X.shape)


# map panels: site group -> (box, {platform: [(camera view or UAS clip, colour, label)]}, PIV sites)
GROUPS = {
    "XS5": (BOX_XS5, {"tripod": [("XS5", OKABE["sky"], None)],
                      "UAS": [("GOPR0489", OKABE["yellow"], "UAS flight 1 (hover area)"),
                              ("GOPR0492", OKABE["orange"], "UAS flight 2 (hover area)")]},
            ["XS5"]),
    "bar": (BOX_BAR, {"tripod": [("XS7_20", OKABE["sky"], None), ("XS7_21", OKABE["purple"], None),
                                 ("XS7aux", OKABE["blue"], None)],
                      "UAS": [("GOPR0493", OKABE["yellow"], "UAS flight 1 (hover area)"),
                              ("GOPR0494", OKABE["orange"], "UAS flight 2 (hover area)")]},
            ["XS7", "XS7aux"]),
}
TITLES = {("XS5", "tripod"): "XS5, tripod, 20 Mar", ("XS5", "UAS"): "XS5, UAS, 21 Mar",
          ("bar", "tripod"): "upstream bar, tripods, 20--21 Mar",
          ("bar", "UAS"): "upstream bar, UAS, 21 Mar"}


def pk2():
    segs = mesh_boundary()
    norm = Normalize(0, VMAX)
    data = {}
    for g, (box, fps, sites) in GROUPS.items():
        for plat in ("tripod", "UAS"):
            d = [binned(site_nodes(s, "tripod" if plat == "tripod" else "drone")) for s in sites]
            d = [b for b in d if not b.empty]
            if d:
                data[g, plat] = pd.concat(d)
    rows = [p for p in ("tripod", "UAS") if any((g, p) in data for g in GROUPS)]
    fig, axs = plt.subplots(len(rows), 2, figsize=(FULL_WIDTH, (0.40 * len(rows) + 0.05) * FULL_WIDTH),
                            squeeze=False,
                            gridspec_kw=dict(hspace=0.24, wspace=0.20, left=0.08, right=0.87,
                                             top=1 - 0.05 / len(rows), bottom=0.13 / len(rows)))
    q, letter = None, iter("abcdefgh")
    for i, plat in enumerate(rows):
        for j, g in enumerate(GROUPS):
            ax = axs[i, j]
            if (g, plat) not in data:          # no PIV of this platform at this site: no panel
                ax.set_visible(False)
                continue
            box, fps, _ = GROUPS[g]
            ax.imshow(ortho_local(box, 0.08), extent=box, interpolation="none")
            draw_mesh(ax, segs, lw=0.8)
            handles, cams = [], set()
            for key, col, lab in fps[plat]:
                if plat == "tripod":
                    xy, c, lab = tripod_footprint(key)
                    if (round(c[0]), round(c[1])) not in cams:   # 20/21 Mar cameras share a spot
                        cams.add((round(c[0]), round(c[1])))
                        ax.plot(*c, "^", c="white", mec="k", mew=0.8, ms=7, zorder=11)
                else:
                    if not (PIV_OUT / key / "drone.json").exists():
                        continue
                    fx, fy, fm = uas_footprint(key, box)
                    ax.contourf(fx, fy, fm.astype(float), [0.5, 1.5], colors=[col], alpha=0.15, zorder=4)
                    ax.contour(fx, fy, fm.astype(float), [0.5], colors=[col], linewidths=1.2, zorder=5)
                    handles.append(Patch(fc=col, ec=col, alpha=0.5, label=lab))
                    continue
                ax.add_patch(Polygon(xy, closed=True, fc=col, ec="none", alpha=0.15, zorder=4))
                ax.add_patch(Polygon(xy, closed=True, fill=False, ec=col, lw=1.2, zorder=5))
                handles.append(Patch(fc=col, ec=col, alpha=0.5, label=lab))
            b = data[g, plat]
            q = ax.quiver(b.x, b.y, b.u, b.v, np.hypot(b.u, b.v), cmap="viridis", norm=norm, scale=12,
                          scale_units="inches", width=0.0042, headwidth=3.2, headlength=3.6,
                          headaxislength=3.2, zorder=6, edgecolor="k", linewidth=0.25)
            if plat == "tripod":
                handles.append(Line2D([], [], ls="none", marker="^", c="white", mec="k", mew=0.8, ms=6,
                                      label="tripod camera"))
            ax.legend(handles=handles, loc="lower left" if g == "XS5" else "upper left", fontsize=6,
                      frameon=True, facecolor="white", edgecolor="none", framealpha=0.85,
                      handlelength=1.4, borderpad=0.3, labelspacing=0.25)
            frame(ax, box, "", xlabel=i == len(rows) - 1, ylabel=j == 0)
            ax.set_title(f"({next(letter)}) {TITLES[g, plat]}", fontsize=9, loc="left")
    cax = fig.add_axes([0.895, 0.32, 0.015, 0.45])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"), cax=cax)
    cb.set_label(r"surface speed (m\,s$^{-1}$)")
    if q is not None:
        q.axes.quiverkey(q, 0.915, 0.20, 1.0, r"1 m\,s$^{-1}$", labelpos="S", coordinates="figure",
                         fontproperties=dict(size=7), color="k", labelcolor="k")
    save(fig, "pk2_piv_maps")


# ------------------------------------------------------------------ PK3
def common(da, db, cell=CELL):
    a, b = binned(da, cell), binned(db, cell)
    j = a.merge(b, on=["i", "j"], suffixes=("_a", "_b"))
    j = j[(j.n_a >= 2) & (j.n_b >= 2)]
    return np.hypot(j.u_a, j.v_a), np.hypot(j.u_b, j.v_b)


def xs5_profile(d, band=1.2, ds=1.0):
    """Station bins (m) and median surface velocity normal to XS5 (downstream positive)."""
    st, E, N, z, i0, i1 = survey()
    a = loc([E[i0], N[i0]]); b = loc([E[i1], N[i1]])
    t = (b - a) / np.linalg.norm(b - a)
    nrm = np.array([-t[1], t[0]])
    if d.empty:
        return np.array([]), np.array([]), nrm, a, t
    p = np.c_[d.x, d.y] - a
    s, off = p @ t, p @ nrm
    un = np.c_[d.u_ms, d.v_ms] @ nrm
    if np.median(un) < 0:
        nrm, un, off = -nrm, -un, -off
    m = np.abs(off) <= band
    edges = np.arange(np.floor(s[m].min()), np.ceil(s[m].max()) + ds, ds) if m.any() else np.array([0, 1])
    k = np.digitize(s[m], edges) - 1
    sc = 0.5 * (edges[:-1] + edges[1:])
    val = np.array([np.median(un[m][k == i]) if np.sum(k == i) >= 2 else np.nan for i in range(len(sc))])
    return sc + st[i0], val, nrm, a, t


def adv_near_surface():
    """ADV velocity closest to the surface (not the surface row) at the u_max vertical, and its depth."""
    import io
    import zipfile
    from footprints import DATA
    z = zipfile.ZipFile(DATA / "velocity" / "VelocityProfile_yAxis+RiverDischarge.zip")
    df = pd.read_csv(io.StringIO(z.read("VelocityProfile_yAxis_Arkansas_2018_03_20_ADV.csv").decode("utf-8-sig")))
    sub = df[df.Depth2_SI > 0]
    i = sub.Depth2_SI.idxmin()
    return float(sub.Velocity_SI[i]), float(sub.Depth2_SI[i])


def pk3():
    fig = plt.figure(figsize=(FULL_WIDTH, 0.40 * FULL_WIDTH))
    ax_a = fig.add_axes([0.075, 0.16, 0.235, 0.74])
    ax_b = fig.add_axes([0.395, 0.16, 0.235, 0.74])
    ax_c = fig.add_axes([0.715, 0.16, 0.275, 0.74])
    lim = (0, VMAX)
    # (a) repeat clips: first clip of each site against the others; XS7: 20 vs 21 Mar
    stats = []
    pairs = [("XS5", OKABE["blue"], [nodes("MVI_0176")], [nodes("MVI_0177"), nodes("MVI_0178")]),
             ("XS7aux", OKABE["orange"], [nodes("MVI_0185")], [nodes("MVI_0186"), nodes("MVI_0187")]),
             ("XS7, 20 vs 21 Mar", OKABE["vermillion"],
              [nodes(c) for c in TRIPOD["XS7"] if DAY[c] == 20],
              [nodes(c) for c in TRIPOD["XS7"] if DAY[c] == 21])]
    for lab, col, A, B in pairs:
        A = pd.concat([d for d in A if not d.empty] or [nodes("none")])
        B = pd.concat([d for d in B if not d.empty] or [nodes("none")])
        if A.empty or B.empty:
            continue
        sa, sb = common(A, B)
        r = np.median(sb / sa)
        ax_a.plot(sa, sb, "o", ms=2.2, mew=0, alpha=0.6, c=col, label=rf"{lab}: {r:.2f}")
        stats.append((lab, len(sa), r))
    ax_a.plot(lim, lim, "k-", lw=0.7)
    ax_a.set_xlim(lim); ax_a.set_ylim(lim); ax_a.set_aspect("equal")
    ax_a.set_xlabel(r"first clip (m\,s$^{-1}$)"); ax_a.set_ylabel(r"repeat clip (m\,s$^{-1}$)")
    ax_a.legend(fontsize=6, loc="upper left", title="median ratio", title_fontsize=6, handletextpad=0.2)
    panel_label(ax_a, "(a)", x=-0.3)
    # (b) UAS against tripod
    for site in ("XS5", "XS7"):
        T, D = site_nodes(site, "tripod"), site_nodes(site, "drone")
        if site == "XS7":
            T = pd.concat([T, site_nodes("XS7aux", "tripod")])
        if T.empty or D.empty:
            continue
        st_, sd_ = common(T, D)
        r = np.median(sd_ / st_)
        ax_b.plot(st_, sd_, "o", ms=2.2, mew=0, alpha=0.6, c=SITE_COL[site],
                  label=rf"{site}: {r:.2f} ({len(st_)})")
        stats.append((f"UAS/tripod {site}", len(st_), r))
    ax_b.plot(lim, lim, "k-", lw=0.7)
    ax_b.set_xlim(lim); ax_b.set_ylim(lim); ax_b.set_aspect("equal")
    ax_b.set_xlabel(r"tripod (m\,s$^{-1}$)"); ax_b.set_ylabel(r"UAS (m\,s$^{-1}$)")
    ax_b.legend(fontsize=6, loc="upper left", title="median ratio (cells)", title_fontsize=6,
                handletextpad=0.2)
    panel_label(ax_b, "(b)", x=-0.3)
    # (c) XS5 profile
    st, E, N, z, i0, i1 = survey()
    for lab, d, col, mk in (("tripod, 20 Mar", site_nodes("XS5", "tripod"), OKABE["blue"], "o"),
                            ("UAS, 21 Mar", site_nodes("XS5", "drone"), OKABE["green"], "s")):
        s, v, *_ = xs5_profile(d)
        if len(s):
            ax_c.plot(s, v, mk + "-", c=col, ms=2.6, lw=0.8, label=lab)
    v_adv, d_adv = adv_near_surface()
    ym = 0.5 * (YAXIS[0] + YAXIS[1])
    ax_c.errorbar([ym], [RADAR], xerr=[[ym - YAXIS[0]], [YAXIS[1] - ym]], yerr=[[0.01], [0.02]],
                  fmt="D", c="k", ms=4, lw=0.8, capsize=2, label="radar, 20 Mar", zorder=5)
    ax_c.plot([ym], [v_adv], "^", c=OKABE["vermillion"], mec="k", mew=0.5, ms=5,
              label=rf"ADV, {100 * d_adv:.0f} cm deep", zorder=5)
    ax_c.axhline(0, c="0.6", lw=0.5)
    ax_c.set_xlim(st[i0] - 1, st[i1] + 1)
    ax_c.set_ylim(-0.1, VMAX)
    ax_c.set_xlabel("XS5 station (m)")
    ax_c.set_ylabel(r"surface velocity normal to XS5 (m\,s$^{-1}$)", fontsize=8)
    ax_c.legend(fontsize=6, loc="lower center", ncol=1, handletextpad=0.3)
    panel_label(ax_c, "(c)", x=-0.25)
    save(fig, "pk3_piv_consistency")
    (PUB / "pk3_piv_consistency.json").write_text(json.dumps(
        [dict(comparison=a, n=int(n), median_ratio=float(r)) for a, n, r in stats], indent=1))


# ------------------------------------------------------------------ PK4, PK5
def run_data(rel):
    d = ASSIM / rel
    if not (d / "fit.npz").exists():
        return None
    return np.load(d / "fit.npz"), json.loads((d / "summary.json").read_text())


def pk4():
    runs = [(lab, *rd, col, ls) for lab, rel, col, ls in RUNS if (rd := run_data(rel))]
    if not runs:
        print("pk4: no runs yet")
        return
    z0 = runs[0][1]
    st, bed, kx = z0["xs5_station"], z0["xs5_bed"], z0["xs5_cells"]
    wse = runs[0][2]["xs5_validation"]["wse_surveyed_m"]
    fig = plt.figure(figsize=(FULL_WIDTH, 0.38 * FULL_WIDTH))
    ax = fig.add_axes([0.08, 0.16, 0.56, 0.78])
    ax2 = fig.add_axes([0.74, 0.16, 0.24, 0.78])
    ax.axhline(wse, c=OKABE["sky"], lw=0.9, ls="-")
    ax.text(st.min() + 0.5, wse + 0.02, "WSE (surveyed edges)", fontsize=7, color=OKABE["sky"])
    ax.plot(st, bed, "k-o", ms=2.5, lw=1.2, label="wading survey (held out)", zorder=5)
    ax.plot(st, z0["zb_prior"][kx], c="0.5", ls=":", lw=1.2, label="prior bed")
    for lab, z, s, col, ls in runs:
        ax.plot(st, z["zb_fit"][kx], c=col, ls=ls, lw=1.3, label=f"fitted: {lab}")
    ax.set_xlabel("XS5 station from left bank fence post (m)")
    ax.set_ylabel("bed elevation (m NAVD88)")
    lo = min(bed[np.isfinite(bed)].min(), min(z["zb_fit"][kx].min() for _, z, *_ in runs)) - 0.1
    ax.set_ylim(lo, wse + 0.25)
    wet = bed < wse
    ax.set_xlim(st[wet].min() - 2, st[wet].max() + 2)
    ax.legend(fontsize=7, loc="lower center", ncol=2)
    panel_label(ax, "(a)", x=-0.1)
    # (b) statistics
    labels = ["prior"] + [r[0] for r in runs]
    v0 = runs[0][2]["xs5_validation"]
    rmse = [v0["bed_rmse_prior_m"]] + [r[2]["xs5_validation"]["bed_rmse_fit_m"] for r in runs]
    bias = [v0["bed_bias_prior_m"]] + [r[2]["xs5_validation"]["bed_bias_fit_m"] for r in runs]
    area = [v0["area_prior_m2"]] + [r[2]["xs5_validation"]["area_fit_m2"] for r in runs]
    aerr = 100 * (np.array(area) / v0["area_survey_m2"] - 1)
    cols = ["0.5"] + [r[3] for r in runs]
    y = np.arange(len(labels))[::-1]
    ax2.barh(y + 0.2, 100 * np.array(rmse), 0.38, color=cols, ec="k", lw=0.4)
    ax2.barh(y - 0.2, 100 * np.array(bias), 0.38, color=cols, ec="k", lw=0.4, hatch="////", alpha=0.7)
    for yi, r_, b_, a_ in zip(y, rmse, bias, aerr):
        ax2.text(max(100 * r_, 0) + 0.6, yi + 0.2, f"{100 * r_:.1f}", va="center", fontsize=6)
        ax2.text(max(100 * b_, 0) + 0.6, yi - 0.2, f"{100 * b_:+.1f}  (A {a_:+.0f}\\%)", va="center", fontsize=6)
    ax2.axvline(0, c="k", lw=0.6)
    ax2.set_yticks(y, labels, fontsize=7)
    ax2.set_xlabel("XS5 bed error (cm)")
    ax2.set_xlim(min(-15, 100 * min(bias) - 2), 26)
    ax2.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc="w", ec="k", lw=0.4, label="RMSE"),
                        plt.Rectangle((0, 0), 1, 1, fc="w", ec="k", lw=0.4, hatch="////", label="bias")],
               fontsize=6, loc="lower right")
    panel_label(ax2, "(b)", x=-0.55)
    save(fig, "pk4_bed_xs5")


def cell_polys():
    xyz, el, ns = read_geom(CASE / "pdk.srhgeom")
    return [xyz[np.asarray(e), :2] for e in el]


def pk5():
    runs = [(lab, *rd) for lab, rel, col, ls in RUNS if (rd := run_data(rel))]
    if len(runs) < 2:
        print("pk5: needs two runs")
        return
    runs = [runs[0], runs[-1]]
    polys = cell_polys()
    segs = mesh_boundary()
    box = (215.0, 505.0, 140.0, 485.0)
    fig, axs = plt.subplots(1, 2, figsize=(FULL_WIDTH, 0.62 * FULL_WIDTH),
                            gridspec_kw=dict(wspace=0.08, left=0.08, right=0.88, top=0.95, bottom=0.08))
    norm = TwoSlopeNorm(0, -0.6, 0.6)
    for ax, (lab, z, s), pl in zip(axs, runs, "ab"):
        ax.imshow(ortho_local(box, 0.5), extent=box, interpolation="none", alpha=0.55)
        dz = z["zb_fit"] - z["zb_prior"]
        pc = PolyCollection(polys, array=dz, cmap="RdBu_r", norm=norm, edgecolors="none", zorder=3)
        ax.add_collection(pc)
        draw_mesh(ax, segs, lw=0.6)
        c = z["cells"]
        ax.plot(z["x"][c], z["y"][c], ".", c="k", ms=1.0, zorder=5)
        frame(ax, box, "", ylabel=ax is axs[0])
        q = np.asarray(s["Q_fit"])
        ax.set_title(f"({pl}) PIV: {lab}\n"
                     rf"$Q$ = {q.sum():.2f} m$^3$\,s$^{{-1}}$, north channel {100 * q[0] / q.sum():.0f}\%",
                     fontsize=8, loc="left")
    cax = fig.add_axes([0.895, 0.25, 0.015, 0.5])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="RdBu_r"), cax=cax)
    cb.set_label("fitted $-$ prior bed (m)")
    axs[1].legend(handles=[Line2D([], [], ls="none", marker=".", c="k", ms=4, label="PIV cells")],
                  loc="lower left", fontsize=7)
    save(fig, "pk5_bed_change")


# ------------------------------------------------------------------ PK6 / PS: per clip
# Each clip: (a) map of the raw PIV nodes on the orthoimage, (b) the same nodes projected back
# into a frame of the video. Both panels: arrows coloured by speed and faded by the relative
# standard error (5 time blocks); arrows thinned to non-overlapping (lowest error kept); grey
# dots: windows processed but rejected (piv_select.reject_reason).
ARROW_T = 1.5           # s: image-panel arrows are the ground displacement over this time
REL_OPAQUE, REL_FAINT, ALPHA_MIN = 0.05, 0.30, 0.2   # display only: SE/|u| -> opacity
E0N0 = np.array([467000.0, 4259600.0])
MAP_SCALE = 8.5         # quiver scale on the maps: m/s per inch


def _clip_info(clip):
    import tripod_piv as tp
    import drone_piv as dp
    if clip in dp.CLIPS:
        site, vid, _ = dp.CLIPS[clip]
        return "UAS", site, None, vid
    view, vid = tp.CLIPS[clip]
    return "tripod", load_camera(view)["site"], view, vid


def _when(vid):
    """'20 Mar 11:22' from a release file name (YYYYMMDD_HHMMSS_...)."""
    name = vid.split("/")[-1]
    d, t = name[:8], name[9:15]
    import drone_piv as dp
    off = next((v for k, v in dp.CLOCK_OFFSET_H.items() if k in name), 0)
    if off:                                   # clock corrected from the sun: +-30 min, round to 10 min
        m = (int(t[:2]) + off) * 60 + int(t[2:4])
        m = int(round(m / 10.0)) * 10
        return f"{int(d[6:8])} Mar ~{m // 60:02d}:{m % 60:02d}"
    return f"{int(d[6:8])} Mar {t[:2]}:{t[2:4]}"


def nodes_all(clip):
    """All processed PIV nodes of a clip (grid and, for tripods, image space): local x, y,
    u, v, speed, relative standard error, reason (None = measurement)."""
    from piv_select import reject_reason
    plat = "drone" if clip.startswith("GOPR") else "tripod"
    out = []
    for sub in ("", "image") if plat == "tripod" else ("",):
        f = PIV_OUT / clip / sub / f"piv_{clip}.csv"
        if sub == "" and (PIV_OUT / clip / GRID_SUB / f"piv_{clip}.csv").exists():
            f = PIV_OUT / clip / GRID_SUB / f"piv_{clip}.csv"        # latest grid run
        if not f.exists():
            continue
        d = pd.read_csv(f)
        d["reason"] = [reject_reason(r, plat, sub or "grid") for r in d.to_dict("records")]
        d["mode"] = sub or "grid"
        out.append(d)
    if not out:
        return pd.DataFrame()
    d = pd.concat(out, ignore_index=True)
    xy = loc(np.c_[d.East, d.North])
    d["x"], d["y"] = xy[:, 0], xy[:, 1]
    d["speed"] = np.hypot(d.u_ms, d.v_ms)
    d["rel_se"] = np.hypot(d.se_u_ms, d.se_v_ms) / np.maximum(d.speed, 1e-6)
    from drone_piv import wet_lookup
    wet = wet_lookup(d.East.values, d.North.values)                  # model wetted area
    if "water" in d:                                                 # full-view sites: camera view
        wet |= d.water.fillna(False).astype(bool).values
    return d[wet].reset_index(drop=True)


def thin(xy, priority, dmin):
    """Greedy thinning: indices kept so that no two are closer than dmin, lowest priority first."""
    kept = []
    for i in np.argsort(priority, kind="stable"):
        if not kept or np.min(np.hypot(*(xy[kept] - xy[i]).T)) >= dmin:
            kept.append(i)
    return np.array(kept, int)


def gaps(xy_bad, xy_good, dmin):
    """Rejected windows to draw: thinned to dmin, and none within dmin of a kept node (there the
    water is measured by a neighbour, e.g. the other processing mode)."""
    from scipy.spatial import cKDTree
    if len(xy_bad) == 0:
        return np.zeros(0, int)
    far = np.ones(len(xy_bad), bool)
    if len(xy_good):
        far = cKDTree(xy_good).query(xy_bad)[0] >= dmin
    idx = np.flatnonzero(far)
    return idx[thin(xy_bad[idx], np.zeros(len(idx)), dmin)]


def arrow_rgba(speed, rel_se, norm):
    c = plt.get_cmap("viridis")(norm(speed))
    a = 1 - (1 - ALPHA_MIN) * (rel_se - REL_OPAQUE) / (REL_FAINT - REL_OPAQUE)
    c[:, 3] = np.clip(np.nan_to_num(a, nan=ALPHA_MIN), ALPHA_MIN, 1)
    return c


N_MEDIAN = 31
GRID_SUB = os.environ.get("PIV_SUBDIR", "planes")   # tripod grid results: <clip>/<GRID_SUB>/ if present           # frames in the median background image
MEDIAN_SPAN_S = 20.0    # UAS: median over this time around the reference frame (stabilised)
CROP_PAD = 3.0          # m around the processed grid windows: map crop of a clip
REJECT_CLASS = {        # rejection rule -> what it means on the water
    "weak peak": "texture", "no peak": "texture",
    "inconsistent across gaps": "bed", "below 1 px": "bed",
    "partly outside frames": "outside",
}
CLASS_STYLE = {          # class: face (RGBA), hatch, legend label; tone and pattern both differ
    "texture": ((0.0, 0.0, 0.0, 0.30), None, "no trackable surface texture"),
    "bed": ((1.0, 1.0, 1.0, 0.20), "///", "bed visible, surface motion masked"),
    "outside": (matplotlib.colors.to_rgba(OKABE["vermillion"], 0.5), None, "outside the stabilised frames"),
}
REASON_PRIORITY = {"below 1 px": 0, "inconsistent across gaps": 1, "partly outside frames": 2,
                   "weak peak": 3, "no peak": 3}


def clip_frame(clip):
    """Median background image of a clip (moving objects and momentary glare removed; cached) and
    a function world (E, N) -> its image px. Tripod: N_MEDIAN frames spread over the clip (the
    camera is fixed; registered to frame 0). UAS: the registered frame that sees the most valid
    PIV nodes (the drone drifts between and within hovers), and N_MEDIAN frames of its hover
    segment within MEDIAN_SPAN_S around it, each warped onto it with the scan homographies."""
    import cv2
    import drone_piv as dp
    from footprints import VID
    plat, site, view, vid = _clip_info(clip)
    cache = PIV_OUT / clip / "median_frame.png"
    cap = cv2.VideoCapture(str(VID / vid))
    nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if plat == "tripod":
        cam = load_camera(view)
        S0 = np.load(PIV_OUT / clip / "registration.npz")["S0"]
        M = S0 @ np.array(cam["H_world_to_image"])
        if not cache.exists():
            frames = []
            for k in np.linspace(0, nfr - 2, N_MEDIAN).astype(int):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(k))
                ok, fr = cap.read()
                if ok:
                    frames.append(fr)
            cv2.imwrite(str(cache), np.median(np.stack(frames), 0).astype(np.uint8))
        rgb = cv2.cvtColor(cv2.imread(str(cache)), cv2.COLOR_BGR2RGB)
        return rgb, lambda EN: dp.apply_h(M, EN), N_MEDIAN, None
    ref, _ = dp.ref_image(clip)
    h, w = ref.shape
    L = dp.Lens(dp.lens_k(clip), w, h)
    Hwr, _, _ = dp.water_homography(clip, L)
    sc = json.loads((PIV_OUT / clip / "scan.json").read_text())
    rows = np.load(PIV_OUT / clip / "scan.npz")["rows"]
    fw = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH) * dp.SCALE))
    fh = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) * dp.SCALE))
    d = nodes_all(clip)
    d = d[d.reason.isna()]
    gcp = L.distort(dp.apply_h(Hwr, np.c_[d.East, d.North]))           # valid nodes, GCP image px
    # most valid nodes inside the frame; ties: the best-centred frame (largest distance from the
    # nearest inside node to the frame edge, as a fraction of the frame)
    best = ((-1, -1.0), None, None)
    for seg in sc["segments"]:
        g = np.flatnonzero((rows[:, 0] >= seg["k0"]) & (rows[:, 0] <= seg["k1"]) & (rows[:, 3] >= dp.MIN_INLIERS))
        for j in g[::max(1, len(g) // 300)]:
            q = dp.apply_h(np.linalg.inv(rows[j, 5:].reshape(3, 3)), gcp)
            edge = np.minimum.reduce([q[:, 0] / fw, 1 - q[:, 0] / fw, q[:, 1] / fh, 1 - q[:, 1] / fh])
            inside = edge >= 0
            score = (int(inside.sum()), float(edge[inside].min()) if inside.any() else -1.0)
            if score > best[0]:
                best = (score, j, g)
    _, i, good = best
    Hi = rows[i, 5:].reshape(3, 3)                        # frame i px -> GCP image px (distorted)
    half = 0.5 * MEDIAN_SPAN_S * sc["fps"]
    span = good[np.abs(rows[good, 0] - rows[i, 0]) <= half]
    cache = PIV_OUT / clip / f"median_frame_{int(rows[i, 0])}.png"
    use = span[np.linspace(0, len(span) - 1, min(N_MEDIAN, len(span))).astype(int)]
    if not cache.exists():
        frames = []
        for j in use:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(rows[j, 0]))
            ok, fr = cap.read()
            if not ok:
                continue
            fr = cv2.resize(fr, None, fx=dp.SCALE, fy=dp.SCALE, interpolation=cv2.INTER_AREA)
            Mji = np.linalg.inv(Hi) @ rows[j, 5:].reshape(3, 3)        # frame j -> frame i
            frames.append(cv2.warpPerspective(fr, Mji, (fr.shape[1], fr.shape[0]),
                                              borderMode=cv2.BORDER_CONSTANT, borderValue=0))
        st = np.stack(frames).astype(float)
        st[st.sum(-1) == 0] = np.nan                                     # outside a warped frame
        cv2.imwrite(str(cache), np.nan_to_num(np.nanmedian(st, 0)).astype(np.uint8))
    rgb = cv2.cvtColor(cv2.imread(str(cache)), cv2.COLOR_BGR2RGB)
    Hfi = np.linalg.inv(Hi)
    # outline of the shown frame on the water plane (UTM): frame border -> GCP image -> world
    hh, ww = rgb.shape[:2]
    t = np.linspace(0, 1, 60)[:-1]
    border = np.r_[np.c_[t * ww, np.zeros_like(t)], np.c_[np.full_like(t, ww), t * hh],
                   np.c_[(1 - t) * ww, np.full_like(t, hh)], np.c_[np.zeros_like(t), (1 - t) * hh]]
    outline = dp.apply_h(np.linalg.inv(Hwr), L.undistort(dp.apply_h(Hi, border)))
    return rgb, lambda EN: dp.apply_h(Hfi, L.distort(dp.apply_h(Hwr, EN))), len(use), outline


def _ax_inches(ax):
    bb = ax.get_window_extent().transformed(ax.figure.dpi_scale_trans.inverted())
    return bb.width, bb.height


def clip_crop(d, ax):
    """Map crop of a clip: the processed grid windows on water (and any kept node) padded by
    CROP_PAD, widened to the axes' aspect ratio."""
    sel = (d["mode"] == "grid") | d.reason.isna()
    x0, x1 = d.x[sel].min() - CROP_PAD, d.x[sel].max() + CROP_PAD
    y0, y1 = d.y[sel].min() - CROP_PAD, d.y[sel].max() + CROP_PAD
    w_in, h_in = _ax_inches(ax)
    want = h_in / w_in
    if (y1 - y0) / (x1 - x0) < want:
        c, half = (y0 + y1) / 2, want * (x1 - x0) / 2
        y0, y1 = c - half, c + half
    else:
        c, half = (x0 + x1) / 2, (y1 - y0) / want / 2
        x0, x1 = c - half, c + half
    return [x0, x1, y0, y1]


def grid_step(crop, max_lines=4):
    """Smallest round spacing giving at most max_lines lines across the larger crop side."""
    span = max(crop[1] - crop[0], crop[3] - crop[2])
    return next(st for st in (5.0, 10.0, 20.0, 25.0, 50.0, 100.0) if span / st <= max_lines)


ACROSS = 0.4           # arrows clash within this fraction of an arrow length across the flow


def thin_arrows(xy, dxy, priority, length):
    """Greedy thinning of arrows (lowest priority first): a candidate is dropped if, relative to a
    kept arrow, it lies within one arrow length along that arrow and within ACROSS of a length
    across it (side-by-side arrows can sit closer than head-to-tail ones)."""
    t = dxy / np.maximum(np.hypot(*dxy.T), 1e-12)[:, None]
    kept = []
    for i in np.argsort(priority, kind="stable"):
        if kept:
            k = np.array(kept)
            d = xy[i] - xy[k]
            along = np.abs((d * t[k]).sum(1))
            across = np.abs(d[:, 0] * t[k, 1] - d[:, 1] * t[k, 0])
            if np.any((along < length) & (across < ACROSS * length)):
                continue
        kept.append(i)
    return np.array(kept, int)


FIELD_CELL = 1.0       # m: speed-field cells (median of the PIV nodes in each)
FIELD_ALPHA = 0.85     # opacity of the speed cells in the camera panel (the map panel: opaque)


def thin_both(xy_m, dir_m, xy_i, dir_i, priority, len_m, len_i):
    """Greedy thinning of arrows drawn in two panels: a candidate is dropped if it clashes
    (thin_arrows rule) with a kept arrow in either panel, so both panels show the same arrows."""
    tm = dir_m / np.maximum(np.hypot(*dir_m.T), 1e-12)[:, None]
    ti = dir_i / np.maximum(np.hypot(*dir_i.T), 1e-12)[:, None]

    def clash(xy, t, i, k, L):
        d = xy[i] - xy[k]
        along = np.abs((d * t[k]).sum(1))
        across = np.abs(d[:, 0] * t[k, 1] - d[:, 1] * t[k, 0])
        return np.any((along < L) & (across < ACROSS * L))

    kept = []
    for i in np.argsort(priority, kind="stable"):
        if kept:
            k = np.array(kept)
            if clash(xy_m, tm, i, k, len_m) or clash(xy_i, ti, i, k, len_i):
                continue
        kept.append(i)
    return np.array(kept, int)


def thin2(xy_m, xy_i, ok_i, priority, dm, di):
    """Greedy thinning in both panels at once (same nodes drawn in the map and the image): a node
    is dropped if a kept one is within dm in the map or, both being in the image, within di px."""
    kept = []
    for i in np.argsort(priority, kind="stable"):
        if kept:
            k = np.array(kept)
            if np.min(np.hypot(*(xy_m[k] - xy_m[i]).T)) < dm:
                continue
            if ok_i[i]:
                kk = k[ok_i[k]]
                if len(kk) and np.min(np.hypot(*(xy_i[kk] - xy_i[i]).T)) < di:
                    continue
        kept.append(i)
    return np.array(kept, int)


def draw_world_grid(ax_m, ax_i, crop, w2i, inside_img, visible, small, full_view=False,
                    edges=("bottom", "left")):
    """Map x / y lines at the tick spacing of the map panel (grid_step): faint on the map, and
    projected into the camera image over the camera view as a graticule, each line labelled
    outside the image frame where it leaves the image (bottom, left or right edge), like the tick
    labels of a projected map."""
    step = grid_step(crop)
    xs = np.arange(np.ceil(crop[0] / step) * step, crop[1], step)
    ys = np.arange(np.ceil(crop[2] / step) * step, crop[3], step)
    for v in xs:
        ax_m.axvline(v, c="white", lw=0.35, alpha=0.5, zorder=3.5)
    for v in ys:
        ax_m.axhline(v, c="white", lw=0.35, alpha=0.5, zorder=3.5)
    ax_m.set_xticks(xs); ax_m.set_yticks(ys)
    fs = 6.0 if small else 7.0
    W, H = ax_i.get_xlim()[1], ax_i.get_ylim()[0]
    tol = 0.012 * max(W, H)
    tick = 0.018 * H
    placed = {e: [] for e in edges}
    lo = (crop[0] - 0.5 * (crop[1] - crop[0]), crop[1] + 0.5 * (crop[1] - crop[0]),
          crop[2] - 0.5 * (crop[3] - crop[2]), crop[3] + 0.5 * (crop[3] - crop[2]))   # beyond the crop
    for kind, vals in (("x", xs), ("y", ys)):
        for v in vals:
            t = np.linspace(lo[2] if kind == "x" else lo[0], lo[3] if kind == "x" else lo[1], 3000)
            loc_xy = np.c_[np.full_like(t, v), t] if kind == "x" else np.c_[t, np.full_like(t, v)]
            p = w2i(loc_xy + E0N0)
            ok = inside_img(p) & visible(loc_xy)
            if ok.sum() < 5:
                continue
            q = np.where(ok[:, None], p, np.nan)
            ax_i.plot(q[:, 0], q[:, 1], c="white", lw=0.45, alpha=0.7, zorder=5.2, solid_capstyle="butt")
            # where the line leaves the image: ends of its visible runs that touch the frame
            idx = np.flatnonzero(ok)
            ends = [idx[0], idx[-1]] + list(idx[np.flatnonzero(np.diff(idx) > 1)]) + \
                list(idx[np.flatnonzero(np.diff(idx) > 1) + 1])
            best = None
            for j in ends:
                u, w_ = p[j]
                for e, near in (("bottom", H - w_), ("left", u), ("right", W - u)):
                    if e in edges and near < tol:
                        rank = edges.index(e)
                        if best is None or rank < best[0]:
                            best = (rank, e, u, w_)
            if best is None:
                continue
            _, e, u, w_ = best
            pos = u if e == "bottom" else w_
            if any(abs(pos - pp) < (0.07 * W if e == "bottom" else 0.07 * H) for pp in placed[e]):
                continue
            placed[e].append(pos)
            lab = rf"${kind}$\,{v:.0f}"
            kw = dict(fontsize=fs, color="0.15", annotation_clip=False, textcoords="offset points")
            if e == "bottom":
                ax_i.plot([u, u], [H, H + tick], c="0.15", lw=0.6, clip_on=False)
                ax_i.annotate(lab, (u, H + tick), xytext=(0, -1), ha="center", va="top", **kw)
            elif e == "left":
                ax_i.plot([0, -tick], [w_, w_], c="0.15", lw=0.6, clip_on=False)
                ax_i.annotate(lab, (-tick, w_), xytext=(-1, 0), ha="right", va="center", **kw)
            else:
                ax_i.plot([W, W + tick], [w_, w_], c="0.15", lw=0.6, clip_on=False)
                ax_i.annotate(lab, (W + tick, w_), xytext=(1, 0), ha="left", va="center", **kw)


ORTHO_FRAME = os.environ.get("PIV_ORTHO_FRAME", "0") == "1"   # off: looked bad (smeared banks)
ORTHO_FRAME_RES = 0.05     # m per px of the projected frame


def projected_frame(rgb, w2i, crop, visible, res=ORTHO_FRAME_RES):
    """RGBA raster (row 0 = south) of the camera frame mapped on the water plane over crop
    (bilinear), transparent outside the frame and the camera view (visible)."""
    from scipy.ndimage import map_coordinates
    x = np.arange(crop[0] + res / 2, crop[1], res)
    y = np.arange(crop[2] + res / 2, crop[3], res)
    X, Y = np.meshgrid(x, y)
    xy = np.c_[X.ravel(), Y.ravel()]
    p = w2i(xy + E0N0)
    h, w = rgb.shape[:2]
    ok = np.isfinite(p).all(1) & (p[:, 0] >= 0) & (p[:, 0] <= w - 1) & (p[:, 1] >= 0) & (p[:, 1] <= h - 1)
    ok &= visible(xy)
    img = np.asarray(rgb, float)
    img = img / 255.0 if img.max() > 1.5 else img
    out = np.zeros((len(xy), 4))
    pc = np.nan_to_num(p[ok]).T[::-1]                                    # (row, col)
    for k in range(3):
        out[ok, k] = map_coordinates(img[..., k], pc, order=1)
    out[ok, 3] = 1.0
    return out.reshape(len(y), len(x), 4).clip(0, 1)


def draw_clip(ax_m, ax_i, clip, norm, segs, small=False):
    """Map and camera-image panels of one clip, with the same thinned nodes in both."""
    from matplotlib.path import Path as MPath
    plat, site, view, vid = _clip_info(clip)
    d = nodes_all(clip)
    crop = clip_crop(d, ax_m)
    d = d[(d.x >= crop[0]) & (d.x <= crop[1]) & (d.y >= crop[2]) & (d.y <= crop[3])].reset_index(drop=True)
    good, bad = d[d.reason.isna()].reset_index(drop=True), d[d.reason.notna()].reset_index(drop=True)
    # ---- background panels
    ax_m.imshow(ortho_local(crop, 0.05), extent=crop, interpolation="none")
    col = OKABE["sky"] if plat == "tripod" else OKABE["orange"]
    rgb, w2i, n_med, frame_outline = clip_frame(clip)
    if plat == "tripod":
        fp, c, _ = tripod_footprint(view)
        ax_m.add_patch(Polygon(fp, closed=True, fill=False, ec=col, lw=1.2, zorder=5))
        ax_m.plot(*c, "^", c="white", mec="k", mew=0.7, ms=5 if small else 7, zorder=11, clip_on=True)
        fpath = MPath(fp)
        visible = fpath.contains_points
    else:
        # footprint of the frame shown in (b) (not the union of all hover frames)
        ax_m.add_patch(Polygon(loc(frame_outline), closed=True, fill=False, ec=col, lw=1.2, zorder=5))
        visible = lambda xy: np.ones(len(xy), bool)                       # nadir: whole frame
    ax_m.set_xlim(crop[0], crop[1]); ax_m.set_ylim(crop[2], crop[3]); ax_m.set_aspect("equal")
    h, w = rgb.shape[:2]
    if ORTHO_FRAME:                       # the median frame projected on the water plane, in its view
        ax_m.imshow(projected_frame(rgb, w2i, crop, visible), extent=crop, origin="lower",
                    interpolation="antialiased", zorder=0.5)
    ax_i.imshow(rgb, interpolation="antialiased")
    ax_i.set_xlim(0, w); ax_i.set_ylim(h, 0)
    ax_i.set_xticks([]); ax_i.set_yticks([])

    def inside(p):
        return np.isfinite(p).all(1) & (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)

    grid_vis = visible
    if plat == "tripod" and len(d):
        # graticule only up to the farthest processed water window from the camera: beyond it the
        # view is the far bank and the horizon, where the water-plane projection means nothing
        cxy = np.asarray(c, float).ravel()[:2]
        rmax = np.hypot(d.x - cxy[0], d.y - cxy[1]).max() + 1.0
        grid_vis = lambda xy: visible(xy) & (np.hypot(xy[:, 0] - cxy[0], xy[:, 1] - cxy[1]) <= rmax)
    draw_world_grid(ax_m, ax_i, crop, w2i, inside, grid_vis, small,
                    edges=("bottom", "left", "right"))
    # ---- speed field: FIELD_CELL cells with valid PIV (median of the nodes), coloured by speed
    #      and faded by the relative SE; the same cells projected into the camera view
    from matplotlib.collections import PolyCollection
    w_in, _ = _ax_inches(ax_m)
    m_per_in = (crop[1] - crop[0]) / w_in
    q = None
    vis = lambda dd: visible(dd[["x", "y"]].values)
    cells = pd.DataFrame()
    if len(good):
        gg = good.assign(ix=np.floor(good.x / FIELD_CELL).astype(int), iy=np.floor(good.y / FIELD_CELL).astype(int))
        cells = gg.groupby(["ix", "iy"]).agg(u=("u_ms", "median"), v=("v_ms", "median"),
                                             rel_se=("rel_se", "median"), n=("u_ms", "size")).reset_index()
        cells["x"] = (cells.ix + 0.5) * FIELD_CELL
        cells["y"] = (cells.iy + 0.5) * FIELD_CELL
        cells["speed"] = np.hypot(cells.u, cells.v)
        # uniform opacity: the kept windows' SE/|u| is a few % (median 2-3 %), far below what an
        # opacity scale can show, so it is stated in the text instead (info["se"])
        fc = plt.cm.viridis(norm(cells.speed.values))
        fc[:, 3] = 1.0                    # map: opaque (the background must not show through)
        sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float) * FIELD_CELL
        corners = np.c_[cells.ix, cells.iy].astype(float)[:, None, :] * FIELD_CELL + sq[None]
        ax_m.add_collection(PolyCollection(corners, facecolors=fc, edgecolors="none", zorder=4.8))
        ci = w2i(corners.reshape(-1, 2) + E0N0).reshape(-1, 4, 2)
        oki = np.isfinite(ci).all((1, 2)) & inside(w2i(np.c_[cells.x, cells.y] + E0N0)) & vis(cells)
        ax_i.add_collection(PolyCollection(ci[oki], facecolors=np.c_[fc[oki, :3], np.full(int(oki.sum()), FIELD_ALPHA)], edgecolors="none", zorder=4.8))
        # ---- direction: the same arrows in both panels (cells seen by the camera, no overlap in
        #      either panel), white with a black outline
        p0 = w2i(np.c_[cells.x, cells.y] + E0N0)
        p1 = w2i(np.c_[cells.x, cells.y] + E0N0 + ARROW_T * np.c_[cells.u, cells.v])
        ok = oki & np.isfinite(p1).all(1)
        dm = np.median(cells.speed) / MAP_SCALE * m_per_in                 # one map arrow length (m)
        di = np.median(np.hypot(*(p1 - p0)[ok].T)) if ok.any() else np.inf   # one image arrow (px)
        cand = np.flatnonzero(ok)
        sel = cand[thin_both(cells[["x", "y"]].values[cand], cells[["u", "v"]].values[cand],
                             p0[cand], (p1 - p0)[cand], cells.rel_se.values[cand], dm, di)]
        g = cells.iloc[sel]
        style = dict(color="white", edgecolor="black", linewidth=0.6, headwidth=3.0, headlength=3.4,
                     headaxislength=3.0, zorder=6)
        q = ax_m.quiver(g.x, g.y, g.u, g.v, scale=MAP_SCALE, scale_units="inches",
                        width=0.011 if small else 0.009, **style)
        dxy = (p1 - p0)[sel]
        ax_i.quiver(p0[sel, 0], p0[sel, 1], dxy[:, 0], dxy[:, 1], angles="xy", scale_units="xy", scale=1,
                    width=0.006 if small else 0.0045, **style)
    else:
        dm, di = 0.8 / MAP_SCALE * m_per_in, 0.05 * w
    # ---- water without a valid velocity: FIELD_CELL cells with processed windows but no kept
    #      node, shaded by the majority class of their rejections, same cells in both panels
    if len(bad):
        bb = bad.assign(ix=np.floor(bad.x / FIELD_CELL).astype(int), iy=np.floor(bad.y / FIELD_CELL).astype(int),
                        cls=bad.reason.map(REJECT_CLASS))
        rc = bb.groupby(["ix", "iy"]).cls.agg(lambda c: c.value_counts().index[0]).reset_index()
        if len(cells):
            have = set(zip(cells.ix, cells.iy))
            rc = rc[[(i, j) not in have for i, j in zip(rc.ix, rc.iy)]]
        sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float) * FIELD_CELL
        for cls, (fcol, hatch, _) in CLASS_STYLE.items():
            r = rc[rc.cls == cls]
            if not len(r):
                continue
            corners = np.c_[r.ix, r.iy].astype(float)[:, None, :] * FIELD_CELL + sq[None]
            ax_m.add_collection(PolyCollection(corners, facecolors=[fcol], hatch=hatch, edgecolors=[(0, 0, 0, 0.55)],
                                               linewidths=0, zorder=4.7))
            ci = w2i(corners.reshape(-1, 2) + E0N0).reshape(-1, 4, 2)
            ctr = np.c_[(r.ix + 0.5) * FIELD_CELL, (r.iy + 0.5) * FIELD_CELL]
            oki = np.isfinite(ci).all((1, 2)) & inside(w2i(ctr + E0N0)) & visible(ctr)
            ax_i.add_collection(PolyCollection(ci[oki], facecolors=[fcol], hatch=hatch, edgecolors=[(0, 0, 0, 0.55)],
                                               linewidths=0, zorder=4.7))
    counts = bad.reason.value_counts().to_dict()
    class_counts = bad.reason.map(REJECT_CLASS).value_counts().to_dict()
    kept = "; ".join(f"{m}: {int((good['mode'] == m).sum())} of {int((d['mode'] == m).sum())}"
                     for m in ("grid", "image") if (d["mode"] == m).any())
    rs = good.rel_se[np.isfinite(good.rel_se)] if len(good) else pd.Series(dtype=float)
    se = (100 * rs.median(), 100 * rs.quantile(0.9)) if len(rs) else (np.nan, np.nan)
    return dict(plat=plat, site=site, when=_when(vid), n_good=len(good), n_all=len(d), q=q, kept=kept, se=se,
                rejected=counts, classes=class_counts, crop=crop, n_median=n_med, n_arrows=0 if q is None else len(q.U))


def uncertainty_key(ax, norm, x0=0.0, y0=0.5, dy=0.16):
    """Cell opacity key (relative SE) in an axes (axes coordinates)."""
    for i, r in enumerate((0.05, 0.15, 0.30)):
        c = arrow_rgba(np.array([1.0]), np.array([r]), norm)[0]
        c[3] *= FIELD_ALPHA
        ax.add_patch(plt.Rectangle((x0, y0 - dy * i - 0.06), 0.22, 0.12, transform=ax.transAxes, fc=c, ec="0.5",
                                   lw=0.4))
        ax.text(x0 + 0.30, y0 - dy * i, rf"{100 * r:.0f}\,\%", transform=ax.transAxes, va="center", fontsize=7)
    ax.text(x0, y0 + dy, r"SE\,/\,$|u|$", transform=ax.transAxes, fontsize=7, va="center")


def reason_handles(counts=None, only=None):
    """Legend patches of the classes of water without a valid velocity (window counts if given)."""
    from matplotlib.patches import Patch
    out = []
    for cls, (fcol, hatch, lab) in CLASS_STYLE.items():
        if only is not None and not only.get(cls):
            continue
        if counts is not None:
            if not counts.get(cls):
                continue
            lab = f"{lab} ({counts[cls]})"
        out.append(Patch(fc=fcol, hatch=hatch, ec="black", lw=0.4, label=lab))
    return out


def where_name(site):
    return {"XS5": "XS5", "XS7": "XS7 (north channel)", "XS7aux": "XS7aux (south channel)"}[site]


def arrow_key(ax, q, small=False):
    """Reference arrow (1 m/s) in the lower right of the map panel."""
    import matplotlib.patheffects as pe
    if q is None:
        return
    k = ax.quiverkey(q, 0.06, 0.93, 1.0, r"1 m\,s$^{-1}$", labelpos="E", coordinates="axes",
                     fontproperties=dict(size=6 if small else 7), labelcolor="white")
    k.text.set_path_effects([pe.withStroke(linewidth=1.5, foreground="black", alpha=0.8)])


def legend_row(fig, x, y, fontsize, classes=None):
    """One frameless legend row: the classes of water without a valid velocity (those present)."""
    fig.legend(handles=reason_handles(only=classes), loc="lower left", bbox_to_anchor=(x, y), ncol=3, fontsize=fontsize,
               frameon=False, handlelength=1.6, handletextpad=0.4, columnspacing=1.4, borderaxespad=0)


def caption_pk6(clip, info):
    name = clip
    rej = ", ".join(f"{k} {v}" for k, v in sorted(info["rejected"].items(), key=lambda kv: -kv[1]))
    clock = (" Time from the sun's position in the frames; the file-name time is 7 h ahead."
             if "~" in info["when"] else "")
    return (f"Surface velocity from {name} ({info['plat']}, {where_name(info['site'])}, {info['when']}).{clock} "
            f"(a) Orthorectified on the 2 cm orthoimage; "
            + (f"blue outline: camera view (ground resolution <= {VIEW_RES_MAX:g} m per pixel). "
               if info["plat"] == "tripod" else "orange outline: area of the frame shown in (b). ")
            + f"(b) Camera view, median of {info['n_median']} "
            f"frames. Colour: surface speed in 1 m cells (median of the PIV windows); arrows: flow direction, the "
            f"same arrows in (a) and (b), in (b) the drift over {ARROW_T:g} s. Dotted lines in (b): map x, y lines. "
            f"Shaded or hatched cells: water without a valid velocity. PIV windows kept: {info['kept']}. "
            f"Relative standard error of the kept windows, SE/|u|: median {info['se'][0]:.0f} %, 90 % below "
            f"{info['se'][1]:.0f} %. Rejected windows by reason: {rej}.")


def pk6(clip):
    """One clip: (a) map, (b) camera image (median background), same nodes in both. Statistics and
    drawing notes go to pk6_<clip>_caption.txt, not into the figure."""
    norm = Normalize(0, VMAX)
    fig = plt.figure(figsize=(FULL_WIDTH, 0.40 * FULL_WIDTH))
    ax_m = fig.add_axes([0.07, 0.20, 0.32, 0.70])
    ax_i = fig.add_axes([0.455, 0.20, 0.445, 0.70])
    info = draw_clip(ax_m, ax_i, clip, norm, mesh_boundary())
    ax_m.set_anchor("N"); ax_i.set_anchor("N")                    # tops (and titles) aligned
    ax_m.set_xlabel(r"$x$ (m)", fontsize=8, labelpad=1); ax_m.set_ylabel(r"$y$ (m)", fontsize=8)
    ax_m.tick_params(labelsize=7)
    ax_m.set_title("(a) Orthorectified", fontsize=9, loc="left", pad=3)
    ax_i.set_title("(b) Camera view", fontsize=9, loc="left", pad=3)
    arrow_key(ax_m, info["q"])
    ax_i.apply_aspect(); pos = ax_i.get_position()
    cax = fig.add_axes([0.945, pos.y0, 0.012, pos.height])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"), cax=cax)
    cb.set_label(r"surface speed (m\,s$^{-1}$)", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    legend_row(fig, pos.x0, 0.035, 7, info["classes"])
    save(fig, f"pk6_{clip}")
    (PUB / f"pk6_{clip}_caption.txt").write_text(caption_pk6(clip, info) + "\n")


SITE_PAGES = {"XS5": ["MVI_0175", "MVI_0176", "MVI_0177", "MVI_0178", "GOPR0489", "GOPR0492"],
              "XS7": ["MVI_0179", "MVI_0181", "MVI_0193", "MVI_0194", "MVI_0195", "GOPR0493", "GOPR0494"],
              "XS7aux": ["MVI_0185", "MVI_0186", "MVI_0187"]}
ROWS_PER_PAGE = 4
ALL_CLIPS = [c for v in SITE_PAGES.values() for c in v]


def ps(site):
    """Supplement pages of one site: one row per clip (map | camera view), <= ROWS_PER_PAGE rows.
    Per-clip statistics go to ps_<site>_<page>_caption.txt."""
    norm = Normalize(0, VMAX)
    segs = mesh_boundary()
    clips = [c for c in SITE_PAGES[site] if nodes_all(c).shape[0]]
    pages = [clips[i:i + ROWS_PER_PAGE] for i in range(0, len(clips), ROWS_PER_PAGE)]
    reasons_all = {}
    for ip, page in enumerate(pages, 1):
        n = len(page)
        row_h, top, bot = 2.0, 0.10, 0.62                       # inches
        H = n * row_h + top + bot
        fig = plt.figure(figsize=(FULL_WIDTH, H))
        ph = row_h - 0.30
        x_m, map_w = 0.45, 2.15
        x_i = x_m + map_w + 0.45
        img_w = FULL_WIDTH - x_i - 0.42                        # room for right-edge graticule labels
        lines, classes = [], {}
        for r, clip in enumerate(page):
            y = H - top - (r + 1) * row_h + 0.22
            ax_m = fig.add_axes([x_m / FULL_WIDTH, y / H, map_w / FULL_WIDTH, ph / H])
            ax_i = fig.add_axes([x_i / FULL_WIDTH, y / H, img_w / FULL_WIDTH, ph / H])
            info = draw_clip(ax_m, ax_i, clip, norm, segs, small=True)
            for k, v in info["rejected"].items():
                reasons_all[k] = reasons_all.get(k, 0) + v
            for k, v in info["classes"].items():
                classes[k] = classes.get(k, 0) + v
            ax_m.tick_params(labelsize=6, length=2, pad=1)
            ax_m.set_ylabel(r"$y$ (m)", fontsize=7, labelpad=1)
            if r == n - 1:
                ax_m.set_xlabel(r"$x$ (m)", fontsize=7, labelpad=1)
            ax_i.set_anchor("W")
            lab = "abcdefgh"[r]
            name = clip.replace("_", r"\_")
            ax_m.set_title(rf"({lab}) {name}, {info['plat']}, {info['when']}", fontsize=7.5, loc="left", pad=2)
            if r == 0:
                arrow_key(ax_m, info["q"], small=True)
            lines.append(f"({lab}) {clip}, {info['plat']}, {info['when']}: kept {info['kept']}; "
                         f"SE/|u| median {info['se'][0]:.0f} %, 90 % below {info['se'][1]:.0f} %; "
                         f"median of {info['n_median']} frames.")
        cax = fig.add_axes([x_m / FULL_WIDTH, 0.30 / H, 1.9 / FULL_WIDTH, 0.09 / H])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"), cax=cax, orientation="horizontal")
        cb.set_label(r"surface speed (m\,s$^{-1}$)", fontsize=7, labelpad=1)
        cb.ax.tick_params(labelsize=6, length=2)
        legend_row(fig, x_i / FULL_WIDTH, 0.22 / H, 6.5, classes)
        save(fig, f"ps_{site}_{ip}")
        (PUB / f"ps_{site}_{ip}_caption.txt").write_text(
            f"Surface velocity by clip, {where_name(site)}"
            + (f" (part {ip} of {len(pages)})" if len(pages) > 1 else "") + ". Left: orthorectified; right: "
            f"camera view (median frame). Colour: surface speed in 1 m cells; arrows: flow direction, the same "
            f"arrows in both panels, in the camera view the drift over {ARROW_T:g} s; dotted lines: map x, y lines. "
            "Shaded or hatched cells: water without a valid velocity.\n" + "\n".join(lines) + "\n")
    (PUB / f"ps_{site}_rejected.json").write_text(json.dumps(reasons_all, indent=1))


if __name__ == "__main__":
    for f in sys.argv[1:] or ["pk2", "pk3", "pk4", "pk5", "ps"]:
        if f.startswith("pk6"):          # pk6 (all clips) or pk6:MVI_0176
            for c in (f.split(":")[1:] or ALL_CLIPS):
                pk6(c)
        elif f == "ps_all":              # all sites, merged into ps_all.pdf (+ ps_all_captions.txt)
            import subprocess
            for site in SITE_PAGES:
                ps(site)
            parts = sorted(PUB.glob("ps_*_[0-9].pdf"), key=lambda p: (list(SITE_PAGES).index(
                p.stem.rsplit("_", 1)[0][3:]), p.stem))
            subprocess.run(["gs", "-q", "-dBATCH", "-dNOPAUSE", "-sDEVICE=pdfwrite",
                            f"-sOutputFile={PUB / 'ps_all.pdf'}", *map(str, parts)], check=True)
            caps = [PUB / f"{p.stem}_caption.txt" for p in parts]
            (PUB / "ps_all_captions.txt").write_text("".join(f"## {c.stem[:-8]}\n{c.read_text()}\n" for c in caps))
            for p in parts + caps:
                p.unlink()
            print(PUB / "ps_all.pdf")
        elif f.startswith("ps"):         # ps (all sites) or ps:XS5
            for site in (f.split(":")[1:] or list(SITE_PAGES)):
                ps(site)
        else:
            globals()[f]()
