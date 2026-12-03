"""Ensemble PIV of a Parkdale tripod clip, on frames projected onto the water surface.

Per clip:
1. Registration to the GCP image (the image the camera model of camera.py was solved on):
   SIFT matches on land between the GCP image and frame 0 -> homography S0 (the tripod
   shifts by 5-10 px between clips at XS5; a homography is exact for a pure rotation).
2. Stabilisation within the clip: land features of frame 0 tracked with pyramidal
   Lucas-Kanade, a similarity transform per frame (RANSAC), as for North Santiam.
3. Projection: every frame is resampled onto a north-up grid on the water plane z = WSE
   (RES m per px) through ref -> frame k and the camera model: one warpPerspective per frame.
4. Ensemble PIV on the projected frames, as cases/north_santiam/piv/piv.py: band-pass
   (difference of Gaussians), running temporal mean of +-BG_HALF frames subtracted, OpenPIV
   normalised FFT correlation of frame k with k+g summed over the clip (cross-spectra
   accumulated per gap and time block), window-overlap weight removed, Gaussian sub-pixel
   peak. Displacements are metric directly (grid is metric, north-up).

Image resolution on the water varies a lot in an oblique view: across the view ~f/range
px per m, along the range direction a further factor height/range less. Each node records
the range from the camera and the along-range resolution, for the quality control.

Usage (PIV environment):
  /storage/work/axt5780/envs/piv/bin/python tripod_piv.py XS5 MVI_0175 [--max-frames N]
Writes DATA/analysis/videos/piv/<clip>/: registration.npz, ensemble.npz, piv_<clip>.csv,
piv_summary.json, mean_frame.png (time-mean projected frame, for checking).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from openpiv import pyprocess

from camera import PIV_OUT, load
from footprints import VID

MODEL = Path(__file__).resolve().parents[1] / "model"
# clip -> (camera view of camera.py, video); the site is the view's site
CLIPS = {
    "MVI_0175": ("XS5", "CanonELPH360HS/20180320/20180320_103526_MVI_0175_XS5.MP4"),
    "MVI_0176": ("XS5", "CanonELPH360HS/20180320/20180320_112215_MVI_0176_XS5.MP4"),
    "MVI_0177": ("XS5", "CanonELPH360HS/20180320/20180320_112445_MVI_0177_XS5.MP4"),
    "MVI_0178": ("XS5", "CanonELPH360HS/20180320/20180320_112723_MVI_0178_XS5.MP4"),
    "MVI_0179": ("XS7_20", "CanonELPH360HS/20180320/20180320_133600_MVI_0179_XS7.MP4"),
    "MVI_0181": ("XS7_20", "CanonELPH360HS/20180320/20180320_134600_MVI_0181_XS7.MP4"),
    "MVI_0185": ("XS7aux", "CanonELPH360HS/20180320/20180320_143630_MVI_0185_XS7AUX.MP4"),
    "MVI_0186": ("XS7aux", "CanonELPH360HS/20180320/20180320_144741_MVI_0186_XS7AUX.MP4"),
    "MVI_0187": ("XS7aux", "CanonELPH360HS/20180320/20180320_144845_MVI_0187_XS7AUX.MP4"),
    "MVI_0193": ("XS7_21", "CanonELPH360HS/20180321/20180321_121137_MVI_0193_XS7.MP4"),
    "MVI_0194": ("XS7_21", "CanonELPH360HS/20180321/20180321_124210_MVI_0194_XS7.MP4"),
    "MVI_0195": ("XS7_21", "CanonELPH360HS/20180321/20180321_142445_MVI_0195_XS7.MP4"),
}
# projection grid (UTM 13N, north-up), per site (wet part of the camera footprints + margin)
GRID = {"XS5": (467360.0, 467420.0, 4259895.0, 4259950.0),
        "XS7": (467240.0, 467290.0, 4260020.0, 4260067.0),
        "XS7aux": (467250.0, 467290.0, 4260015.0, 4260050.0)}


# sites processed over the whole camera view (to camera.RES_MAX), not only the model's wetted
# area: at XS7 the cameras see the north channel upstream of the model inflow, where neither the
# orthoimage nor the lidar maps the water. Water there: the model's wet mask where it is mapped,
# else the region of valid velocities and the gaps it encloses (export: water). A motion-energy water test was tried and
# dropped: the band-passed variance follows range and texture, not land vs water.
FULL_VIEW = {"XS7", "XS7aux"}


def clip_site(clip):
    """(site, camera model) of a clip."""
    cam = load(CLIPS[clip][0])
    return cam["site"], cam
RES = 0.05                  # m per projected px
WS, OV = 32, 16             # interrogation window / overlap (projected px): 1.6 m, 0.8 m grid
GAPS = tuple(int(g) for g in os.environ.get("PIV_GAPS", "1,2,3,4,6,8").split(","))
NBLOCK = 5                  # time blocks for the standard error
DOG = (0.8, 5.0)            # band-pass sigmas (projected px)
BG_HALF = int(os.environ.get("PIV_BG_HALF", "25"))
# background removal: "diff" correlates consecutive-frame differences D_k = I_{k+1} - I_k (removes
# anything stationary or slowly varying, e.g. the bed seen through clear water, with no window
# length to choose; cases/vgc2020/piv/ortho_piv.py), "mean" subtracts the running mean of
# +-BG_HALF frames (the earlier runs). PIV_SUBDIR: output subfolder of <clip>/ (keeps earlier runs).
BG = os.environ.get("PIV_BG", "mean")
SUBDIR = os.environ.get("PIV_SUBDIR", "")
# pool(): mask the correlation within ZMASK_PX of zero displacement before the peak search (a
# stationary texture, e.g. the bed, peaks there; displacements below 1 px are not measurements
# anyway, piv_select.RESOLVABLE_PX), so a moving-surface peak beside it is found
ZMASK = os.environ.get("PIV_ZMASK", "0") == "1"
ZMASK_PX = 1.0
# pooled ensembles: clips of one camera set-up within a short time (steady flow)
POOLS = {"XS5_20": ["MVI_0175", "MVI_0176", "MVI_0177", "MVI_0178"],
         "XS7_20": ["MVI_0179", "MVI_0181"],
         "XS7_21": ["MVI_0193", "MVI_0194", "MVI_0195"],
         "XS7aux_20": ["MVI_0185", "MVI_0186", "MVI_0187"]}
MIN_WATER = 0.9             # min valid (wet and visible) fraction of a window
GAP_TOL = 0.15
WET_BUFFER_M = 2.0          # land for tracking = outside the wet area dilated by this
WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
FPS = 30000 / 1001


def h3(a):
    return np.vstack([a, [0, 0, 1]]) if a.shape == (2, 3) else a


# ------------------------------------------------------------------ masks
def wet_raster():
    z = np.load(MODEL / "wet_mask_0p5m.npz")
    return z["wet"], float(z["xa"]), float(z["ya"]), float(z["r"])


def mapped_lookup(E, N):
    """True where the model's wetted area is mapped (orthoimage coverage of the wet mask): there
    the wet mask says water or dry; elsewhere it says nothing."""
    z = np.load(MODEL / "wet_mask_0p5m.npz")
    cov, xa, ya, r = z["covered"], float(z["xa"]), float(z["ya"]), float(z["r"])
    E, N = np.asarray(E, float), np.asarray(N, float)
    ix = np.clip(((E - xa) / r).astype(int), 0, cov.shape[1] - 1)
    iy = np.clip(((N - ya) / r).astype(int), 0, cov.shape[0] - 1)
    inside = (E >= xa) & (N >= ya) & (E < xa + cov.shape[1] * r) & (N < ya + cov.shape[0] * r)
    return cov[iy, ix] & inside


def wet_in_image(Hwi, shape, buffer_m=0.0):
    """Wet area (dilated by buffer_m) in the image; Hwi maps image px -> world (UTM)."""
    from scipy import ndimage
    wet, xa, ya, r = wet_raster()
    if buffer_m > 0:
        k = int(round(buffer_m / r))
        yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
        wet = ndimage.binary_dilation(wet, xx ** 2 + yy ** 2 <= k * k)
    # raster row iy = (y - ya) / r (row 0 = south)
    Rm = np.array([[1 / r, 0, -xa / r], [0, 1 / r, -ya / r], [0, 0, 1]])
    m = cv2.warpPerspective(wet.astype(np.uint8), Rm @ Hwi, (shape[1], shape[0]),
                            flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST) > 0
    # pixels at/above the horizon of the water plane are not water
    hh, ww = shape
    uu, vv = np.meshgrid(np.arange(ww), np.arange(hh))
    wgt = Hwi[2, 0] * uu + Hwi[2, 1] * vv + Hwi[2, 2]
    return m & (wgt > 0) if np.median(wgt) > 0 else m & (wgt < 0)


def grid_wet(site):
    x0, x1, y0, y1 = GRID[site]
    nx, ny = int(round((x1 - x0) / RES)), int(round((y1 - y0) / RES))
    wet, xa, ya, r = wet_raster()
    xc = x0 + (np.arange(nx) + 0.5) * RES
    yc = y1 - (np.arange(ny) + 0.5) * RES
    ix = ((xc - xa) / r).astype(int)
    iy = ((yc - ya) / r).astype(int)
    return wet[np.ix_(iy, ix)]


# ------------------------------------------------------------------ registration
def red_annotation_mask(path):
    col = cv2.imread(str(path)).astype(int)
    red = (col[..., 2] > 200) & (col[..., 1] < 60) & (col[..., 0] < 60)
    return cv2.dilate(red.astype(np.uint8), np.ones((25, 25))) > 0


def register(clip, cam, max_frames=None):
    """S0 (ref px -> frame-0 px) and A[k] (frame-0 px -> frame-k px, similarity)."""
    _, rel = CLIPS[clip]
    ref_path = VID / cam["image"]
    ref = cv2.imread(str(ref_path), 0)
    Hwi = np.linalg.inv(np.array(cam["H_world_to_image"]))
    land_ref = ~wet_in_image(Hwi, ref.shape, WET_BUFFER_M) & ~red_annotation_mask(ref_path)
    cap = cv2.VideoCapture(str(VID / rel))
    ok, f0 = cap.read()
    g0 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(8000)
    k0, d0 = sift.detectAndCompute(ref, land_ref.astype(np.uint8))
    k1, d1 = sift.detectAndCompute(g0, None)
    m = [a for a, b in cv2.BFMatcher().knnMatch(d0, d1, k=2) if a.distance < 0.7 * b.distance]
    src = np.float32([k0[a.queryIdx].pt for a in m])
    dst = np.float32([k1[a.trainIdx].pt for a in m])
    S0, inl = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)
    res = cv2.perspectiveTransform(src[inl.ravel() == 1][None], S0)[0] - dst[inl.ravel() == 1]
    reg = dict(n_match=len(m), n_inlier=int(inl.sum()),
               rms_px=float(np.sqrt((res ** 2).sum(1).mean())))
    # land in frame 0 (ref land mask carried over)
    land0 = cv2.warpPerspective(land_ref.astype(np.uint8), S0, (g0.shape[1], g0.shape[0])) > 0
    s = 0.5
    g0s = cv2.resize(g0, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    land0s = cv2.resize(land0.astype(np.uint8), (g0s.shape[1], g0s.shape[0]),
                        interpolation=cv2.INTER_NEAREST)
    p0 = cv2.goodFeaturesToTrack(g0s, 4000, 0.01, 8, mask=land0s)
    A, stats, prev = [np.eye(2, 3)], [(len(p0), len(p0), 0.0)], np.eye(2, 3, dtype=np.float32)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n = n if max_frames is None else min(n, max_frames)
    while len(A) < n:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY)
        guess = (p0.reshape(-1, 2) @ prev[:, :2].T + prev[:, 2]).reshape(-1, 1, 2).astype(np.float32)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(g0s, g, p0, guess, winSize=(31, 31), maxLevel=3,
                                             flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        st = st.ravel() == 1
        a, inl2 = cv2.estimateAffinePartial2D(p0[st], p1[st], method=cv2.RANSAC,
                                              ransacReprojThreshold=0.75, maxIters=5000)
        inl2 = inl2.ravel().astype(bool)
        a, _ = cv2.estimateAffinePartial2D(p0[st][inl2], p1[st][inl2], method=cv2.LMEDS)
        r = (p0[st][inl2].reshape(-1, 2) @ a[:, :2].T + a[:, 2]) - p1[st][inl2].reshape(-1, 2)
        A.append(a)
        stats.append((inl2.sum(), st.sum(), np.sqrt((r ** 2).sum(1).mean()) / s))
        prev = a.astype(np.float32)
    A = np.array(A)
    A[:, :, 2] /= s
    return S0, A, np.array(stats), reg


# ------------------------------------------------------------------ frames
def projected_frames(clip, cam, S0, A, n):
    """Yield (k, frame k projected on the water grid, float32 grey)."""
    _, rel = CLIPS[clip]
    x0, x1, y0, y1 = GRID[cam["site"]]
    nx, ny = int(round((x1 - x0) / RES)), int(round((y1 - y0) / RES))
    G = np.array([[RES, 0, x0 + RES / 2], [0, -RES, y1 - RES / 2], [0, 0, 1]])  # grid px -> UTM
    Hw = np.array(cam["H_world_to_image"])                                     # UTM -> ref px
    cap = cv2.VideoCapture(str(VID / rel))
    for k in range(n):
        ok, fr = cap.read()
        if not ok:
            break
        M = h3(A[k]) @ S0 @ Hw @ G            # grid px -> frame-k px
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        yield k, cv2.warpPerspective(g, M, (nx, ny), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float32)


def visible_mask(clip, cam, S0):
    """Grid px that are wet, inside frame 0 and below the horizon."""
    site = cam["site"]
    x0, x1, y0, y1 = GRID[site]
    nx, ny = int(round((x1 - x0) / RES)), int(round((y1 - y0) / RES))
    G = np.array([[RES, 0, x0 + RES / 2], [0, -RES, y1 - RES / 2], [0, 0, 1]])
    M = S0 @ np.array(cam["H_world_to_image"]) @ G
    jj, ii = np.meshgrid(np.arange(nx), np.arange(ny))
    p = np.stack([jj, ii, np.ones_like(jj)], -1).reshape(-1, 3) @ M.T
    u, v = p[:, 0] / p[:, 2], p[:, 1] / p[:, 2]
    ok = (p[:, 2] > 0) & (u >= 8) & (u < cam["width"] - 8) & (v >= 8) & (v < cam["height"] - 8)
    if site in FULL_VIEW:                      # the camera view to RES_MAX m per px
        from matplotlib.path import Path as MPath
        from camera import water_footprint
        E = x0 + (jj.ravel() + 0.5) * RES
        N = y1 - (ii.ravel() + 0.5) * RES
        fp = MPath(np.asarray(water_footprint(cam)))
        return (ok & fp.contains_points(np.c_[E, N])).reshape(ny, nx)
    return ok.reshape(ny, nx) & grid_wet(site)


def temporal_highpass(frames, half):
    """(k, frame_k - mean(frames k-half..k+half)); window truncated at the clip ends."""
    D, S, nxt = deque(), None, None

    def out():
        return nxt, (D[nxt - D[0][0]][1] - S / len(D)).astype(np.float32)

    for k, img in frames:
        nxt = k if nxt is None else nxt
        D.append((k, img))
        S = img.astype(np.float64) if S is None else S + img
        while D[-1][0] - nxt >= half:
            yield out()
            nxt += 1
            while D[0][0] < nxt - half:
                S -= D.popleft()[1]
    while D and nxt <= D[-1][0]:
        yield out()
        nxt += 1
        while D[0][0] < nxt - half:
            S -= D.popleft()[1]


def frame_diff(frames):
    """(k, frame_{k+1} - frame_k): consecutive differences of the (band-passed) frames."""
    prev = None
    for k, img in frames:
        if prev is not None:
            yield k - 1, (img - prev[1]).astype(np.float32)
        prev = (k, img)


def background_removed(frames):
    return frame_diff(frames) if BG == "diff" else temporal_highpass(frames, BG_HALF)


def bandpass(img):
    return cv2.GaussianBlur(img, (0, 0), DOG[0]) - cv2.GaussianBlur(img, (0, 0), DOG[1])


# ------------------------------------------------------------------ PIV
def run(clip, max_frames=None):
    import scipy.fft as sf
    site, cam = clip_site(clip)
    out = PIV_OUT / clip / SUBDIR
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    regf = PIV_OUT / clip / "registration.npz"
    reg = None
    if regf.exists():
        z = np.load(regf)
        S0, A = z["S0"], z["A"][:max_frames] if max_frames else z["A"]
        print(f"{clip}: registration reused ({len(A)} frames); background {BG}", flush=True)
    else:
        S0, A, stats, reg = register(clip, cam, max_frames)
        if max_frames is None:
            np.savez(regf, S0=S0, A=A, stats=stats)
        print(f"{clip}: GCP image -> frame 0: {reg['n_inlier']}/{reg['n_match']} inliers, "
              f"rms {reg['rms_px']:.2f} px; stabilised {len(A)} frames, median "
              f"{np.median(stats[1:, 0]):.0f} land inliers, residual {np.median(stats[1:, 2]):.2f} px "
              f"({time.time() - t0:.0f} s)", flush=True)
    n = len(A)

    vis = visible_mask(clip, cam, S0).astype(np.float32)
    ny, nx = vis.shape
    nr, nc = pyprocess.get_field_shape((ny, nx), (WS, WS), (OV, OV))
    x, y = pyprocess.get_coordinates((ny, nx), WS, OV)
    y = np.flipud(y) if y[0, 0] > y[-1, 0] else y           # row 0 = top (north)
    wfrac = pyprocess.sliding_window_array(vis, (WS, WS), (OV, OV)).mean((1, 2))
    sel = np.flatnonzero(wfrac >= MIN_WATER)
    print(f"  grid {nr} x {nc}, {len(sel)} water windows", flush=True)

    F, L = 2 * WS, WS
    lag = np.arange(L) - L // 2
    Wt = (np.outer(WS - np.abs(lag), WS - np.abs(lag)).clip(1) / WS ** 2).astype(np.float32)
    acc = {g: np.zeros((NBLOCK, len(sel), F, F // 2 + 1), np.complex64) for g in GAPS}
    cnt = {g: np.zeros(NBLOCK, int) for g in GAPS}
    buf, mean_img, nmean = {}, np.zeros((ny, nx)), 0
    t0 = time.time()

    def pre(stream):
        nonlocal mean_img, nmean
        for k, img in stream:
            mean_img += img
            nmean += 1
            yield k, bandpass(img)

    energy, nen = np.zeros(len(sel)), 0           # time variance of the band-passed windows
    for k, img in background_removed(pre(projected_frames(clip, cam, S0, A, n))):
        win = pyprocess.sliding_window_array(img, (WS, WS), (OV, OV))[sel]
        energy += (win.astype(np.float64) ** 2).mean((1, 2)); nen += 1
        win = pyprocess.normalize_intensity(win).astype(np.float32)
        buf[k] = sf.rfft2(win, s=(F, F), workers=WORKERS)
        for g in GAPS:
            if k - g in buf:
                b = min(NBLOCK - 1, (k - g) * NBLOCK // n)
                acc[g][b] += np.conj(buf[k - g]) * buf[k]
                cnt[g][b] += 1
        buf.pop(k - max(GAPS), None)
        if k % 200 == 0:
            print(f"  frame {k}/{n}  {(time.time() - t0) / (k + 1):.2f} s/frame", flush=True)
    m = mean_img / max(nmean, 1)
    cv2.imwrite(str(out / "mean_frame.png"), np.clip(m, 0, 255).astype(np.uint8))

    def plane(spec):
        c = sf.fftshift(sf.irfft2(spec, s=(F, F), workers=WORKERS), axes=(1, 2))
        return c[:, F // 2 - L // 2:F // 2 + L // 2, F // 2 - L // 2:F // 2 + L // 2]

    def peaks(corr):
        corr = corr / Wt
        u, v = pyprocess.vectorized_correlation_to_displacements(corr, subpixel_method="gaussian")
        s2n = pyprocess.vectorized_sig2noise_ratio(corr, sig2noise_method="peak2peak", width=2)
        return u, v, s2n

    res = {}
    for g in GAPS:
        u, v, s2n = peaks(plane(acc[g].sum(0) / cnt[g].sum()))
        ub, vb = np.zeros((NBLOCK, len(sel))), np.zeros((NBLOCK, len(sel)))
        for b in range(NBLOCK):
            ub[b], vb[b], _ = peaks(plane(acc[g][b] / max(cnt[g][b], 1)))
        res[g] = dict(u=u, v=v, s2n=s2n, ub=ub, vb=vb, npairs=int(cnt[g].sum()))
    energy /= max(nen, 1)
    np.savez_compressed(out / "ensemble.npz", x=x.ravel()[sel], y=y.ravel()[sel], sel=sel,
                        nr=nr, nc=nc, fps=FPS, gaps=np.array(GAPS), energy=energy,
                        **{f"{k}_{g}": res[g][k] for g in GAPS for k in ("u", "v", "s2n", "ub", "vb")},
                        **{f"npairs_{g}": res[g]["npairs"] for g in GAPS})
    # summed (unnormalised) correlation planes per gap, for pooling clips (pool())
    np.savez_compressed(out / "corr_planes.npz", sel=sel, nr=nr, nc=nc, energy=energy,
                        **{f"sum_{g}": plane(acc[g].sum(0)).astype(np.float32) for g in GAPS},
                        **{f"cnt_{g}": int(cnt[g].sum()) for g in GAPS})
    if reg is not None:
        (PIV_OUT / clip / "registration.json").write_text(json.dumps(reg, indent=1))
    print(f"  ensemble done ({time.time() - t0:.0f} s)", flush=True)
    export(clip)


def export(clip, gap=None, out=None, cam=None, view=None):
    """CSV of the surface velocity (UTM 13N; east, north components) at the chosen gap. For a
    pooled ensemble pass out (its folder), cam and view; clip is then the pool name."""
    import pandas as pd
    if cam is None:
        site, cam = clip_site(clip)
        view = CLIPS[clip][0]
        out = PIV_OUT / clip / SUBDIR
    site = cam["site"]
    z = np.load(out / "ensemble.npz")
    nblock = z[f"ub_{int(z['gaps'][0])}"].shape[0]
    gaps = [int(g) for g in z["gaps"]]
    gap = gap or (4 if 4 in gaps else gaps[len(gaps) // 2])
    fps = float(z["fps"])
    x0, x1, y0, y1 = GRID[site]
    E = x0 + (z["x"] + 0.5) * RES
    N = y1 - (z["y"] + 0.5) * RES

    def vel(g, u, v):
        # OpenPIV with this correlation: u = +columns (east), v = +rows (down = south on this
        # north-up grid; checked with a synthetic shift), so north = -v
        return np.c_[u, -v] * RES / (g / fps)

    V = vel(gap, z[f"u_{gap}"], z[f"v_{gap}"])
    Vb = np.stack([vel(gap, z[f"ub_{gap}"][b], z[f"vb_{gap}"][b]) for b in range(nblock)])
    with np.errstate(all="ignore"):
        if f"wb_{gap}" in z.files:
            # pooled clips: blocks weighted by their frame pairs, as in the pooled correlation
            # (SE of a weighted mean: sum w^2 (x - xbar_w)^2 / (sum w)^2, times n / (n - 1))
            w = np.where(np.isfinite(Vb[..., 0]), z[f"wb_{gap}"], 0.0)[..., None]
            xb = np.nansum(w * Vb, 0) / w.sum(0)
            nb = (w[..., 0] > 0).sum(0)
            se = np.sqrt(np.nansum(w ** 2 * (Vb - xb) ** 2, 0) / w.sum(0) ** 2 * (nb / np.maximum(nb - 1, 1))[:, None])
            se[nb < 2] = np.nan
        else:
            nb = np.isfinite(Vb[..., 0]).sum(0)
            se = np.nanstd(Vb, 0, ddof=1) / np.sqrt(nb)[:, None]
    # geometry: range from the camera and along-range ground resolution (m per image px)
    rng = np.hypot(E - cam["camera_E"], N - cam["camera_N"])
    hc = cam["camera_height_above_water_m"]
    across = rng / cam["f_px"] * np.hypot(1, hc / rng)
    along = across * np.hypot(rng, hc) / hc
    df = pd.DataFrame(dict(East=E, North=N, u_ms=V[:, 0], v_ms=V[:, 1],
                           speed_ms=np.hypot(V[:, 0], V[:, 1]), se_u_ms=se[:, 0], se_v_ms=se[:, 1],
                           s2n=z[f"s2n_{gap}"], range_m=rng, res_across_m=across, res_along_m=along))
    for g in gaps:
        Vg = vel(g, z[f"u_{g}"], z[f"v_{g}"])
        df[f"speed_gap{g}_ms"] = np.hypot(Vg[:, 0], Vg[:, 1])
    cols = [f"speed_gap{g}_ms" for g in gaps if g >= 2][:4]
    sg = df[cols].values
    med = np.median(sg, 1)
    df["gap_spread"] = (sg.max(1) - sg.min(1)) / np.maximum(med, 0.05)
    df["gap_consistent"] = df.gap_spread <= 2 * GAP_TOL
    df["clip"], df["gap_frames"] = clip, gap
    # water: the whole camera view at full-view sites, else the model's wetted area; in_model: the
    # windows the model (and the inversion) covers. log_energy: band-passed variance (diagnostic)
    from drone_piv import wet_lookup
    df["in_model"] = wet_lookup(E, N)
    # full-view sites: the model's wet mask where it is mapped (it knows the gravel bar is dry);
    # where it is not mapped (upstream of the orthoimage), water only where the video shows moving
    # water: windows with a valid velocity and the windows they enclose (holes of that set on the
    # window grid), so the unmapped dry bar is not called water
    df["water"] = df.in_model
    if site in FULL_VIEW:
        from scipy import ndimage
        from piv_select import is_measurement
        nr_, nc_ = int(z["nr"]), int(z["nc"])
        meas = np.zeros(nr_ * nc_, bool)
        meas[z["sel"]] = [is_measurement(r, "tripod", "grid") for r in df.to_dict("records")]
        moving = ndimage.binary_fill_holes(meas.reshape(nr_, nc_)).ravel()[z["sel"]]
        df["water"] = df.in_model | (~mapped_lookup(E, N) & moving)
    if "energy" in z.files:
        df["log_energy"] = np.log10(np.maximum(z["energy"], 1e-12))
    df.to_csv(out / f"piv_{clip}.csv", index=False, float_format="%.4f")
    from piv_select import is_measurement              # the selection used everywhere (incl. >= 1 px)
    good = pd.Series([is_measurement(r, "tripod", "grid") for r in df.to_dict("records")], index=df.index)
    summ = dict(clip=clip, site=site, view=view, background=BG, n_blocks=int(nblock), gap_frames=gap, dt_s=gap / fps, n_nodes=len(df),
                n_good=int(good.sum()), median_speed_good_ms=float(df.speed_ms[good].median()),
                median_speed_by_gap_ms={g: float(df[f"speed_gap{g}_ms"][good].median()) for g in gaps},
                median_se_ms=float(np.hypot(df.se_u_ms, df.se_v_ms)[good].median()),
                npairs={g: int(z[f"npairs_{g}"]) for g in gaps})
    (out / "piv_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ), flush=True)


# ------------------------------------------------------------------ pooled ensembles
def pool(name):
    """Ensemble of a group of clips (POOLS[name]) from their summed correlation planes (in
    <clip>/SUBDIR/corr_planes.npz): per grid window, planes added over the clips that see it and
    divided by their pair count, i.e. one ensemble over all the frame pairs. The clips are the
    blocks of the standard error (each clip's own normalised plane). Same grid for all the clips
    of a site (GRID), so window index = position on the water. Writes PIV_OUT/pool_<name>/SUBDIR."""
    import scipy.fft  # noqa: F401
    clips = POOLS[name] if name in POOLS else [name]           # a single clip: its own planes
    cams = [clip_site(c)[1] for c in clips]
    views = {CLIPS[c][0] for c in clips}
    assert len(views) == 1, f"{name}: clips of different camera views {views}"
    Z = [np.load(PIV_OUT / c / SUBDIR / "corr_planes.npz") for c in clips]
    nr, nc = int(Z[0]["nr"]), int(Z[0]["nc"])
    allw = np.unique(np.concatenate([z["sel"] for z in Z]))
    pos = {w: i for i, w in enumerate(allw)}
    L = WS
    lag = np.arange(L) - L // 2
    Wt = (np.outer(WS - np.abs(lag), WS - np.abs(lag)).clip(1) / WS ** 2).astype(np.float32)

    zm = np.hypot(*np.meshgrid(lag, lag)) < ZMASK_PX if ZMASK else None

    def peaks(corr):
        corr = corr / Wt
        if zm is not None:
            corr = corr.copy()
            corr[:, zm] = np.median(corr.reshape(len(corr), -1), 1)[:, None]
        u, v = pyprocess.vectorized_correlation_to_displacements(corr, subpixel_method="gaussian")
        s2n = pyprocess.vectorized_sig2noise_ratio(corr, sig2noise_method="peak2peak", width=2)
        return u, v, s2n

    res = {}
    for g in GAPS:
        tot = np.zeros((len(allw), L, L), np.float64)
        npair = np.zeros(len(allw))
        ub = np.full((len(clips), len(allw)), np.nan)
        vb = np.full((len(clips), len(allw)), np.nan)
        wb = np.zeros((len(clips), len(allw)))
        for ic, z in enumerate(Z):
            idx = np.array([pos[w] for w in z["sel"]])
            cnt = int(z[f"cnt_{g}"])
            tot[idx] += z[f"sum_{g}"]
            npair[idx] += cnt
            wb[ic, idx] = cnt
            ub[ic, idx], vb[ic, idx], _ = peaks((z[f"sum_{g}"] / max(cnt, 1)).astype(np.float32))
        u, v, s2n = peaks((tot / np.maximum(npair, 1)[:, None, None]).astype(np.float32))
        res[g] = dict(u=u, v=v, s2n=s2n, ub=ub, vb=vb, wb=wb, npairs=int(npair.max()))
    esum, en = np.zeros(len(allw)), np.zeros(len(allw))
    for z in Z:
        if "energy" in z:
            idx = np.array([pos[w] for w in z["sel"]])
            esum[idx] += z["energy"]; en[idx] += 1
    energy = np.where(en > 0, esum / np.maximum(en, 1), np.nan)
    # window coordinates (projected px) as in run(): from the field shape of the site grid
    x0, x1, y0, y1 = GRID[cams[0]["site"]]
    ny, nx = int(round((y1 - y0) / RES)), int(round((x1 - x0) / RES))
    x, y = pyprocess.get_coordinates((ny, nx), WS, OV)
    y = np.flipud(y) if y[0, 0] > y[-1, 0] else y
    out = PIV_OUT / f"pool_{name}" / (SUBDIR + ("_zm" if ZMASK else ""))
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "ensemble.npz", x=x.ravel()[allw], y=y.ravel()[allw], sel=allw,
                        nr=nr, nc=nc, fps=FPS, gaps=np.array(GAPS), energy=energy,
                        **{f"{k}_{g}": res[g][k] for g in GAPS for k in ("u", "v", "s2n", "ub", "vb", "wb")},
                        **{f"npairs_{g}": res[g]["npairs"] for g in GAPS})
    (out / "pool.json").write_text(json.dumps(dict(name=name, clips=clips, view=views.pop(), background=BG,
                                                   zero_lag_mask_px=ZMASK_PX if ZMASK else 0,
                                                   n_windows=int(len(allw))), indent=1))
    export(f"pool_{name}", out=out, cam=cams[0], view=CLIPS[clips[0]][0])


# ------------------------------------------------------------------ image-space PIV
# On the projected grid the far field (range > ~25 m) is resolved by only ~0.15-0.2 m per
# image px along the range, so a 1.6 m window holds ~8-10 image px in that direction and
# most far-field nodes fail the quality checks. In image space every window holds 32 x 32
# real px; at XS5 the flow runs mostly across the view (image x), the well-resolved
# direction. Nodes and displacements are mapped onto the water plane afterwards. The
# displacement per frame varies ~5x from near to far field, so each node uses the largest
# frame gap whose displacement stays below DMAX_PX (OpenPIV peak search is biased beyond ~WS/4).
IMG_GAPS = tuple(int(g) for g in os.environ.get("PIV_IMG_GAPS", "1,2,3,4,6,8,12").split(","))
DMAX_PX = WS / 4
DMIN_PX = 1.0               # displacements below this are too small for the gap-consistency check


def ref_frames(clip, cam, S0, A, n):
    """Yield (k, frame k resampled onto the GCP (reference) image, float32 grey)."""
    _, rel = CLIPS[clip]
    w, h = cam["width"], cam["height"]
    cap = cv2.VideoCapture(str(VID / rel))
    for k in range(n):
        ok, fr = cap.read()
        if not ok:
            break
        M = h3(A[k]) @ S0                       # ref px -> frame-k px
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        yield k, cv2.warpPerspective(g, M, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP
                                     ).astype(np.float32)


def run_image(clip, max_frames=None):
    import scipy.fft as sf
    site, cam = clip_site(clip)
    out = PIV_OUT / clip / "image"
    out.mkdir(parents=True, exist_ok=True)
    regf = PIV_OUT / clip / "registration.npz"
    t0 = time.time()
    if regf.exists() and max_frames is None:
        z = np.load(regf)
        S0, A = z["S0"], z["A"]
        print(f"{clip}: registration reused ({len(A)} frames)", flush=True)
    else:
        S0, A, stats, reg = register(clip, cam, max_frames)
        print(f"{clip}: registered, {reg['n_inlier']} inliers ({time.time() - t0:.0f} s)", flush=True)
    n = len(A) if max_frames is None else min(len(A), max_frames)
    w, h = cam["width"], cam["height"]
    Hwi = np.linalg.inv(np.array(cam["H_world_to_image"]))
    water = wet_in_image(Hwi, (h, w)).astype(np.float32)
    nr, nc = pyprocess.get_field_shape((h, w), (WS, WS), (OV, OV))
    x, y = pyprocess.get_coordinates((h, w), WS, OV)
    y = np.flipud(y) if y[0, 0] > y[-1, 0] else y
    wfrac = pyprocess.sliding_window_array(water, (WS, WS), (OV, OV)).mean((1, 2))
    sel = np.flatnonzero(wfrac >= MIN_WATER)
    print(f"  image grid {nr} x {nc}, {len(sel)} water windows", flush=True)

    F, L = 2 * WS, WS
    lag = np.arange(L) - L // 2
    Wt = (np.outer(WS - np.abs(lag), WS - np.abs(lag)).clip(1) / WS ** 2).astype(np.float32)
    acc = {g: np.zeros((NBLOCK, len(sel), F, F // 2 + 1), np.complex64) for g in IMG_GAPS}
    cnt = {g: np.zeros(NBLOCK, int) for g in IMG_GAPS}
    buf, mean_img, nmean = {}, np.zeros((h, w)), 0
    t0 = time.time()

    def pre(stream):
        nonlocal mean_img, nmean
        for k, img in stream:
            mean_img += img
            nmean += 1
            yield k, bandpass(img)

    for k, img in temporal_highpass(pre(ref_frames(clip, cam, S0, A, n)), BG_HALF):
        win = pyprocess.sliding_window_array(img, (WS, WS), (OV, OV))[sel]
        win = pyprocess.normalize_intensity(win).astype(np.float32)
        buf[k] = sf.rfft2(win, s=(F, F), workers=WORKERS)
        for g in IMG_GAPS:
            if k - g in buf:
                b = min(NBLOCK - 1, (k - g) * NBLOCK // n)
                acc[g][b] += np.conj(buf[k - g]) * buf[k]
                cnt[g][b] += 1
        buf.pop(k - max(IMG_GAPS), None)
        if k % 200 == 0:
            print(f"  frame {k}/{n}  {(time.time() - t0) / (k + 1):.2f} s/frame", flush=True)
    cv2.imwrite(str(out / "mean_frame.png"), np.clip(mean_img / max(nmean, 1), 0, 255).astype(np.uint8))

    def plane(spec):
        c = sf.fftshift(sf.irfft2(spec, s=(F, F), workers=WORKERS), axes=(1, 2))
        return c[:, F // 2 - L // 2:F // 2 + L // 2, F // 2 - L // 2:F // 2 + L // 2]

    def peaks(corr):
        corr = corr / Wt
        u, v = pyprocess.vectorized_correlation_to_displacements(corr, subpixel_method="gaussian")
        s2n = pyprocess.vectorized_sig2noise_ratio(corr, sig2noise_method="peak2peak", width=2)
        return u, v, s2n

    res = {}
    for g in IMG_GAPS:
        u, v, s2n = peaks(plane(acc[g].sum(0) / cnt[g].sum()))
        ub, vb = np.zeros((NBLOCK, len(sel))), np.zeros((NBLOCK, len(sel)))
        for b in range(NBLOCK):
            ub[b], vb[b], _ = peaks(plane(acc[g][b] / max(cnt[g][b], 1)))
        res[g] = dict(u=u, v=v, s2n=s2n, ub=ub, vb=vb, npairs=int(cnt[g].sum()))
    np.savez_compressed(out / "ensemble.npz", x=x.ravel()[sel], y=y.ravel()[sel], sel=sel,
                        nr=nr, nc=nc, fps=FPS, gaps=np.array(IMG_GAPS),
                        **{f"{k}_{g}": res[g][k] for g in IMG_GAPS for k in ("u", "v", "s2n", "ub", "vb")},
                        **{f"npairs_{g}": res[g]["npairs"] for g in IMG_GAPS})
    print(f"  ensemble done ({time.time() - t0:.0f} s)", flush=True)
    export_image(clip)


def export_image(clip):
    """CSV of the surface velocity (UTM 13N) of the image-space PIV, gap chosen per node."""
    import pandas as pd
    site, cam = clip_site(clip)
    out = PIV_OUT / clip / "image"
    z = np.load(out / "ensemble.npz")
    gaps = [int(g) for g in z["gaps"]]
    fps = float(z["fps"])
    Hwi = np.linalg.inv(np.array(cam["H_world_to_image"]))
    p0 = np.c_[z["x"], z["y"]].astype(float)
    m0 = apply_h(Hwi, p0)

    def vel(g, u, v):
        # image px: u = +x (columns), v = +y (rows, down): p + (u, v) directly
        return (apply_h(Hwi, p0 + np.c_[u, v]) - m0) / (g / fps)

    D = np.stack([np.hypot(z[f"u_{g}"], z[f"v_{g}"]) for g in gaps])          # px, (gap, node)
    S = np.stack([np.hypot(*vel(g, z[f"u_{g}"], z[f"v_{g}"]).T) for g in gaps])  # m/s
    S2N = np.stack([z[f"s2n_{g}"] for g in gaps])
    ok = np.isfinite(D) & (D <= DMAX_PX)
    # largest valid gap per node
    gi = np.where(ok.any(0), len(gaps) - 1 - np.argmax(ok[::-1], 0), -1)
    nn = len(p0)
    V, se, s2n, gsel = np.full((nn, 2), np.nan), np.full((nn, 2), np.nan), np.full(nn, np.nan), np.zeros(nn, int)
    for j in range(len(gaps)):
        m = gi == j
        if not m.any():
            continue
        g = gaps[j]
        V[m] = vel(g, z[f"u_{g}"], z[f"v_{g}"])[m]
        Vb = np.stack([vel(g, z[f"ub_{g}"][b], z[f"vb_{g}"][b]) for b in range(NBLOCK)])
        se[m] = (Vb.std(0, ddof=1) / np.sqrt(NBLOCK))[m]
        s2n[m] = S2N[j][m]
        gsel[m] = g
    # gap consistency over the valid gaps with a measurable displacement
    use = ok & (D >= DMIN_PX)
    use = np.where(use.sum(0) >= 2, use, ok)
    Sm = np.where(use, S, np.nan)
    with np.errstate(all="ignore"):
        med = np.nanmedian(Sm, 0)
        spread = (np.nanmax(Sm, 0) - np.nanmin(Sm, 0)) / np.maximum(med, 0.05)
    nuse = use.sum(0)
    rng = np.hypot(m0[:, 0] - cam["camera_E"], m0[:, 1] - cam["camera_N"])
    hc = cam["camera_height_above_water_m"]
    across = rng / cam["f_px"] * np.hypot(1, hc / rng)
    along = across * np.hypot(rng, hc) / hc
    df = pd.DataFrame(dict(East=m0[:, 0], North=m0[:, 1], u_ms=V[:, 0], v_ms=V[:, 1],
                           speed_ms=np.hypot(V[:, 0], V[:, 1]), se_u_ms=se[:, 0], se_v_ms=se[:, 1],
                           s2n=s2n, gap_frames=gsel, disp_px=np.where(gi >= 0, D[gi, np.arange(nn)], np.nan),
                           gap_spread=spread, n_gaps_checked=nuse,
                           range_m=rng, res_across_m=across, res_along_m=along,
                           px=z["x"], py=z["y"]))
    for j, g in enumerate(gaps):
        df[f"speed_gap{g}_ms"] = S[j]
    df["gap_consistent"] = (df.gap_spread <= 2 * GAP_TOL) & (df.n_gaps_checked >= 2)
    df["clip"] = clip
    df.to_csv(out / f"piv_{clip}.csv", index=False, float_format="%.4f")
    good = (df.s2n > 1.5) & df.gap_consistent
    summ = dict(clip=clip, site=site, view=CLIPS[clip][0], space="image", n_nodes=len(df), n_good=int(good.sum()),
                median_speed_good_ms=float(df.speed_ms[good].median()),
                gap_counts={int(g): int((df.gap_frames[good] == g).sum()) for g in gaps},
                median_se_ms=float(np.hypot(df.se_u_ms, df.se_v_ms)[good].median()))
    (out / "piv_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ), flush=True)


def apply_h(H, xy):
    xy = np.asarray(xy, float)
    p = xy.reshape(-1, 2) @ np.asarray(H)[:, :2].T + np.asarray(H)[:, 2]
    return (p[:, :2] / p[:, 2:3]).reshape(xy.shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--gap", type=int, default=None)
    ap.add_argument("--space", choices=("grid", "image"), default="grid",
                    help="grid: frames projected on the water plane; image: PIV in image px")
    ap.add_argument("--pool", action="store_true", help="clips are pool names (POOLS): pool their planes")
    a = ap.parse_args()
    if a.pool:
        for name in a.clips:
            pool(name)
        raise SystemExit
    for c in a.clips:
        if a.space == "image":
            export_image(c) if a.export_only else run_image(c, a.max_frames)
        else:
            export(c, a.gap) if a.export_only else run(c, a.max_frames)
