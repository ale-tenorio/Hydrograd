"""Ensemble PIV of the Parkdale drone clips (3DR Solo + GoPro Hero4 Black, nadir), 21 Mar 2018.

The drone hovers ~20 m above the water and drifts; parts of each clip are takeoff, transit
and oblique views. Every clip has a release image (a frame of the hover, with the four GCP
dots drawn on it), whose GCP world coordinates are those of the tripod views
(gcps_world.json, "world"). Frames are worked at half resolution (1352 x 760, ~3.4 cm/px).

1. scan: every SCAN_STEP-th frame is registered to the GCP image (SIFT, ratio test, RANSAC
   homography). Frames that register (>= MIN_INLIERS) form the hover segments (runs of at
   least MIN_SEG_S s, gaps of at most one scan step bridged). The inlier matches are kept.
2. lens: one radial distortion coefficient k (division model about the image centre,
   radius in units of the half-width: x_u = c + (x_d - c) / (1 + k r^2)) is fitted to the
   scan matches: the ground is nearly planar and the drone moves between frames, so the
   frame -> GCP-image mapping is a homography only for the right k. k is the minimiser of
   the median homography residual over the registered frames (no tuning parameter).
3. water plane: the four GCP dots (undistorted) and their world positions give the
   homography world -> GCP image (undistorted). The GCPs are not on the water: at XS7
   they are within +-0.1 m of it, at XS5 +0.10 to +0.44 m (mean +0.24 m), so at XS5 the
   homography maps a plane ~0.24 m above the water and distances on the water come out
   short by ~0.24 m / flying height, 1-2 % for a flying height of 12-25 m (not corrected:
   the flying height is not known; the GoPro FOV mode is not in the metadata).
4. stabilisation: keyframes every KEY frames are registered to the GCP image with SIFT;
   the frames between are related to their keyframe by land features (outside the wet
   area dilated by WET_BUFFER_M) tracked with pyramidal Lucas-Kanade and a homography
   (undistorted coordinates, RANSAC). Land is up to a few metres above the water: the
   parallax this gives is (bank height / flying height) x drone drift, mm/s for a hover.
5. projection and ensemble PIV as tripod_piv.py (north-up grid of RES m on the water,
   difference-of-Gaussians band-pass, running temporal mean removed, FFT cross-spectra
   accumulated per frame gap and time block, Gaussian sub-pixel peak). Windows count only
   in frames in which they are wholly inside the frame.

Usage (PIV environment):
  /storage/work/axt5780/envs/piv/bin/python drone_piv.py scan GOPR0493
  /storage/work/axt5780/envs/piv/bin/python drone_piv.py lens GOPR0493
  /storage/work/axt5780/envs/piv/bin/python drone_piv.py run GOPR0493 [--max-seconds S]
  /storage/work/axt5780/envs/piv/bin/python drone_piv.py export GOPR0493 [--gap G]
Writes DATA/analysis/videos/piv/<clip>/: scan.npz, scan.json, lens.json, drone.json,
ensemble.npz, piv_<clip>.csv, piv_summary.json, mean_frame.png.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time

import cv2
import numpy as np
from openpiv import pyprocess
from scipy import ndimage
from scipy.optimize import minimize_scalar

from footprints import OUT, VID
from tripod_piv import FULL_VIEW, bandpass, mapped_lookup, temporal_highpass, wet_raster

PIV_OUT = OUT / "piv"
GD = "3DR_SOLO_GoProHero4/20180321/"
CLIPS = {   # clip -> (site, video, GCP image)
    "GOPR0489": ("XS5", GD + "20180321_112322_GOPR0489_XS5.mp4", GD + "20180321_112322_GOPR0489_XS5.jpg"),
    "GOPR0492": ("XS5", GD + "20180321_182100_GOPR0492_XS5.mp4", GD + "20180321_182100_GOPR0492_XS5.jpg"),
    "GOPR0493": ("XS7", GD + "20180321_194200_GOPR0493_XS7.mp4", GD + "20180321_194200_GOPR0493_XS7.jpg"),
    "GOPR0494": ("XS7", GD + "20180321_201700_GOPR0494_XS7.mp4", GD + "20180321_201700_GOPR0494_XS7.jpg"),
}
# GoPro clock error (h) of the file-name times, from the sun's azimuth in each clip's own frames
# (glint_time.py, shadow_time.py; +-30 min): 0489's name is local MDT, 0492-0494 are ~7 h ahead.
CLOCK_OFFSET_H = {"GOPR0489": 0, "GOPR0492": -7, "GOPR0493": -7, "GOPR0494": -7}

GCP_DZ = {"XS5": {"A": 0.17, "B": 0.44, "C": 0.25, "D": 0.10},     # m above the water (camera.py)
          "XS7": {"A": 0.05, "B": 0.10, "C": -0.03, "D": -0.08}}
SCALE = 0.5                  # frames worked at half resolution
SCAN_STEP = 15               # frames between scanned frames (0.25 s)
MIN_INLIERS = 60
MIN_SEG_S = 20.0
KEY = 30                     # frames between SIFT keyframes
WET_BUFFER_M = 1.0
RES = 0.05                   # m per projected px
WS, OV = 32, 16
GAPS = tuple(int(g) for g in os.environ.get("PIV_GAPS", "2,4,6,8,12,16").split(","))
EXPORT_GAP = 8               # 0.13 s, as the tripod gap 4 at 30 fps
NBLOCK = 5
BG_HALF = int(os.environ.get("PIV_BG_HALF", "50"))   # 0.83 s, as the tripod 25 frames at 30 fps
MIN_WATER = 0.9
MIN_COVER = 0.9              # a window must be inside the frame in this fraction of the pairs
GAP_TOL = 0.15
WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))


# ------------------------------------------------------------------ geometry helpers
def apply_h(H, xy):
    xy = np.asarray(xy, float)
    p = xy.reshape(-1, 2) @ np.asarray(H)[:, :2].T + np.asarray(H)[:, 2]
    return (p[:, :2] / p[:, 2:3]).reshape(xy.shape)


class Lens:
    """One-parameter division model in half-resolution px."""

    def __init__(self, k, w, h):
        self.k, self.c, self.rn = float(k), np.array([w / 2, h / 2]), w / 2

    def undistort(self, p):
        d = (np.asarray(p, float) - self.c) / self.rn
        r2 = (d ** 2).sum(-1, keepdims=True)
        return self.c + self.rn * d / (1 + self.k * r2)

    def distort(self, q):
        d = (np.asarray(q, float) - self.c) / self.rn
        ru = np.sqrt((d ** 2).sum(-1, keepdims=True))
        if abs(self.k) < 1e-12:
            return np.asarray(q, float)
        disc = np.clip(1 - 4 * self.k * ru ** 2, 0, None)
        with np.errstate(all="ignore"):
            rd = np.where(ru > 1e-9, (1 - np.sqrt(disc)) / (2 * self.k * ru), 0.0)
            f = np.where(ru > 1e-9, rd / ru, 1.0)
        return self.c + self.rn * d * f


def find_dots(path):
    """Image px (full resolution) of the small round red GCP dots of a release image."""
    im = cv2.imread(str(path)).astype(int)
    red = (im[..., 2] > 200) & (im[..., 1] < 60) & (im[..., 0] < 60)
    lab, _ = ndimage.label(red)
    pts = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        m = lab[sl] == i
        h, w = m.shape
        a = m.sum()
        if a >= 50 and h <= 22 and w <= 22 and a / (h * w) > 0.65:
            cy, cx = ndimage.center_of_mass(m)
            pts.append((sl[1].start + cx, sl[0].start + cy))
    return np.array(pts)


def similarity_residual(src, dst):
    """RMS residual (dst units) of the least-squares similarity src -> dst (Umeyama)."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a)
    D = np.diag([1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (a ** 2).sum()
    return float(np.sqrt(((b - s * a @ R.T) ** 2).sum(1).mean()))


def label_dots(pts, world):
    """{A..D: px}: the labelling whose image layout best matches the world layout (similarity,
    image y flipped to north-up)."""
    W = np.array([world[k] for k in "ABCD"])
    best = min((similarity_residual(pts[list(p)] * [1, -1], W), p)
               for p in itertools.permutations(range(len(pts)), 4))
    return {k: pts[best[1][i]].tolist() for i, k in enumerate("ABCD")}, best[0]


def red_mask(path, scale=SCALE):
    col = cv2.imread(str(path)).astype(int)
    red = (col[..., 2] > 200) & (col[..., 1] < 60) & (col[..., 0] < 60)
    m = cv2.dilate(red.astype(np.uint8), np.ones((31, 31))) > 0
    return cv2.resize(m.astype(np.uint8), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST) > 0


def grey(frame):
    return cv2.cvtColor(cv2.resize(frame, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY)


def ref_image(clip):
    site, _, img = CLIPS[clip]
    return grey(cv2.imread(str(VID / img))), red_mask(VID / img)


def sift_match(d0, k0, img, sift, mask=None):
    k1, d1 = sift.detectAndCompute(img, mask)
    if d1 is None or len(k1) < 10:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
    m = [a for a, b in cv2.BFMatcher().knnMatch(d0, d1, k=2) if a.distance < 0.7 * b.distance]
    return (np.float32([k0[a.queryIdx].pt for a in m]), np.float32([k1[a.trainIdx].pt for a in m]))


# ------------------------------------------------------------------ 1. scan
def scan(clip):
    site, vid, _ = CLIPS[clip]
    out = PIV_OUT / clip
    out.mkdir(parents=True, exist_ok=True)
    ref, rmask = ref_image(clip)
    sift = cv2.SIFT_create(4000)
    k0, d0 = sift.detectAndCompute(ref, (~rmask).astype(np.uint8))
    cap = cv2.VideoCapture(str(VID / vid))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    rows, matches, t0 = [], {}, time.time()
    for k in range(n):
        if k % SCAN_STEP:
            if not cap.grab():
                break
            continue
        ok, fr = cap.read()
        if not ok:
            break
        src, dst = sift_match(d0, k0, grey(fr), sift)
        ninl, rms, H = 0, np.nan, np.full((3, 3), np.nan)
        if len(src) >= 12:
            Hf, inl = cv2.findHomography(dst, src, cv2.RANSAC, 2.0)     # frame -> ref
            if Hf is not None:
                inl = inl.ravel() == 1
                ninl = int(inl.sum())
                r = apply_h(Hf, dst[inl]) - src[inl]
                rms, H = float(np.sqrt((r ** 2).sum(1).mean())), Hf
                if ninl >= MIN_INLIERS:
                    sel = np.flatnonzero(inl)[:400]
                    matches[k] = np.c_[src[sel], dst[sel]]
        rows.append((k, k / fps, len(src), ninl, rms, *H.ravel()))
        if k % (SCAN_STEP * 200) == 0:
            print(f"  scan {k}/{n} ({time.time() - t0:.0f} s)", flush=True)
    rows = np.array(rows)
    segs = segments(rows, fps)
    np.savez_compressed(out / "scan.npz", rows=rows, fps=fps,
                        mk=np.array(list(matches)), **{f"m{k}": v for k, v in matches.items()})
    summ = dict(clip=clip, site=site, frames=n, fps=fps, scanned=len(rows),
                registered=int((rows[:, 3] >= MIN_INLIERS).sum()),
                segments=[dict(k0=a, k1=b, t0_s=a / fps, t1_s=b / fps, dur_s=(b - a) / fps)
                          for a, b in segs])
    (out / "scan.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ), flush=True)


def segments(rows, fps):
    """[(k0, k1)] runs of registered scanned frames (one missing scan step bridged)."""
    good = rows[:, 3] >= MIN_INLIERS
    ks = rows[:, 0].astype(int)
    segs, start, last, miss = [], None, None, 0
    for k, g in zip(ks, good):
        if g:
            start = k if start is None else start
            last, miss = k, 0
        elif start is not None:
            miss += 1
            if miss > 1:
                segs.append((start, last))
                start, miss = None, 0
    if start is not None:
        segs.append((start, last))
    return [(int(a), int(b)) for a, b in segs if (b - a) / fps >= MIN_SEG_S]


# ------------------------------------------------------------------ 2. lens
def lens(clip):
    out = PIV_OUT / clip
    z = np.load(out / "scan.npz")
    ref, _ = ref_image(clip)
    h, w = ref.shape
    M = [z[f"m{k}"] for k in z["mk"]]

    def cost(k):
        L = Lens(k, w, h)
        res = []
        for m in M:
            a, b = L.undistort(m[:, :2]), L.undistort(m[:, 2:])
            H, _ = cv2.findHomography(b, a, 0)
            res.append(np.sqrt((((apply_h(H, b) - a)) ** 2).sum(1).mean()))
        return float(np.median(res))

    ks = np.linspace(-0.3, 0.3, 25)
    cs = [cost(k) for k in ks]
    j = int(np.argmin(cs))
    r = minimize_scalar(cost, bounds=(ks[max(j - 1, 0)], ks[min(j + 1, len(ks) - 1)]), method="bounded")
    # spread of the frame positions relative to the GCP image (what makes k identifiable)
    shift = [np.median(np.hypot(*(m[:, 2:] - m[:, :2]).T)) for m in M]
    summ = dict(clip=clip, k=float(r.x), median_residual_px=float(r.fun),
                median_residual_k0_px=cost(0.0), n_frames=len(M),
                frame_shift_px_median=float(np.median(shift)), frame_shift_px_p90=float(np.percentile(shift, 90)),
                profile=dict(k=ks.tolist(), cost=cs))
    (out / "lens.json").write_text(json.dumps(summ, indent=1))
    print({k: v for k, v in summ.items() if k != "profile"}, flush=True)


def lens_pooled():
    """One k for the camera, fitted to the scan matches of all clips together (one GoPro,
    one video mode: 2704 x 1520 at 59.94 fps). Per clip, k is identified only as well as the
    drone moved relative to the GCP image; pooling uses every clip's information."""
    sets = []
    for c in CLIPS:
        f = PIV_OUT / c / "scan.npz"
        if f.exists():
            z = np.load(f)
            sets += [z[f"m{k}"] for k in z["mk"]]
    ref, _ = ref_image(next(iter(CLIPS)))
    h, w = ref.shape

    def cost(k):
        L = Lens(k, w, h)
        res = []
        for m in sets:
            a, b = L.undistort(m[:, :2]), L.undistort(m[:, 2:])
            H, _ = cv2.findHomography(b, a, 0)
            res.append(np.sqrt(((apply_h(H, b) - a) ** 2).sum(1).mean()))
        return float(np.mean(res))      # flat (uninformative) frames add a constant

    ks = np.linspace(-0.3, 0.3, 25)
    cs = [cost(k) for k in ks]
    j = int(np.argmin(cs))
    r = minimize_scalar(cost, bounds=(ks[max(j - 1, 0)], ks[min(j + 1, len(ks) - 1)]), method="bounded")
    per_clip = {c: json.loads((PIV_OUT / c / "lens.json").read_text())["k"]
                for c in CLIPS if (PIV_OUT / c / "lens.json").exists()}
    summ = dict(k=float(r.x), mean_residual_px=float(r.fun), mean_residual_k0_px=cost(0.0),
                n_frames=len(sets), per_clip_k=per_clip, profile=dict(k=ks.tolist(), cost=cs))
    (PIV_OUT / "drone_lens_pooled.json").write_text(json.dumps(summ, indent=1))
    print({k: v for k, v in summ.items() if k != "profile"}, flush=True)


def lens_k(clip):
    """The pooled k (lens_pooled) if fitted, else the clip's own (lens step), else 0."""
    for f in (PIV_OUT / "drone_lens_pooled.json", PIV_OUT / clip / "lens.json"):
        if f.exists():
            return json.loads(f.read_text())["k"]
    return 0.0


# ------------------------------------------------------------------ 3. water plane
def water_homography(clip, L):
    """World (UTM) -> GCP image (undistorted half-resolution px), labelled dots."""
    site, _, img = CLIPS[clip]
    world = json.loads((OUT / "gcps_world.json").read_text())[site]["world"]
    pts = find_dots(VID / img)
    dots, lab_res = label_dots(pts, world)
    du = {k: L.undistort(np.array(v) * SCALE).tolist() for k, v in dots.items()}
    Hwr = cv2.getPerspectiveTransform(np.float32([world[k] for k in "ABCD"]),
                                      np.float32([du[k] for k in "ABCD"]))
    return Hwr, dots, lab_res


def wet_lookup(E, N, buffer_m=0.0):
    wet, xa, ya, r = wet_raster()
    if buffer_m > 0:
        kk = int(round(buffer_m / r))
        yy, xx = np.mgrid[-kk:kk + 1, -kk:kk + 1]
        wet = ndimage.binary_dilation(wet, xx ** 2 + yy ** 2 <= kk * kk)
    ix = np.clip(((E - xa) / r).astype(int), 0, wet.shape[1] - 1)
    iy = np.clip(((N - ya) / r).astype(int), 0, wet.shape[0] - 1)
    inside = (E >= xa) & (N >= ya) & (E < xa + wet.shape[1] * r) & (N < ya + wet.shape[0] * r)
    return wet[iy, ix] & inside


def ref_land(L, Hwr, shape):
    """Land (outside the wet area dilated by WET_BUFFER_M) in the GCP image (distorted px)."""
    h, w = shape
    vv, uu = np.mgrid[0:h, 0:w]
    q = L.undistort(np.c_[uu.ravel(), vv.ravel()].astype(float))
    EN = apply_h(np.linalg.inv(Hwr), q)
    return ~wet_lookup(EN[:, 0], EN[:, 1], WET_BUFFER_M).reshape(h, w)


def proc_mask(E, N, site):
    """Where PIV windows are processed: the model's wetted area; at FULL_VIEW sites also where the
    wet mask is not mapped (north channel upstream of the orthoimage). Mapped dry ground is skipped.
    Which of the extra windows are water is decided in export (valid velocities and their gaps)."""
    m = wet_lookup(E, N)
    return m | ~mapped_lookup(E, N) if site in FULL_VIEW else m


def drone_grid(L, Hwr, shape, site):
    """Projection grid (x0, x1, y0, y1): processed part (proc_mask) of the GCP image footprint, 1 m margin."""
    h, w = shape
    vv, uu = np.mgrid[0:h:4, 0:w:4]
    EN = apply_h(np.linalg.inv(Hwr), L.undistort(np.c_[uu.ravel(), vv.ravel()].astype(float)))
    m = proc_mask(EN[:, 0], EN[:, 1], site)
    E, N = EN[m, 0], EN[m, 1]
    return (np.floor(E.min()) - 1, np.ceil(E.max()) + 1, np.floor(N.min()) - 1, np.ceil(N.max()) + 1)


# ------------------------------------------------------------------ 4.-5. run
def frames_stabilised(clip, L, seg, ref, land_ref, max_frames=None):
    """Yield (k, frame k half-res grey uint8, H_k: frame k undistorted px -> GCP image undistorted px).

    When a frame cannot be registered, (k, None, reason) is yielded instead (a break: the
    frames before and after it are not consecutive) and the next frame is tried as a keyframe.
    """
    _, vid, _ = CLIPS[clip]
    sift = cv2.SIFT_create(4000)
    k0r, d0r = sift.detectAndCompute(ref, None)
    cap = cv2.VideoCapture(str(VID / vid))
    a, b = seg
    if max_frames:
        b = min(b, a + max_frames - 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a)
    key_img = key_pts = Hkey = None
    prev = np.eye(3)
    next_key = a
    for k in range(a, b + 1):
        ok, fr = cap.read()
        if not ok:
            break
        g = grey(fr)
        if k >= next_key:
            src, dst = sift_match(d0r, k0r, g, sift)
            Hf, inl = (cv2.findHomography(L.undistort(dst), L.undistort(src), cv2.RANSAC, 2.0)
                       if len(src) >= 12 else (None, None))
            if Hf is None or inl.sum() < MIN_INLIERS:
                next_key = k + 1
                yield k, None, f"keyframe: {0 if inl is None else int(inl.sum())} inliers"
                continue
            Hkey, key_img, prev, next_key = Hf, g, np.eye(3), k + KEY
            # land of the keyframe: GCP-image land carried over (distorted px)
            hh, ww = g.shape
            vv, uu = np.mgrid[0:hh, 0:ww]
            q = L.distort(apply_h(Hf, L.undistort(np.c_[uu.ravel(), vv.ravel()].astype(float))))
            qi = np.round(q).astype(int)
            okq = (qi[:, 0] >= 0) & (qi[:, 0] < ww) & (qi[:, 1] >= 0) & (qi[:, 1] < hh)
            land = np.zeros(hh * ww, bool)
            land[okq] = land_ref[qi[okq, 1], qi[okq, 0]]
            key_pts = cv2.goodFeaturesToTrack(key_img, 3000, 0.01, 7,
                                              mask=land.reshape(hh, ww).astype(np.uint8))
            yield k, g, Hkey
            continue
        guess = apply_h(np.linalg.inv(prev), key_pts.reshape(-1, 2)).reshape(-1, 1, 2).astype(np.float32)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(key_img, g, key_pts, guess, winSize=(31, 31), maxLevel=3,
                                             flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        st = st.ravel() == 1
        Hk, inl = (cv2.findHomography(L.undistort(p1[st].reshape(-1, 2)),
                                      L.undistort(key_pts[st].reshape(-1, 2)), cv2.RANSAC, 1.0)
                   if st.sum() >= 30 else (None, None))
        if Hk is None or inl.sum() < 30:
            next_key = k + 1
            yield k, None, f"tracking: {int(st.sum())} tracked, {0 if inl is None else int(inl.sum())} inliers"
            continue
        prev = Hk / Hk[2, 2]
        yield k, g, Hkey @ prev


def until_break(it, state):
    """Items of it up to the next break (g is None) or its end (then state['end'] = True)."""
    for item in it:
        if item[1] is None:
            state["breaks"].append((item[0], item[2]))
            return
        yield item
    state["end"] = True


def run(clip, max_seconds=None):
    import scipy.fft as sf
    site, _, _ = CLIPS[clip]
    out = PIV_OUT / clip
    sc = json.loads((out / "scan.json").read_text())
    fps = sc["fps"]
    segs = [(s["k0"], s["k1"]) for s in sc["segments"]]
    ref, _ = ref_image(clip)
    h, w = ref.shape
    L = Lens(lens_k(clip), w, h)
    Hwr, dots, lab_res = water_homography(clip, L)
    land_ref = ref_land(L, Hwr, ref.shape)
    x0, x1, y0, y1 = drone_grid(L, Hwr, ref.shape, site)
    nx, ny = int(round((x1 - x0) / RES)), int(round((y1 - y0) / RES))
    G = np.array([[RES, 0, x0 + RES / 2], [0, -RES, y1 - RES / 2], [0, 0, 1]])
    jj, ii = np.meshgrid(np.arange(nx), np.arange(ny))
    EN = apply_h(G, np.c_[jj.ravel(), ii.ravel()].astype(float))
    wet = proc_mask(EN[:, 0], EN[:, 1], site).reshape(ny, nx)
    qref = apply_h(Hwr @ G, np.c_[jj.ravel(), ii.ravel()].astype(float))     # grid -> GCP image (undist)
    info = dict(clip=clip, site=site, lens_k=L.k, dots_full_px=dots, dot_label_residual_m=lab_res,
                grid=[x0, x1, y0, y1], segments=segs, fps=fps,
                gcp_dz_m=GCP_DZ[site], gcp_dz_mean_m=float(np.mean(list(GCP_DZ[site].values()))))
    print(json.dumps(info), flush=True)

    nr, nc = pyprocess.get_field_shape((ny, nx), (WS, WS), (OV, OV))
    x, y = pyprocess.get_coordinates((ny, nx), WS, OV)
    y = np.flipud(y) if y[0, 0] > y[-1, 0] else y
    wfrac = pyprocess.sliding_window_array(wet.astype(np.float32), (WS, WS), (OV, OV)).mean((1, 2))
    sel = np.flatnonzero(wfrac >= MIN_WATER)
    print(f"  grid {nr} x {nc} ({nx} x {ny} px), {len(sel)} water windows", flush=True)
    F, Lw = 2 * WS, WS
    lag = np.arange(Lw) - Lw // 2
    Wt = (np.outer(WS - np.abs(lag), WS - np.abs(lag)).clip(1) / WS ** 2).astype(np.float32)
    acc = {g: np.zeros((NBLOCK, len(sel), F, F // 2 + 1), np.complex64) for g in GAPS}
    cnt = {g: np.zeros((NBLOCK, len(sel)), np.int32) for g in GAPS}
    total = sum(b - a + 1 for a, b in segs)
    if max_seconds:
        total = min(total, int(max_seconds * fps))
    mean_img, nmean, done, t0 = np.zeros((ny, nx)), 0, 0, time.time()
    track = []

    def projected(frames):
        nonlocal mean_img, nmean
        for k, g, Hk in frames:
            q = L.distort(apply_h(np.linalg.inv(Hk), qref)).astype(np.float32)
            mx, my = q[:, 0].reshape(ny, nx), q[:, 1].reshape(ny, nx)
            img = cv2.remap(g.astype(np.float32), mx, my, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
            cover = np.isfinite(img)
            img = np.where(cover, img, 0).astype(np.float32)
            mean_img += img
            nmean += 1
            # drone position proxy: GCP-image px of the frame centre, and scale
            c = apply_h(Hk, L.c[None])[0]
            track.append((k, c[0], c[1], np.sqrt(abs(np.linalg.det(Hk[:2, :2] / Hk[2, 2])))))
            yield k, np.dstack([bandpass(img), cover.astype(np.float32)])

    breaks, nsub = [], 0
    for seg in segs:
        if done >= total:
            break
        budget = min(seg[1] - seg[0] + 1, total - done)
        it = frames_stabilised(clip, L, seg, ref, land_ref, budget)
        state = {"end": False, "breaks": breaks}
        while not state["end"]:
            buf = {}
            nsub += 1
            for k, stack in temporal_highpass_cover(projected(until_break(it, state)), BG_HALF):
                img, cov = stack
                win = pyprocess.sliding_window_array(img, (WS, WS), (OV, OV))[sel]
                cw = pyprocess.sliding_window_array(cov, (WS, WS), (OV, OV))[sel].min((1, 2)) > 0.5
                win = pyprocess.normalize_intensity(win).astype(np.float32)
                buf[k] = (sf.rfft2(win, s=(F, F), workers=WORKERS), cw)
                blk = min(NBLOCK - 1, done * NBLOCK // max(total, 1))
                for g in GAPS:
                    if k - g in buf:
                        a_, ca = buf[k - g]
                        b_, cb = buf[k]
                        v = ca & cb
                        acc[g][blk][v] += np.conj(a_[v]) * b_[v]
                        cnt[g][blk][v] += 1
                buf.pop(k - max(GAPS), None)
                done += 1
                if done % 500 == 0:
                    print(f"  frame {done}/{total}  {(time.time() - t0) / done:.2f} s/frame", flush=True)
    cv2.imwrite(str(out / "mean_frame.png"), np.clip(mean_img / max(nmean, 1), 0, 255).astype(np.uint8))
    np.save(out / "track.npy", np.array(track))

    def plane(spec):
        c = sf.fftshift(sf.irfft2(spec, s=(F, F), workers=WORKERS), axes=(1, 2))
        return c[:, F // 2 - Lw // 2:F // 2 + Lw // 2, F // 2 - Lw // 2:F // 2 + Lw // 2]

    def peaks(corr):
        corr = corr / Wt
        u, v = pyprocess.vectorized_correlation_to_displacements(corr, subpixel_method="gaussian")
        s2n = pyprocess.vectorized_sig2noise_ratio(corr, sig2noise_method="peak2peak", width=2)
        return u, v, s2n

    res = {}
    for g in GAPS:
        ctot = cnt[g].sum(0)
        u, v, s2n = peaks(plane(acc[g].sum(0) / np.maximum(ctot, 1)[:, None, None]))
        ub, vb = np.zeros((NBLOCK, len(sel))), np.zeros((NBLOCK, len(sel)))
        for b in range(NBLOCK):
            ub[b], vb[b], _ = peaks(plane(acc[g][b] / np.maximum(cnt[g][b], 1)[:, None, None]))
        res[g] = dict(u=u, v=v, s2n=s2n, ub=ub, vb=vb, npairs=ctot)
    np.savez_compressed(out / "ensemble.npz", x=x.ravel()[sel], y=y.ravel()[sel], sel=sel, nr=nr, nc=nc,
                        fps=fps, gaps=np.array(GAPS), grid=np.array([x0, x1, y0, y1]),
                        **{f"{k}_{g}": res[g][k] for g in GAPS for k in ("u", "v", "s2n", "ub", "vb", "npairs")})
    info.update(frames_used=done, wall_s=time.time() - t0, sub_runs=nsub, n_breaks=len(breaks),
                breaks=breaks[:200])
    (out / "drone.json").write_text(json.dumps(info, indent=1))
    print(f"  ensemble done, {done} frames ({time.time() - t0:.0f} s)", flush=True)
    export(clip)


def temporal_highpass_cover(stream, half):
    """temporal_highpass on channel 0 of (image, cover) stacks; cover passed through."""
    covers = {}

    def imgs():
        for k, st in stream:
            covers[k] = st[..., 1]
            yield k, st[..., 0]

    for k, img in temporal_highpass(imgs(), half):
        yield k, (img, covers.pop(k))
        for kk in [kk for kk in covers if kk < k - 2 * half]:
            covers.pop(kk)


def export(clip, gap=None):
    """CSV of the surface velocity (UTM 13N; east, north components) at the chosen gap."""
    import pandas as pd
    site, _, _ = CLIPS[clip]
    out = PIV_OUT / clip
    z = np.load(out / "ensemble.npz")
    gaps = [int(g) for g in z["gaps"]]
    gap = gap or (EXPORT_GAP if EXPORT_GAP in gaps else gaps[len(gaps) // 2])
    fps = float(z["fps"])
    x0, x1, y0, y1 = z["grid"]
    E = x0 + (z["x"] + 0.5) * RES
    N = y1 - (z["y"] + 0.5) * RES

    def vel(g, u, v):
        return np.c_[u, -v] * RES / (g / fps)        # u: +east (columns), v: +rows = south

    V = vel(gap, z[f"u_{gap}"], z[f"v_{gap}"])
    Vb = np.stack([vel(gap, z[f"ub_{gap}"][b], z[f"vb_{gap}"][b]) for b in range(NBLOCK)])
    se = Vb.std(0, ddof=1) / np.sqrt(NBLOCK)
    npairs = z[f"npairs_{gap}"]
    df = pd.DataFrame(dict(East=E, North=N, u_ms=V[:, 0], v_ms=V[:, 1], speed_ms=np.hypot(V[:, 0], V[:, 1]),
                           se_u_ms=se[:, 0], se_v_ms=se[:, 1], s2n=z[f"s2n_{gap}"], npairs=npairs))
    for g in gaps:
        Vg = vel(g, z[f"u_{g}"], z[f"v_{g}"])
        df[f"speed_gap{g}_ms"] = np.hypot(Vg[:, 0], Vg[:, 1])
    # gap consistency over the gaps whose displacement is 1-8 px at the median speed
    cols = [f"speed_gap{g}_ms" for g in gaps if g >= 4][:4]
    sg = df[cols].values
    med = np.median(sg, 1)
    df["gap_spread"] = (sg.max(1) - sg.min(1)) / np.maximum(med, 0.05)
    df["covered"] = npairs >= MIN_COVER * npairs.max()
    df["gap_consistent"] = df.gap_spread <= 2 * GAP_TOL
    df["clip"], df["gap_frames"] = clip, gap
    # water: the model's wetted area; at FULL_VIEW sites, outside the mapped area, the windows with
    # a valid velocity and the gaps they enclose (as tripod_piv.export)
    from piv_select import is_measurement
    df["in_model"] = wet_lookup(E, N)
    meas_ = np.array([is_measurement(r, "drone", "grid") for r in df.to_dict("records")], bool)
    df["water"] = df.in_model
    if site in FULL_VIEW:
        from scipy import ndimage
        nr_, nc_ = int(z["nr"]), int(z["nc"])
        mg = np.zeros(nr_ * nc_, bool)
        mg[z["sel"]] = meas_
        moving = ndimage.binary_fill_holes(mg.reshape(nr_, nc_)).ravel()[z["sel"]]
        df["water"] = df.in_model | (~mapped_lookup(E, N) & moving)
    df.to_csv(out / f"piv_{clip}.csv", index=False, float_format="%.4f")
    good = pd.Series(meas_, index=df.index)
    summ = dict(clip=clip, site=site, platform="drone", gap_frames=gap, dt_s=gap / fps, n_nodes=len(df),
                n_good=int(good.sum()), median_speed_good_ms=float(df.speed_ms[good].median()),
                median_speed_by_gap_ms={g: float(df[f"speed_gap{g}_ms"][good].median()) for g in gaps},
                median_se_ms=float(np.hypot(df.se_u_ms, df.se_v_ms)[good].median()),
                pairs_max={g: int(z[f"npairs_{g}"].max()) for g in gaps})
    (out / "piv_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("scan", "lens", "pooled", "run", "lensrun", "export", "all"))
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--gap", type=int, default=None)
    a = ap.parse_args()
    if a.step == "pooled":
        lens_pooled()
        raise SystemExit
    for c in a.clips:
        if a.step in ("scan", "all"):
            scan(c)
        if a.step in ("lens", "lensrun", "all"):
            lens(c)
        if a.step in ("run", "lensrun", "all"):
            run(c, a.max_seconds)
        if a.step == "export":
            export(c, a.gap)
