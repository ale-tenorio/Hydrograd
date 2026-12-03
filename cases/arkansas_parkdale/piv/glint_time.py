"""Sun azimuth from the sun glint in each UAS clip's own median frame -> solar time (21 Mar 2018).
Nadir camera: the glint (specular sun reflection) lies on the sun's side of the nadir point; the
world direction image centre -> glint centroid is the sun azimuth."""
import sys, json, glob
sys.path.insert(0, ".")
import numpy as np, cv2
from datetime import datetime, timedelta
import drone_piv as dp
LAT, LON = 38.488, -105.375
H_PERSON = 1.75


def sun(t_utc):
    """Solar azimuth (deg from N, clockwise) and elevation (deg), NOAA approximation."""
    jd = (t_utc - datetime(2000, 1, 1, 12)).total_seconds() / 86400.0
    g = np.radians((357.529 + 0.98560028 * jd) % 360)
    q = (280.459 + 0.98564736 * jd) % 360
    L = np.radians((q + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g)) % 360)
    e = np.radians(23.439 - 0.00000036 * jd)
    ra = np.arctan2(np.cos(e) * np.sin(L), np.cos(L))
    dec = np.arcsin(np.sin(e) * np.sin(L))
    gmst = (18.697374558 + 24.06570982441908 * jd) % 24
    ha = np.radians((gmst * 15 + LON) % 360) - ra
    lat = np.radians(LAT)
    el = np.arcsin(np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(ha))
    az = np.arctan2(-np.sin(ha), np.tan(dec) * np.cos(lat) - np.sin(lat) * np.cos(ha))
    return np.degrees(az) % 360, np.degrees(el)



P = "/storage/group/xzl123/default/Alejandro/ArkansasParkdale_USGS_2018/analysis/videos/piv/"
times = [datetime(2018, 3, 21, 12) + timedelta(minutes=m) for m in range(0, 14 * 60)]
tab = np.array([sun(t) for t in times])
NAMES = {"GOPR0489": "11:23", "GOPR0492": "18:21", "GOPR0493": "19:42", "GOPR0494": "20:17"}
for clip, fname in NAMES.items():
    f = glob.glob(P + clip + "/median_frame_*.png")[0]
    k = int(f.split("_")[-1][:-4])
    im = cv2.imread(f)
    h, w = im.shape[:2]
    v = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[..., 2].astype(float), (0, 0), 15)
    rows = np.load(P + clip + "/scan.npz")["rows"]
    i = int(np.argmin(np.abs(rows[:, 0] - k)))
    Hi = rows[i, 5:].reshape(3, 3)
    ref, _ = dp.ref_image(clip)
    L = dp.Lens(dp.lens_k(clip), ref.shape[1], ref.shape[0])
    Hwr, _, _ = dp.water_homography(clip, L)
    # water pixels only (model wet mask, eroded 1 m): bright gravel and rocks are not glint
    yy0, xx0 = np.mgrid[0:h:4, 0:w:4]
    ENp = dp.apply_h(np.linalg.inv(Hwr), L.undistort(dp.apply_h(Hi, np.c_[xx0.ravel(), yy0.ravel()].astype(float))))
    wet = ~dp.wet_lookup(ENp[:, 0], ENp[:, 1]) if False else dp.wet_lookup(ENp[:, 0], ENp[:, 1])
    wet = cv2.erode(wet.reshape(yy0.shape).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    vs = v[::4, ::4]
    thr = np.quantile(vs[wet], 0.99)
    sel = wet & (vs >= thr)
    g = np.array([xx0[sel].mean(), yy0[sel].mean()])
    EN = dp.apply_h(np.linalg.inv(Hwr), L.undistort(dp.apply_h(Hi, np.array([[w / 2, h / 2], g]))))
    dE, dN = EN[1] - EN[0]
    az = np.degrees(np.arctan2(dE, dN)) % 360
    j = np.argmin(np.abs(((tab[:, 0] - az + 180) % 360) - 180))
    print(f"{clip} (file {fname}): glint at px ({g[0]:.0f},{g[1]:.0f}) of {w}x{h}, {np.hypot(dE, dN):.1f} m "
          f"from centre -> sun az {az:.0f} deg -> {times[j] - timedelta(hours=6):%H:%M} MDT")
