"""Shadow azimuth / length in the UAS GCP stills -> solar time (21 Mar 2018, Parkdale)."""
import sys
sys.path.insert(0, ".")
import numpy as np
import drone_piv as dp
from datetime import datetime, timedelta

# (clip, label, feet full-res px, shadow tip full-res px, length usable?)
# crop origin (cx-150, cy-150), crop px / 1.5 -> full res
def full(c, p):
    return (c[0] - 150 + p[0] / 1.5, c[1] - 150 + p[1] / 1.5)

S = [("GOPR0489", "wader mid-channel", (1920, 630), (228, 230), (235, 320), False),
     ("GOPR0489", "person left bank", (462, 920), (185, 185), (255, 300), True),
     ("GOPR0492", "person right bank", (2090, 340), (215, 240), (238, 365), True),
     ("GOPR0492", "person left bank", (170, 960), (240, 230), (270, 330), True)]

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


times = [datetime(2018, 3, 21, 12) + timedelta(minutes=m) for m in range(0, 14 * 60)]   # 06:00-20:00 MDT in UTC
tab = np.array([sun(t) for t in times])
for clip in ("GOPR0489", "GOPR0492"):
    ref, _ = dp.ref_image(clip)
    h, w = ref.shape
    s = w / 2704.0
    L = dp.Lens(dp.lens_k(clip), w, h)
    Hwr, _, _ = dp.water_homography(clip, L)
    Hi = np.linalg.inv(Hwr)
    for c, lab, cc, f, tip, use_len in [x for x in S if x[0] == clip]:
        p = np.array([full(cc, f), full(cc, tip)]) * s
        EN = dp.apply_h(Hi, L.undistort(p))
        dE, dN = EN[1] - EN[0]
        az_sh = np.degrees(np.arctan2(dE, dN)) % 360
        az_sun = (az_sh + 180) % 360
        ln = np.hypot(dE, dN)
        el = np.degrees(np.arctan2(H_PERSON, ln))
        k = np.argmin(np.abs(((tab[:, 0] - az_sun + 180) % 360) - 180))
        t_az = times[k] - timedelta(hours=6)
        msg = f"{clip} {lab}: shadow az {az_sh:.0f} deg -> sun az {az_sun:.0f} -> {t_az:%H:%M} MDT"
        if use_len:
            msg += f"; shadow {ln:.2f} m -> sun elev ~{el:.0f} deg (sun at that time: {tab[k, 1]:.0f} deg)"
        print(msg)
for hh in (8, 10, 11, 12, 13, 14, 15, 16, 17, 18):
    a, e = sun(datetime(2018, 3, 21, hh + 6))
    print(f"  {hh:02d}:00 MDT sun az {a:.0f} el {e:.0f}")
