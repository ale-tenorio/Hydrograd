# Parkdale PIV notes (tripods XS5 / XS7 / XS7aux, UAS GoPro)

Outputs: `DATA/analysis/videos/piv/<clip>/planes/` (tripod grid runs with saved correlation planes),
`DATA/analysis/videos/piv/pool_<group>/planes/` (pooled), figures in `DATA/analysis/publication/`
(`pk6_<clip>`, `ps_<site>_<n>`, `pk6_all.pdf`, captions in `*_caption.txt`).
DATA = /storage/group/xzl123/default/Alejandro/ArkansasParkdale_USGS_2018.

## Processing (tripod_piv.py)
- Ensemble correlation on the water-plane projected frames (0.05 m px, WS 32 / OV 16), running-mean
  background (+-25 frames), gaps 1-8 frames, 5 time blocks. Planes per clip saved
  (`corr_planes.npz`) so clips can be pooled: `PIV_SUBDIR=planes python tripod_piv.py <GROUP> --pool`.
- Pools (POOLS): XS5_20 = MVI_0175-0178, XS7_20 = MVI_0179/0181, XS7_21 = MVI_0193-0195,
  XS7aux_20 = MVI_0185-0187. Stage steady within each group (logger range 4-23 mm).
  Pooled SE: clips as blocks, weighted by their frame pairs (MVI_0194 holds ~90 % of XS7_21).
  Pools agree with each clip within ~1-2 % speed, 0.5-2 deg direction; they do not add coverage
  (each clip's ensemble has already converged: s2n measures the correlation shape, not noise).
- Tried and rejected (options kept, off by default):
  - frame differencing (PIV_BG=diff): speeds ~35 % high, falling with gap (sub-pixel motion per
    frame here, ~0.7 px; the -C((g+-1)d) lobes bias short gaps). Works at VGC2020 (~2 px/frame).
  - zero-lag mask in pool (PIV_ZMASK=1): loses short-gap peaks, kept windows drop (81 -> 67 at XS7);
    bed-visible windows do not come back: no surface motion there.
- FULL_VIEW (XS7, XS7aux): windows over the whole camera view, not only the model's wetted area
  (19-25 % of the XS7 view is in the model). Kept windows at XS7 ~105 -> ~338 per clip; speeds
  outside the model match those inside (0.87-0.88 vs 0.86-0.90 m/s).
  `water` column: model wet mask where the orthoimage maps it, else valid-velocity windows and the
  gaps they enclose (fill_holes) - the unmapped dry gravel bar is not water. A motion-energy water
  test was tried and dropped (follows range/texture). `in_model`: windows the inversion can use
  (make_observations drops the rest via locate_cells anyway).

## Pooled results (median SE of kept windows)
XS5_20 265 kept, 0.021 m/s; XS7_20 349, 0.026; XS7_21 347, 0.017; XS7aux_20 128, 0.033.

## Figures (pub_figures_piv.py pk6:<clip>, ps:<site>)
Uniform speed cells (SE/|u| only in captions: median 2-3 %, no visible opacity range), white
arrows identical in both panels, 1 m/s key, one legend row, statistics in caption files, no model
outline, graticule in the camera panel labelled outside the frame (stops at the farthest water).
Projected-frame overlay in (a) available (PIV_ORTHO_FRAME=1) but off: smeared banks look bad.

## Open
- Bed inversions on hold (user, 2026-12-02). Observations still read the per-clip root CSVs; switch
  make_observations to the pooled planes CSVs before the next inversion.
- Image-mode PIV at XS7/XS7aux keeps almost nothing (s2n ~1.05): not diagnosed.
- Drone pipeline (drone_piv.py) has no planes/pooling.
