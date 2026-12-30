# asteroid-colmap

Download the Dawn Framing Camera images of Vesta's RC3 approach from the PDS and turn them into a
georeferenced **landmark catalog** using [COLMAP](https://github.com/colmap/colmap). The catalog
can then be used for navigation: the package finds its landmarks in new images by normalized
cross-correlation (NCC) and estimates each camera's position and attitude relative to Vesta, with
a covariance. It also writes figures for every stage.

The same pipeline takes ESA **Hera** Asteroid Framing Camera (AFC) images of Didymos and
Dimorphos, with the image poses computed from the Hera SPICE kernels instead of PDS3 labels; see
[Hera: Didymos and Dimorphos](#hera-didymos-and-dimorphos).

```
PDS FITS + labels ─► 8-bit PNG + body masks ─► COLMAP SIFT / matching / mapping
  (or Hera images + SPICE)                  ─► least-squares matching of every track (sub-pixel)
                 ─► similarity fit to the label poses ─► body-fixed landmarks (Claudia″) ─► plots
curated landmarks ─► NCC maplets ─► new images: NCC matches + attitude fit ─► relative pose + arc
```

> **Hera or Dawn?** The Vesta images come from NASA's **Dawn** mission; RC3
> ("Rotational Characterization 3") is a Dawn Vesta approach sub-phase, flown on 24–25 July 2011.
> ESA's Hera carries two Asteroid Framing Cameras built on the Dawn FC heritage. Hera never
> visited Vesta, but the `hera-didymos` and `hera-dimorphos` datasets run the same steps on its
> images.

**Figures** (PDF; GitHub shows them when you open them): the
[landmark map](examples/vesta_rc3/plots/08_landmark_map.pdf) and every other figure of the RC3 run
in [examples/vesta_rc3/plots/](examples/vesta_rc3/plots/).

## The Vesta RC3 result

130 clear-filter (F1) images from FC2. Archive: `DWNVFC2_1B/DATA/FITS/2011123_APPROACH/`, sub-directories
`2011205_RC3` and `2011205_RC3B`. Each sequence covers one full Vesta rotation of 5.3 h from a range of
about 5,500 km, at 0.49 km/px. RC3 views latitudes 15° to 4° at a phase angle of 43° to 32°. RC3B views
latitudes −16° to −27° at a phase angle of 13° to 8°.

| | label-poses mode (default) | incremental mode (check) |
|---|---|---|
| registered images | 130 / 130 | 130 / 130 |
| landmarks (track ≥ 3) | 86,334 | 86,641 |
| grades A / B / C | 26,237 / 38,804 / 21,293 | 26,550 / 38,880 / 21,211 |
| curated set (one per 10 × 10 km cell) | 7,372 (A 5,957 / B 1,415) | 7,369 |
| observations | 605,226 | 609,936 |
| median track length / reprojection error | 5 / 0.045 px | 5 / 0.045 px |
| median triangulation angle | 28.5° | 28.5° |
| camera-centre residual vs label (RMS) | 1.46 km | 1.44 km |
| … along the line of sight / sideways (RMS) | 0.84 / 1.19 km | 0.85 / 1.17 km |
| attitude difference vs label (median) | 60″ | 59″ |
| landmark offset under the label poses (median) | 1.8 px | 1.8 px |
| COLMAP mapping time (CPU) | **30 s** | 274 s |
| sub-pixel refinement of the tracks (CPU) | 21 min | 21 min |

The tracks are measured again to a fraction of a pixel by least-squares matching, which is on by
default ([Sub-pixel refinement](#sub-pixel-refinement-of-the-tracks)). Without it
(`reconstruct --no-refine-keypoints`), the label-poses catalog has 94,543 landmarks, a median
reprojection error of 0.24 px and camera residuals of 2.22 km and 81″. The incremental mapping
shared the CPU with another run; alone it takes about 226 s.

The camera residuals are kilometres, but they cost little in the image: under the label poses
the landmarks land 1.8 px (median) from where they are measured. A 5.5° camera at 5,500 km
barely sees a sideways shift or a change of range; see [Accuracy and caveats](#accuracy-and-caveats).

Each landmark is one surface feature: no two landmarks share a keypoint, and no landmark is measured
twice in one image (see the [duplicate-keypoint pitfall](#mapping-modes)). The two modes match 75,045
landmarks to each other through shared keypoints. The two catalogs differ by a common offset of about
0.05 km, and after removing it they agree to **7 m median and 16 m p90**. See
[Validation](#validation-two-independent-mapping-modes) below.

Heights above the 286.3 × 278.6 × 223.2 km ellipsoid range from −9.3 km (p5) to +8.0 km (p95).
99 % of the landmarks lie between 77.5°S and 45.5°N; the curated set reaches 89°S and 56°N. The north had
not been mapped yet because it was in polar night during the approach.

## Installation

```bash
pip install -e ".[interactive,dev]"     # Python >= 3.10; plotly for the 3-D HTML page, pytest
```

COLMAP is driven through its command-line interface, so you need the `colmap` binary:

```bash
brew install colmap                     # macOS
conda install -c conda-forge colmap     # any platform
sudo apt install colmap                 # Debian / Ubuntu
```

You can also build COLMAP from source and point `$COLMAP_BIN` or `--colmap` at the executable. The
results above were produced with COLMAP 4.2.0.dev0, CPU only. A GPU build (`--gpu`) speeds up feature
extraction and matching.

## Usage

```bash
asteroid-colmap run -w work              # download → prepare → reconstruct → catalog → plot
```

The same steps one at a time:

```bash
asteroid-colmap download    -w work      # 130 FIT + LBL (≈ 540 MB) and work/metadata.csv
asteroid-colmap prepare     -w work      # PNGs, feature masks, automatic orientation check
asteroid-colmap reconstruct -w work      # COLMAP (label-poses mode) + LSM refinement; --mode incremental
asteroid-colmap refine      -w work      # (re)run only the LSM refinement of the selected model
asteroid-colmap catalog     -w work      # work/catalog/*.csv, *.ply, summary.json
asteroid-colmap plot        -w work      # work/plots/*.pdf + pointcloud.html
asteroid-colmap info        -w work      # dataset, camera model and the latest summary
```

Navigation with the finished catalog (see [Navigation](#navigation-matching-new-images-to-the-catalog)):

```bash
asteroid-colmap templates -w work                                  # NCC maplets: work/catalog/templates.npz
asteroid-colmap match     -w work --name opnav022 --source vesta-opnav   # download OPNAV_022 and match it
asteroid-colmap match     -w work --name catalog --catalog-images  # or the catalog's own 130 images
asteroid-colmap pose      -w work --name opnav022                  # relative pose and smoothed arc
```

These options are the most useful (`asteroid-colmap <step> -h` lists the rest):

| option | step | effect |
|---|---|---|
| `--max-images N` | download | evenly sub-sample N images, for a quick test run |
| `--subdirs 2011205_RC3` | download | one sequence only |
| `--flip auto\|none\|ud\|lr\|rot180\|...` | prepare | array orientation (auto picks `ud` for these FITS files; Hera datasets test all 8 flips and transposes) |
| `--mode label-poses\|incremental` | reconstruct | mapping strategy, see below |
| `--no-refine-poses` | reconstruct | keep the label poses fixed and only triangulate |
| `--matching pairs\|exhaustive\|sequential` | reconstruct | `pairs` (default) matches views less than `--max-view-angle` (40°) apart |
| `--skip-features` | reconstruct | reuse the feature database and re-run mapping only |
| `--no-refine-keypoints` | reconstruct | keep the SIFT keypoint positions (no least-squares matching) |
| `--refine-keep-unrefined` | reconstruct, refine | keep the observations LSM cannot refine, at their SIFT position, instead of dropping them |
| `--formats pdf png` | plot, match, pose | figure files to write: PDF only by default; add `png` for previews |
| `--spacing 10` | catalog | cell size (km) of the curated subset |
| `--size 31`, `--views 4` | templates | maplet width in samples, reference views per landmark |
| `--source DATASET` \| `--images DIR ...` \| `--catalog-images` | match | where the new images come from: a dataset to download (default `vesta-opnav`), folders of FIT + LBL pairs you already have, or the catalog's own images |
| `--name NAME` | match, pose | run folder under `work/navigation/` |
| `--min-ncc 0.8`, `--search 6`, `--coarse-search 20` | match | acceptance threshold, and search half-widths in pixels |
| `--estimate-position` | match | let the attitude fit move the position too (weak at these ranges; `pose` estimates it properly) |
| `--noise-model ncc\|fixed` | pose | weight each match by the noise measured for its NCC peak (default), or give every match `--sigma` |
| `--sigma 0.3` | pose | pixel σ of the first pass, and of every match with `--noise-model fixed` |
| `--dedup 4` | pose | drop matches within this many pixels of a match with a higher NCC peak (0 keeps all) |
| `--attitude-prior ARCSEC` | pose | tie the attitude to the label's with this 1σ (off by default; the pose then no longer comes from the images alone) |
| `--no-consider` | pose | leave the landmark map's error out of the covariance |
| `--degree 2` | pose | polynomial degree of the smoothed arc |

On an Apple-silicon laptop with CPU-only COLMAP, feature extraction takes 0.8 min, matching 3.1 min, and
mapping 30 s in label-poses mode or 3.8 min in incremental mode. A workspace takes about 1 GB: the raw
FITS are 540 MB, the COLMAP database 190 MB, and the catalog 150 MB, most of it `observations.csv`.
Navigation adds about 10 s for the maplets, about 1.4 images/s for matching and 0.2 s per image for
`pose` (two passes). The maplets take 74 MB, the OPNAV_022 download 60 MB, and `matches.csv` 8 MB for OPNAV_022
and 98 MB for the 130 catalog images.

## Pipeline

1. **download** reads the PDS directory listings and fetches the FIT and LBL files for the chosen
   filters in parallel. It then parses every PDS3 label into `metadata.csv` (time, quaternion,
   spacecraft vector, Sun vector, sub-spacecraft point, phase). The Vesta rotation model is checked
   against the label sub-spacecraft points, and agrees to better than 0.001°.
2. **prepare** stretches the calibrated radiance to 8-bit inside the body. It writes a feature mask
   that is eroded 8 px from the limb and the terminator, so that SIFT does not fire on the silhouette.
   It also detects the array orientation by comparing the observed lit disk with the disk predicted
   from the label geometry. The stored FITS rows are bottom-up, so `ud` is selected
   ([figure 03](examples/vesta_rc3/plots/03_orientation_check.pdf)).
3. **reconstruct** extracts DSP-SIFT features with the intrinsics held fixed, and keeps one keypoint
   per pixel. The OPENCV model comes from the instrument kernel: fx = 10716.2 px, fy = 10723.1 px,
   k1 = 0.189. Image pairs are chosen from the label viewing geometry, then matched with guided
   matching. Mapping uses one of the two modes below. Every track is then measured again to a
   fraction of a pixel by least-squares matching and bundle-adjusted once more
   ([below](#sub-pixel-refinement-of-the-tracks)).
4. **catalog** fits a robust similarity transform (Umeyama, outlier-trimmed) from the COLMAP camera
   centres to the label spacecraft positions in the body-fixed frame. It keeps one observation per
   landmark and image, converts every point to km, latitude/longitude and height above the
   ellipsoid, then grades the points, picks a curated subset, and writes each observation in three
   pixel conventions.
5. **plot** writes 11 figures as vector PDFs, and an interactive Plotly point cloud.
6. **templates**, **match** and **pose** use the catalog for navigation; see
   [Navigation](#navigation-matching-new-images-to-the-catalog).

### Mapping modes

`label-poses` (default) seeds a COLMAP model with the PDS label poses and alternates
`point_triangulator` (poses fixed) with `bundle_adjuster` (poses and points refined), for two rounds.
This mode has three advantages:

- The model is born in the body-fixed frame and in km.
- It needs no initial image pair. With a 5.5° field of view the views are nearly affine, so two-view
  geometry is weakly conditioned.
- It is about 7× faster.

`incremental` runs COLMAP's standard `mapper` from scratch without any prior poses. The result is
tied to the body frame afterwards, by the same similarity fit used in the catalog step. This makes it
an independent check on both the label pointing and the label-poses catalog.

> **Narrow-angle pitfall.** COLMAP rejects any camera whose focal length is more than
> `Mapper.max_focal_length_ratio` (default 10) times the image size. It does this silently: the mapper
> reports "No good initial image pair found", and the triangulator returns an empty model. The Dawn FC
> ratio is 10.47, so every mapping call here raises the limit to 2 × the camera's ratio. Any
> narrow-angle camera, for example an OSIRIS-REx PolyCam, NEAR MSI or Hera AFC, hits the same wall.

> **Duplicate-keypoint pitfall.** SIFT gives a keypoint with two dominant gradient directions a second
> orientation, and stores it as a second keypoint at the same pixel. The copies can join different
> tracks, so one surface feature becomes two landmarks, typically about 0.5 km apart. COLMAP's covariant
> extractor, which it uses for DSP-SIFT and affine-shape SIFT, ignores
> `SiftExtraction.max_num_orientations`, so setting that option to 1 changes nothing. On RC3, 18 % of
> the keypoints were such copies, and half of the landmarks shared a keypoint with another landmark.
> The package therefore keeps one keypoint per pixel in the database after extraction. The catalog also
> keeps one observation per landmark and image, because COLMAP occasionally puts two distinct
> keypoints of one image, a few pixels apart, in the same track.

### Sub-pixel refinement of the tracks

SIFT finds a keypoint to about a quarter of a pixel, and matching only decides which keypoints
belong together. As in the visual-odometry pipeline this package borrows from (`epod_rematch`),
`reconstruct` therefore measures every track again by **least-squares matching** (LSM, Gruen
1985) before the catalog is built ([lsm.py](src/asteroid_colmap/lsm.py),
[refine.py](src/asteroid_colmap/refine.py)):

1. Each point's anchor is the observation that sees its surface most nearly face-on; its
   21 × 21 px window of the calibrated image is the template.
2. In every other image, an affine warp plus gain and offset is fitted to that template by
   Gauss–Newton steps (at most 1 px each), with Gaussian weights and a cubic-spline image
   model. The starting warp is the one the local tangent plane of the point predicts between the
   two views, so oblique views start close.
3. A measurement is accepted when it converges, moves less than 2 px from the SIFT keypoint and
   correlates at least 0.9 with the template. Points keep their anchor and accepted
   measurements (at least two), and the model is bundle-adjusted once more with the intrinsics
   fixed (`sparse/refined_adjusted`).

On the RC3 model (`round2_adjusted`, 97,330 points and 834,960 observations; 21 minutes on a
laptop CPU), LSM accepts 527,514 of the 737,630 non-anchor measurements (71.5 %), with a median
move of 0.36 px. COLMAP's mean reprojection error after the final adjustment:

| | observations | mean reprojection error |
|---|---|---|
| SIFT keypoints, all observations | 834,960 | 0.390 px |
| SIFT keypoints, only the observations LSM accepts | 621,188 | 0.229 px |
| **LSM positions, the same observations** | 621,188 | **0.070 px** |

On the same observations, LSM lowers the error 3.3 times. The catalog built from the refined
model has a median reprojection error of 0.045 px instead of 0.238 px, and its camera poses lie
closer to the labels: position RMS 1.46 km instead of 2.22 km, attitude 60″ instead of 81″, and
the landmarks under the label poses 1.8 px instead of 2.4 px from where they are measured.

The price is the rejected measurements. Measurements across the two sequences (phase 32–43°
against 8–13°) look different, and LSM accepts 45 % of them against 77 % within a sequence. The
refined catalog has 86,334 landmarks instead of 94,543, 26,237 grade A instead of 33,946 (shorter
tracks), a median triangulation angle of 28.5° instead of 34.5°, and 11,094 instead of 17,166
points seen in both sequences. The rejected measurements are the poor ones: kept at their SIFT
positions (`--refine-keep-unrefined`), their median post-fit residual is 0.64 px against 0.14 px
for the refined ones, and they pull the refined ones with them. Keep them when every tie between
images counts, for example with few images.

On a synthetic scene (a textured plane seen by three Dawn FC views,
`tests/test_lsm.py`), LSM moves keypoints that start 0.5 px (median) from the truth to within
0.001 px.

## Catalog files

All files are written to `<workdir>/catalog/`. Example copies from the RC3 run are in
[examples/vesta_rc3/](examples/vesta_rc3/). The two largest files are not included there.

| file | content |
|---|---|
| `landmarks.csv` | every point with track ≥ 3: `landmark_id`, `x/y/z_km`, `lat/lon_deg`, `radius_km`, `height_km`, `track_length`, `reproj_error_px`, `max_tri_angle_deg`, `mean_range_km`, `gsd_km`, `gray`, `grade`, `outlier` |
| `landmarks_curated.csv` | the best grade A/B landmark per equal-area 10 km cell (7,372 for RC3) |
| `observations.csv` | one row per (landmark, image), described below |
| `cameras.csv` | per image: geometry from the label, registration, landmark count, reprojection RMS, the aligned COLMAP pose (`sfm_x/y/z_km` and `sfm_qw/qx/qy/qz`, the scalar-first quaternion of the body-fixed → camera rotation), the landmark offset under the label pose (`label_offset_u/v_px`, median of projection − measurement, and its length `label_offset_px`), and the residuals relative to the label: `position_residual_km` split into `position_range_km` (+ = COLMAP farther from the body), `position_east_km`, `position_north_km` and `position_lateral_km`, then `attitude_residual_deg`, `boresight_du/dv_px` and `twist_deg` |
| `landmarks.ply` | point cloud in km, body-fixed (for MeshLab or CloudCompare) |
| `summary.json` | counts, alignment statistics (with `position_range_rms_km`, `position_lateral_rms_km` and `boresight_median_px`), the landmark offset under the label poses (`label_pointing_offset_median_px`, and the median (u, v) per sequence in `label_pointing_offset_by_sequence_px`), the similarity transform, and the COLMAP version |
| `templates.npz` | written by `templates`: the NCC maplet of every curated landmark (not in the examples, 74 MB) |

Each row of `observations.csv` holds:

- `u, v`: COLMAP pixel coordinates in the oriented PNG; the image corner is 0 and the first pixel centre is 0.5.
- `sample_ik, line_ik`: 0-based pixel-centre coordinates in the instrument-kernel frame.
- `fits_col, fits_row`: the same point as indices into the stored FITS array.
- `residual_u/v_px`: reprojection residuals.
- `label_pred_du/dv_px`: the offset from the position predicted by the label pose.
- `emission_deg`, `incidence_deg`.

**Frames.**

- Positions are in Vesta's IAU 2015 "Claudia double-prime" body-fixed frame:
  pole RA/Dec 309.031°/42.235°, W0 = 285.39°, planetocentric latitude, east-positive longitude in
  [0°, 360°). This is the frame the Dawn FC PDS labels use. The older `dawn_vesta_v04.tpc` "Claudia"
  frame has W0 = 75.39°, which is off by 210°.
- Landmark grades:
  - **A**: track ≥ 8, angle ≥ 15°, error ≤ 1 px.
  - **B**: track ≥ 4, angle ≥ 5°, error ≤ 2 px.
  - **C**: everything else.
- `outlier` means |height| > 60 km.

## Figures

All figures share the "MCMC journal look" of the author's figure style guide, the same as the MCMC,
visual-odometry and cylindrical-harmonics repositories. [figstyle.py](src/asteroid_colmap/figstyle.py)
is that guide's module, verbatim. The style is applied inside each plot call, so importing the
package does not change your matplotlib settings.

- **Printed size.** Every figure is drawn at the width it prints, the `new-aiaa` text width of
  6.50 in (or 0.62 of it for figure 05), and cropped to exactly that width, so a PDF included at
  `width=\textwidth` keeps its 6–8 pt text.
- **Text.** Computer Modern (CMU Serif): 8 pt axis labels, 7 pt panel titles and ticks, 6–6.5 pt
  keys and notes. Labels are in Title Case with the unit in brackets.
- **Colours.** Okabe–Ito colours with one job each in every figure: blue for what is measured or
  estimated, vermillion for the a priori (label) prediction, green for the COLMAP reconstruction,
  grey for rejected points and context. Sequences take the colours in that order; grades A, B and C
  are blue, green and orange. Magnitudes use viridis, heights RdBu_r with symmetric limits (0 is
  white), images grey.
- **Layout.** Keys sit above the data, without a frame, and carry the figure's key numbers (the
  former subtitles). Axes have no top or right spine, ticks point inward, and only value axes and
  maps get a faint grid. Markers have white edges; histograms have light fills with an outline.
- **Files.** A vector PDF with TrueType fonts (dense scatters and images rasterised at 600 dpi);
  `--formats pdf png` adds a 300 dpi PNG preview. Heights and lengths switch to metres for bodies
  smaller than 5 km, such as Didymos.

The RC3 figures are in [examples/vesta_rc3/plots/](examples/vesta_rc3/plots/). The figures with
images and dense point clouds (01, 03, 04, 07, 08) are 1–4 MB each.

| figure | content |
|---|---|
| `01_montage` | prepared input frames, evenly spaced in time |
| `02_geometry` | sub-spacecraft ground track with the polar-night band; range and phase against hours since sequence start |
| `03_orientation_check` | observed silhouettes against the label-predicted lit ellipsoid, for every flip |
| `04_features` | landmark observations on the best-connected image of each sequence |
| `05_covisibility` | landmarks shared by every image pair |
| `06_alignment` | per image, relative to the label poses: position residual along the line of sight and sideways, pointing difference at the boresight and at the landmarks, and twist |
| `07_pointcloud` | four orthographic globe views of the landmarks, coloured by height |
| `08_landmark_map` | equirectangular map by height, curated subset by track length, and a south-polar view (Rheasilvia, for Vesta) |
| `09_quality` | track length, reprojection error, triangulation angle and height, stacked by grade, with the grade thresholds |
| `10_radius_vs_latitude` | height against latitude as a log-density hexbin, with the median and quartiles per 5° band |
| `11_landmark_chips` | image patches of grade A landmarks across their views |
| `pointcloud.html` | rotatable Plotly point cloud (needs the `interactive` extra) |

For example: [the globe views](examples/vesta_rc3/plots/07_pointcloud.pdf),
[the pose residuals against the labels](examples/vesta_rc3/plots/06_alignment.pdf) and
[the landmark quality by grade](examples/vesta_rc3/plots/09_quality.pdf).

## Navigation: matching new images to the catalog

Three commands turn the catalog into a navigation map and use it on images that were not part of
the reconstruction.

1. **`templates`** builds a *maplet* for each curated landmark, as in stereophotoclinometry. A
   maplet is a 31 × 31 grid of heights on the landmark's tangent plane, at the catalog's median
   ground sample distance (0.492 km). Its normal and heights are smoothed from the neighbouring
   landmarks. The maplet also stores the landmark's brightness in up to four catalog images, chosen
   to spread the Sun directions as widely as possible. 6,813 of the 7,372 curated landmarks get a
   maplet, with 3.9 views on average.
2. **`match`** predicts every visible landmark in a new image from the label pose. It renders each
   landmark from the reference view whose Sun direction is closest (within 30°), by intersecting
   each pixel's ray with the height grid, and searches for it by masked NCC. There are three
   passes:
   1. 160 high-contrast landmarks are searched over ±20 px, to remove the label's pointing error.
   2. Every visible landmark is searched over ±6 px. A match is accepted when its NCC peak is at
      least 0.8 and leads the runner-up peak by at least 0.1. A robust attitude fit follows.
   3. The landmarks are rendered again at the fitted attitude, searched over ±3 px, and the
      attitude is fitted again.

   The position is held at the label's. The result is a pixel measurement of every matched
   landmark and a corrected attitude for each image, with its covariance.
3. **`pose`** estimates the full pose, position and attitude, from the matches alone:
   1. Matches closer than 4 px to a match with a higher NCC peak are dropped. Their 31-px
      templates overlap almost entirely, so their errors are nearly the same and counting both
      would shrink the covariance for nothing. This removes 0.1 % (OPNAV_022) to 0.9 % (catalog)
      of the matches.
   2. POSIT inside RANSAC (12-point samples, 2 px threshold) gives a starting pose without the
      label and rejects wrong matches.
   3. A robust least-squares fit of the six parameters gives the pose and its 6 × 6 covariance.
      The noise of a match depends strongly on its NCC peak: in the post-fit residuals, 0.35 px
      (catalog) to 0.49 px (OPNAV_022) per axis at NCC 0.83, and 0.05–0.10 px above 0.99. So every
      image is solved twice. The first pass gives every match σ = 0.3 px. Its residuals, binned
      by NCC (1.4826 × MAD per bin, made to decrease with NCC), give a noise table for the run,
      and the second pass weights each match with the σ of its NCC peak. Outliers are cut at
      3σ of the normalised residual, and a last plain least-squares pass on the inliers gives
      the estimate and the covariance. When the post-fit χ²/dof exceeds 1, the covariance is
      scaled up by it.
   4. The covariance of step 3 is *formal*: it knows only the pixel noise, and it shrinks as
      the number of matches grows. A pose solved on the landmark map is relative to that map,
      and an error of the map leaves no trace in the residuals. The *considered* covariance
      adds that error. Its size is read where the map was made: the second moment of the
      catalog's own COLMAP poses about their label poses (48″, 44″ and 26″ about the camera
      x, y and z axes, 0.87, 0.81 and 0.84 km along x, y and z). It is added in the camera
      frame of each pose, without cross terms between attitude and position (see
      [Consistency with the covariance](#consistency-with-the-covariance)).
   5. A weighted polynomial through each sequence's positions in J2000 (degree 2 by default) gives
      a smoothed arc. Its χ²/dof tests whether the formal covariances match the scatter.

   Each pose is compared with the label pose, with the attitude-only fit of `match`, and, for the
   catalog images, with the COLMAP pose. Against the label and COLMAP, the position error is
   also given in the RTN frame of the label trajectory (radial, transverse, normal), the attitude
   error as 3-2-1 Euler angles about the camera axes, and the normalised estimation error squared
   (NEES) of each against the full 6 × 6 covariance, formal and considered (see
   [Consistency with the covariance](#consistency-with-the-covariance)).

The matching searches around the label prediction, so it needs an a priori pose. The pose
solution does not.

### Results

Two runs are committed in [examples/vesta_rc3/navigation/](examples/vesta_rc3/navigation/), without
`matches.csv`:

* **`opnav022`**: the 15 clear-filter images of the optical-navigation sequence OPNAV_022
  (2011-07-31, a week after RC3, about 4,000 km, 0.35 km/px). None of them is in the catalog. The
  `vesta-opnav` dataset downloads them.
* **`catalog`**: the 130 catalog images. Each one is matched without its own reference views, so the
  result can be compared with the COLMAP poses.

| | `opnav022` | `catalog` |
|---|---|---|
| images with a pose | 15 / 15 | 130 / 130 |
| landmarks searched / accepted / inliers | 20,068 / 16,780 / 16,026 | 235,216 / 189,475 / 184,339 |
| inliers per image (median) | 1,069 | 1,413 |
| median NCC of the inliers | 0.978 | 0.968 |
| RMS at the label pose → after the attitude fit | 4.63 → 0.313 px | 1.84 → 0.274 px |
| attitude correction (median) | 91″ (4.6 px) | 41″ (1.8 px) |
| corrected attitude vs COLMAP: landmark reprojection | – | 0.058 px median, 0.115 px max |
| relative pose: duplicates dropped / inliers per image (median) | 15 / 1,041 | 1,785 / 1,316 |
| relative pose: RMS / median σ of a match (NCC noise model) | 0.329 / 0.112 px | 0.254 / 0.092 px |
| relative pose: formal 1σ range / east / north (median) | 0.04 / 0.18 / 0.18 km | 0.04 / 0.13 / 0.13 km |
| relative pose: formal 1σ about camera x / y / z (median) | 9.8″ / 9.8″ / 2.2″ | 5.0″ / 5.2″ / 1.4″ |
| relative pose: considered 1σ radial / transverse / normal (median) | 0.84 / 0.94 / 0.77 km | 0.84 / 0.92 / 0.77 km |
| relative pose: considered 1σ about camera x / y / z (median) | 49″ / 45″ / 26″ | 48″ / 45″ / 26″ |
| relative pose: body-centre pixel 1σ (max) | 0.05 px | 0.03 px |
| estimate − label, RMS range / east / north | 0.95 / 1.21 / 1.93 km | 0.80 / 0.54 / 1.01 km |
| estimate − COLMAP, RMS range / east / north | – | 0.19 / 0.28 / 0.33 km |
| attitude − label / − COLMAP (median) | 181″ / – | 53″ / 15″ |
| smoothed arc: χ²/dof (degree 2) | 1.7 | RC3 25, RC3B 26 |

The RMS is the plain RMS of the inliers' residuals. It is larger than the σ of a typical match
because the matches with a low NCC peak, which the fit weights down, are kept as long as they
are within 3σ of their own noise.

**What is well determined.** The range comes from the apparent size of the landmark pattern, and is
the best-determined direction: 0.04 km formal 1σ at 4,000–5,500 km. Sideways, a small shift of
the camera looks almost like a small rotation, and only the depth relief of the visible surface
separates the two. So the east and north 1σ are 3–4 times larger, and the lateral error trades
against the attitude error. This is the same weak mode as in the catalog's alignment (see
[Accuracy and caveats](#accuracy-and-caveats)). The pixel where the body centre appears
(`target_u_px`, `target_v_px`) stays well determined, to 0.05 px.

**What the noise model changed.** Before the NCC noise model, every match had σ = 0.3 px and the
outlier cut was at least 1 px, which kept matches up to about 10σ of the best ones. With the
matches weighted by their NCC peak, the catalog estimate moved closer to COLMAP in every
direction (RMS range / east / north 0.47 / 0.56 / 0.96 → 0.19 / 0.28 / 0.33 km, attitude 40″ →
15″), and to the label in north (1.66 → 1.01 km); OPNAV_022 moved closer to the label east and
north (1.72 / 2.17 → 1.21 / 1.93 km). Dropping duplicate matches changes almost nothing here, but
it costs nothing and protects against denser catalogs.

**Reading the comparisons.**

* **Against the label.** The estimates differ from the label by about 1–2 km (RMS per direction).
  The label pose fits the measured landmarks 7–14 times worse than the estimate (1.8 and 4.6 px
  RMS), so these differences are mostly label error.
* **Against COLMAP.** The two agree to 0.2 km in range and 0.3 km sideways, with a median
  attitude difference of 15″. They share the same landmark map, so they share its error, and
  this agreement says nothing about the map.
* **The χ²/dof of the arc.** For OPNAV_022, over 1.2 hours, the χ²/dof is 1.7 with a quadratic
  arc and 0.7 with a quartic one. RC3 and RC3B each last 5.25 hours, about one Vesta rotation.
  Their χ²/dof is 25 with a quadratic arc and still 7 and 4 with a degree-8 arc: the residuals
  about the arc, 0.20, 0.37 and 0.85 km RMS in range, east and north, are 5–6 times the formal
  1σ. Over 5 hours the spacecraft's path is close to a straight line, so this is an error in the
  estimates that changes smoothly as different sides of Vesta come into view: the error of the
  landmark map, which the formal covariance leaves out and the considered one includes. The
  smoothed arc's 1σ in `trajectory.csv` is formal: multiply it by √(χ²/dof), or use the
  considered 1σ of the single images.

#### Consistency with the covariance

Figure `06_pose_errors` plots each pose minus the references in RTN (R from the body centre to
the label position, N along the angular momentum of the label trajectory in J2000, T = N × R)
and as 3-2-1 Euler angles about the camera x, y and z (boresight) axes, inside the estimate's
±3σ: formal (dark band) and considered (light band). Its bottom row is the NEES, e′ P⁻¹ e, of
the position (3 dof), the attitude (3 dof) and both together (6 dof, with the
cross-covariance), against the considered covariance for the label and the formal one for
COLMAP, which shares the map. If the estimate is consistent and the reference exact, the NEES is
χ²-distributed: its mean is the number of degrees of freedom, and 95 % of the images fall inside
the two-sided 95 % band (0.22–9.35 for 3 dof, 1.24–14.4 for 6 dof).

| NEES: mean (% of images in the 95 % band) | position | attitude | position + attitude |
|---|---|---|---|
| simulated images, against the true pose (3 × 200 trials) | 3.2 (94 %) | 3.1 (95 %) | 6.2 (94 %) |
| `catalog` against the gravity-science trajectory, formal | 520 (0 %) | 562 (2 %) | 2.7 × 10⁶ (0 %) |
| `catalog` against the gravity-science trajectory, considered | 3.5 (92 %) | 4.2 (85 %) | 7.3 (92 %) |
| `catalog` against the label, formal | 416 (0 %) | 457 (0 %) | 8.1 × 10⁵ (0 %) |
| `catalog` against the label, considered | 2.7 (98 %) | 2.6 (100 %) | 5.2 (97 %) |
| `catalog` against COLMAP, formal | 38 (20 %) | 15 (35 %) | 81 (5 %) |
| `opnav022` against the label, formal | 693 (0 %) | 439 (0 %) | 1.4 × 10⁶ (0 %) |
| `opnav022` against the label, considered | 10 (53 %) | 23 (0 %) | 31 (0 %) |

The simulation (the scene of `tests/test_pose.py`: 400 landmarks seen from 5,500 km with
0.3 px of pixel noise and no map error) shows that the formal covariance describes the
measurement noise. On the Dawn images the formal NEES is in the hundreds: the map's error is
5–25 times the formal 1σ, and every pose solved on the map has it.

- **The gravity-science trajectory** is the independent test. The Dawn gravity team estimated
  the spacecraft trajectory and the camera pointing again with the data of the whole Vesta
  mission, and delivered them to NAIF in 2022 (kernels `dawn_grv_110723_120725_221108_v1.bsp`
  and `dawn_fc2_110723_120725_grv221108_v1.bc` in
  <https://naif.jpl.nasa.gov/pub/naif/DAWN/kernels/>; the pipeline does not use them). They
  cover all 130 catalog positions and 101 of the attitudes, but not OPNAV_022. Against them
  the considered covariance is consistent in position and in position + attitude, and slightly
  optimistic in attitude (mean 4.2 for 3 dof).
- **The label**, against the considered covariance, is in the band for 97–100 % of the catalog
  images. This test is not independent: the map error is estimated from the same images'
  COLMAP − label differences. For OPNAV_022 the label pointing is off by 3′ (the label pose puts
  the landmarks 4.6 px RMS from where they are measured, against 1.8 px for the catalog), more
  than the map error, so the attitude NEES stays high.
- **COLMAP** shares the landmark map with the estimate, so the comparison uses the formal
  covariance. Its positions differ from the estimate by 2–3 times the formal 1σ, which is the
  COLMAP poses' own error (from the bundle adjustment's weak modes) seen through the map.

**Why the map error has no cross terms.** In the COLMAP − label differences, each rotation comes
paired with the sideways shift that keeps the body centre on its pixel (correlations up to 0.8).
Kept in the considered covariance, these cross terms make the joint position + attitude NEES
against the gravity-science trajectory 26 (1 % in the band) for 6 dof. The pairing belongs to
COLMAP's weak mode and the label's errors, not to the error of a pose solved on the map, so
`map_scatter` sets them to zero. The joint NEES is then 7.3 (92 % in the band).

#### Absolute accuracy

Against the gravity-science trajectory, the 3-D RMS position error of the catalog images is:

| | 3-D RMS | mean R / T / N | 1σ scatter R / T / N |
|---|---|---|---|
| label (2011 navigation SPK) | 0.74 km | 0.16 / −0.55 / 0.21 km | 0.07 / 0.05 / 0.42 km |
| COLMAP (georeferenced to the labels) | 1.59 km | 0.16 / −0.33 / 0.20 km | 0.91 / 1.02 / 0.72 km |
| this estimate, NCC noise model | 1.61 km | −0.01 / −0.58 / 0.25 km | 0.85 / 1.02 / 0.67 km |
| this estimate, σ = 0.3 px and 1 px floor (before) | 2.14 km | | |

The label attitude is off by (21, 22, −10)″ on average about the camera x, y and z axes, with a
different offset in RC3 and RC3B. The map is tied to the labels by the georeferencing, so the
estimate inherits their mean offset (compare the mean columns). Its scatter, 0.7–1.0 km per
axis, is the map's error: the estimate and COLMAP have nearly the same error, so it comes from
the map, not from the matching. See [Accuracy and caveats](#accuracy-and-caveats).

### Output files

Each run is written to `<workdir>/navigation/<name>/`:

| file | content |
|---|---|
| `metadata.csv` | label geometry of the new images, as for the catalog |
| `matches.csv` | one row per searched (image, landmark): a priori and measured pixel (`u_apriori`, `v_apriori`, `u`, `v`, and the same point in the `sample_ik, line_ik` and `fits_col, fits_row` conventions), `ncc` and the runner-up `ncc_second`, `accepted`, `inlier`, post-fit `residual_u/v_px`, the reference view used and its Sun-direction difference, emission, incidence, range |
| `poses.csv` | per image: landmarks searched, accepted and kept; the pass-1 shift; median NCC; pre-fit and post-fit RMS; the boresight correction `du_px, dv_px`, `twist_deg` and `correction_arcsec`; the corrected attitude `qw..qz` and its 1σ `sigma_rx/ry/rz_arcsec`; the position `x/y/z_km` (the label's unless `--estimate-position`). With `--catalog-images`, also the RMS distance to the landmarks projected with the COLMAP pose: of the NCC measurements (`sfm_measurement_rms_px`), the corrected pose (`sfm_estimate_rms_px`) and the label pose (`sfm_apriori_rms_px`) |
| `relative_pose.csv` | per image, from `pose`: matches used, `num_duplicates` dropped and `num_inliers` kept, the post-fit `rms_px` and the `median_sigma_px` of the noise model; body-fixed position `x/y/z_km` and attitude `qw..qz`; the same in J2000 (`j2000_*`); the sub-spacecraft point; the body-centre pixel `target_u/v_px` and its 1σ; the 1σ along range, east and north, in RTN (`sigma_radial/transverse/normal_km`) and about the three camera axes (`sigma_rx/ry/rz_arcsec`); the same for the considered covariance (`consider_sigma_radial_km..consider_sigma_rz_arcsec`); the full formal 6 × 6 covariance (`cov_xx..zz_km2`, `cov_rxrx..rzrz_arcsec2`, `cov_rxx..rzz_arcsec_km`; `pose_covariances` rebuilds it); and the differences from the label (`*_minus_label_*`, including RTN `radial/transverse/normal_minus_label_km`, Euler angles `rx/ry/rz_minus_label_arcsec` and the NEES `nees_position/attitude/pose_label`, formal, and `nees_*_label_consider`, considered), from the attitude-only fit (`*_ncc_*`) and, for the catalog images, from COLMAP (`*_sfm_*`) |
| `trajectory.csv` | per image: the smoothed position, its formal 1σ along range, east and north, the residual about the arc, the arc's `chi2_dof`, and smoothed minus label |
| `summary.json` | `matching` and `relative_pose` blocks: counts, medians, the NEES statistics, the NCC noise table (`noise_table`: NCC and σ per bin), the map error (`map_sigma`) and the options used |
| `plots/` | the six figures below |

All attitudes are scalar-first quaternions of the body-fixed → camera rotation (camera x right,
y down, z along the boresight). Positions are body-fixed km unless marked J2000.

| figure | content |
|---|---|
| `01_matches` | every searched landmark on one image, coloured by NCC (rejected ones in grey), and a true-scale zoom with arrows from the a priori to the measured position |
| `02_chips` | eight landmarks across the NCC range: the maplet, the rendering at the estimated pose, and the image at the estimated and at the a priori pose |
| `03_residuals` | measured − a priori (a common shift is a pointing error), measured − estimated, and the density of the post-fit residuals |
| `04_navigation` | per image: the boresight correction, the pre-fit and post-fit RMS, the landmarks searched, accepted and kept, and the median NCC |
| `05_relative_pose` | range, east and north minus the label with ±1σ and the smoothed arc; attitude minus the label for both fits; RMS for the label, attitude-only and 6-parameter fits; scatter against the formal 1σ |
| `06_pose_errors` | position minus the label (and COLMAP) in RTN and attitude error as 3-2-1 Euler angles, inside the formal and the considered ±3σ; the NEES of position, attitude and both against the 95 % χ² band (the label against the considered covariance, COLMAP against the formal one) |

For example: [the NCC matches on an OPNAV_022 image](examples/vesta_rc3/navigation/opnav022/plots/01_matches.pdf),
[maplets, renderings and image chips](examples/vesta_rc3/navigation/opnav022/plots/02_chips.pdf) and
[the relative pose of the catalog images](examples/vesta_rc3/navigation/catalog/plots/05_relative_pose.pdf) and
[its errors in RTN and Euler angles with the formal and considered ±3σ and the NEES](examples/vesta_rc3/navigation/catalog/plots/06_pose_errors.pdf).

## Hera: Didymos and Dimorphos

ESA's Hera carries two Asteroid Framing Cameras, AFC-1 and AFC-2: 1020 × 1020 px, 10 µm pixels,
a 106 mm lens (5.5° field of view) and a radial distortion term, all from the instrument kernel
`hera_afc_v06.ti`. In COLMAP's convention that is the OPENCV model with fx = fy = 10600 px,
cx = cy = 510 px and k1 = −1.28449 (AFC-1) or −0.40565 (AFC-2), the camera keys `hera_afc1` and
`hera_afc2`. Hera images carry no pose in their labels, so `ingest` computes every pose from the
SPICE kernels. That needs the `hera` extra:

```bash
pip install -e ".[hera]"                        # spiceypy
```

Two datasets are defined in [config.py](src/asteroid_colmap/config.py):

| dataset | target | body-fixed frame | notes |
|---|---|---|---|
| `hera-didymos` | Didymos | `DIDYMOS_FIXED` (PCK `hera_didymos_v06.tpc`: pole RA/Dec 60.94°/−71.67°, period 2.26 h) | Dimorphos is masked out of every image |
| `hera-dimorphos` | Dimorphos | `DIMORPHOS_FIXED` (FK: +X to Didymos, +Y along the orbital velocity) | the orientation comes from SPICE only; Didymos is masked out, and the body mask keeps the component that overlaps the predicted Dimorphos |

The steps:

```bash
# 1. the kernels the images need (from https://spiftp.esac.esa.int/data/SPICE/HERA/kernels/)
asteroid-colmap kernels -w hera -d hera-didymos --start 2026-11-01 --stop 2026-11-05
# 2. metadata.csv from your images: PDS4 labels, FITS headers, or a times CSV
asteroid-colmap ingest  -w hera -d hera-didymos --images path/to/afc1_images
# 3. the usual pipeline
asteroid-colmap prepare     -w hera -d hera-didymos
asteroid-colmap reconstruct -w hera -d hera-didymos
asteroid-colmap catalog     -w hera -d hera-didymos
asteroid-colmap plot        -w hera -d hera-didymos
asteroid-colmap templates   -w hera -d hera-didymos
asteroid-colmap match       -w hera -d hera-didymos --images path/to/new_images --name approach
asteroid-colmap pose        -w hera -d hera-didymos --name approach
# or everything at once: asteroid-colmap run -w hera -d hera-didymos --images path/to/afc1_images
```

- **`kernels`** reads the operational metakernel (`hera_ops.tm`, 82 kernels and 1.26 GB in
  version v182) and downloads only what the dates need: the SPK and CK files whose coverage
  overlaps `--start`/`--stop`, without the shape models (`--dsk` adds them), the CubeSat, ground
  station and planetary-moon kernels, and the instruments other than AFC. For early November
  2026 that is 22 files and about 190 MB. It writes a local metakernel,
  `hera/kernels/mk/hera_ops_local.tm`, whose paths may contain spaces.
- **`ingest`** reads image times from PDS4 labels (start/stop time, the mid-exposure time is
  used), from FITS headers (`DATE-OBS`-type keys and `EXPTIME`), or from `--times times.csv`
  with columns `file` (or `image`), `utc` and optionally `camera`. The camera is taken from the
  label or file name (`AFC-1`, `AFC_2`, ...) or from `--camera`; images of the other camera,
  images without a time, and images whose target is outside the field of view are skipped and
  reported. Images are grouped into sequences at gaps longer than `--sequence-gap` hours
  (default 2). `--time-offset` shifts every time, and `--abcorr` sets the aberration correction
  (default `LT+S`).
- For every image, SPICE gives the attitude (`HERA_AFC-1` or `HERA_AFC-2` relative to J2000),
  the target and Sun vectors, the body orientation at the light-time-corrected epoch (stored as
  `bf_qw..bf_qz`), the sub-spacecraft and sub-solar points, the phase, the pixel scale, and the
  position and radius of the other body of the binary, for masking. `rotation_model_check_deg`
  compares the built-in Didymos rotation model with SPICE (0.05–0.2″).
- **Orientation.** The AFC frames put +X along the image lines and +Y along the columns; `prepare`
  tests all eight flips and transposes of the stored array against the SPICE-predicted silhouette
  and keeps the best ([figure 03](#figures)).
- **Kernel coverage.** The public measured attitude (`hera_sc_meas_*`) ends with the kernels
  published; in `hera_ops.tm` v182 it ends on 2026-11-05. For later images use a newer metakernel
  (`--metakernel`), or the planned attitude of `hera_plan.tm`, which is only as good as the
  plan.
- **Scale.** The tuning that depends on the body's size (largest landmark height, curated cell,
  outlier floor of the similarity fit, maplet normals and smoothing, NCC position prior and
  occlusion margin) is derived from the body radius, the image range and the median ground sample
  distance unless the dataset sets it (`Tuning` in [config.py](src/asteroid_colmap/config.py); the
  Vesta datasets keep their published values). In early November 2026 Hera is 30–53 km from
  Didymos, about 3–5 m per pixel, so Didymos spans 150–250 px. Figures give heights in metres.

`metadata.csv` of a Hera workspace has the same columns as for Dawn (`image`, `fit_path`, `utc`,
`sequence`, `qw..qz`, `sc2tgt_*`, `sc2sun_*`, `sc_bf_*`, `range_km`, `subsc_lat/lon_deg`,
`subsolar_lat/lon_deg`, `phase_deg`, `pixel_scale_km`, ...), plus `camera`, `bf_qw..bf_qz` and,
for the masked body, `excl1_name`, `excl1_x/y/z_km` and `excl1_radius_km`.

These steps were checked against the real kernels (images synthesised at the SPICE geometry of
2026-11-04, when AFC-1 points at Didymos from 31 km) but not yet on real Hera images, which were
not public when this was written.

## Notebook

[notebooks/test_everything.ipynb](notebooks/test_everything.ipynb) checks the whole package in one
place. It:

* runs the unit tests;
* exercises the camera, rotation model, label parser and grading;
* recomputes the catalog invariants, the alignment statistics, the duplicate-keypoint checks and the
  mode comparison from the CSV files;
* redraws every figure;
* checks the maplets, the NCC matches of the two navigation runs, and the relative poses and their
  covariances.

Each check prints `✓` or `✗`, and the last cell fails if any check failed.

The notebook reads the workspace named by `ASTEROID_COLMAP_WORKDIR`, or `work/` if that exists. If
the second-mode catalog is in `ASTEROID_COLMAP_OTHER` or `work_inc/`, it compares the two modes
directly; otherwise it checks the stored RC3 comparison. Without a workspace it falls back to the
RC3 results in `examples/vesta_rc3`: no download and no COLMAP needed, but only the checks that the
curated subset supports. Set `RUN_PIPELINE = True` in its first code cell to run the full pipeline
from the notebook, and `RUN_NAVIGATION = True` to build the maplets and redo both navigation runs
(about 3 minutes plus the 60 MB download, on top of a finished catalog).

```bash
pip install -e ".[notebook,interactive]"
jupyter lab notebooks/test_everything.ipynb
# or headless, saving the outputs into the notebook:
jupyter execute --inplace notebooks/test_everything.ipynb
```

The committed copy was run on the full RC3 workspace with both navigation runs, where all 112 checks
pass. With only the committed examples, 89 checks run and pass.

## Validation: two independent mapping modes

Both modes start from the same feature database, so their landmarks can be matched through the
keypoints they share:

```bash
mkdir -p work_inc/colmap
cp -R work/images work/masks work/metadata.csv work/prepare.json work_inc/
sqlite3 work/colmap/database.db ".backup work_inc/colmap/database.db"
asteroid-colmap reconstruct -w work_inc --mode incremental --skip-features
asteroid-colmap catalog     -w work_inc
asteroid-colmap compare     -w work --other work_inc
```

The RC3 results are in [compare_incremental.json](examples/vesta_rc3/compare_incremental.json):

- 75,045 of about 86,500 landmarks are matched. Without the sub-pixel refinement it is 92,292 of
  about 94,500: each mode drops the measurements its least-squares matching rejects, and a match
  needs shared keypoints.
- The 3-D distance between matched landmarks is 49 m median and 57 m p90.
- Nearly all of that distance is a common offset of (−49, 0, 7) m. After removing it, the distance
  is **7 m median and 16 m p90** (16 m and 46 m without the sub-pixel refinement).
- The height difference is −1 m median and 47 m |p90|.

Shape is therefore reproducible to about 10 m, a few percent of the 490 m pixel. The
absolute position is set by how each mode is tied to the labels.

## Accuracy and caveats

- **Absolute position is good to a few km.** The catalog frame is tied to the PDS label poses by
  a similarity fit to the camera centres. Before that fit, the bundle adjustment has moved the
  model (1.1, −2.0, 1.5) km, 2.8 km in all, from the label frame (`similarity.t_km` in
  `summary.json`); take that as the size of the frame uncertainty. The two mapping modes agree to
  0.05 km because both are tied to the same labels, so their agreement measures shape, not
  absolute position.
- **Camera residuals of kilometres are expected.** A 5.5° camera at 5,500 km barely sees two
  motions:
  - moving sideways while turning to keep Vesta centred. A 2 km swing moves the boresight by
    3.9 px but the landmarks by only 0.1 px (median; 0.2 px max).
  - moving along the line of sight. 2 km changes the image scale by 0.04 % and moves the
    landmarks by about 0.2 px.

  The 1.46 km position RMS splits into 0.84 km along the line of sight and 1.19 km sideways. The
  sideways part follows the boresight offset (2.8 px median, the 60″ attitude difference), so treat
  the refined camera poses as a consistent pair, not as independent estimates. The range part
  drifts smoothly over each sequence, between −1.5 and +1.1 km, at a cost of less than 0.2 px.
- **The label pointing is biased by about 1.8 px.** Under the label poses the landmarks land
  1.8 px (35″) median from where they are measured. The offset is nearly constant within a
  sequence, a median (u, v) of (−1.4, −0.7) px in RC3 and (+0.6, −2.1) px in RC3B, and the
  incremental mode, which never uses the label poses, finds the same values. It is a pointing (or
  principal-point) bias of the labels that differs between the two sequences. Without the sub-pixel
  refinement the offset is 2.4 px, so about 0.6 px of that was the catalog's own error.
- **Coverage is limited by lighting.** Only the sunlit southern and equatorial terrain is mapped; the
  north was in polar night. Later Dawn phases (Survey, HAMO, LAMO) fill the gaps, and the archive
  layout and labels are the same.
- **Landmarks are SIFT points; the maplets are added afterwards.** Each catalog landmark is a 3-D
  point with a track. `templates` builds a local height grid and reference images around it, but not
  an albedo and slope model as stereophotoclinometry does. A landmark is therefore searched only
  when one of its reference views has a Sun direction within 30° of the new image's. Images under
  lighting very different from RC3 and RC3B find fewer landmarks.
- **Navigation inherits the map's error.** The pixel noise alone would give 0.04 km in range and
  0.13–0.18 km sideways. The error of the landmark map, which every pose solved on it shares, is
  about 0.8–0.9 km and 25–50″ per axis, and it dominates: against the Dawn gravity-science
  trajectory the catalog poses are good to 1.6 km RMS (3-D), the same as the COLMAP poses, while
  the labels are good to 0.74 km. Use the considered covariance (`consider_sigma_*`), not the
  formal one (see [Consistency with the covariance](#consistency-with-the-covariance)). Better
  matching does not help beyond this point: refining the landmarks by least squares on the
  navigation residuals, or tying the attitude to the label, changed the error against the
  gravity-science trajectory by less than 0.1 km. A better map does: in an offline test, a
  bundle adjustment that keeps the cameras near their label poses (10–30″ and 0.25 km), instead
  of a free one georeferenced afterwards, brought the catalog cameras to 0.9 km and the poses
  solved on that map to 1.2 km.
- `--max-view-angle` (40°) and the 8-px mask erosion are tuned for this approach geometry. Closer
  phases need smaller angles or `--matching exhaustive`.

## Other datasets

A new phase or target needs one `Dataset` entry in
[src/asteroid_colmap/config.py](src/asteroid_colmap/config.py): the archive URL, sub-directories,
body rotation model and ellipsoid, and camera key (or, for a SPICE-based mission such as Hera,
`source="spice"` with the observer, the metakernel and the bodies to mask). Ceres RC3 (`DWNCFC2_1B`) uses the same camera,
label keywords and directory layout. A different camera also needs a `FramingCamera` entry in
[camera.py](src/asteroid_colmap/camera.py). The `vesta-opnav` entry, the OPNAV_022 sequence used for
navigation, is an example of a dataset that only provides new images for `match`.

## Why COLMAP rather than NASA GIANT

[docs/ENGINE_EVALUATION.md](docs/ENGINE_EVALUATION.md) compares the two engines. In short, COLMAP
builds landmarks from images alone. GIANT's landmark navigation (SFN), and its template mode of
constraint matching, start from a shape model or DEM that this dataset does not yet have. GIANT is
the natural *consumer* of a catalog like this one, for relative OpNav, star-based attitude and camera
calibration. It is not the tool that builds the catalog.

## Tests

```bash
pytest -q        # 112 tests (the SPICE test is skipped), about 15 s, no network and no COLMAP needed
ASTEROID_COLMAP_HERA_KERNELS=hera/kernels pytest -q   # also the SPICE test, with the Hera kernels
```

The tests cover:

- PDS3 label parsing on a real RC3 label;
- quaternion and rotation conventions;
- the Vesta rotation model, checked against the label's sub-spacecraft point to 1e-3°;
- the camera projection round trip and pixel-frame conversions;
- COLMAP TXT model I/O;
- the label-pose seed model;
- the one-keypoint-per-pixel database clean-up and the one-observation-per-image rule;
- pair selection;
- landmark grading, equal-area cells and catalog comparison;
- masked NCC maps, sub-pixel peaks and the runner-up peak;
- the attitude fit with outliers, maplet save and load, and the maplet tangent planes;
- POSIT, RANSAC PnP and the six-parameter fit, including a covariance that matches the scatter of
  30 noisy trials and a NEES of position, attitude and both that is χ²-distributed against the
  true pose; the NEES bands, the RTN axes of a circular orbit, and the covariance columns;
- the pose measurement model: duplicate matches, the NCC noise table and the per-match σ, a
  per-match weighting that beats a uniform one, the attitude prior, and the map error (its
  second moment, block-diagonal, rotated into each pose) in the considered covariance and its
  NEES;
- the smoothed arc's χ²/dof and smoothing;
- least-squares matching (affine and radiometric recovery, rejections), the tangent-plane warps,
  and the refinement of a synthetic three-view scene;
- the Hera cameras, datasets, flips and transposes, masks of the other body, kernel selection and
  metakernels with long paths, PDS4 labels, image times and sequences, and (with the kernels) the
  SPICE geometry against the built-in rotation model;
- the figures: printed width, formats, and matplotlib settings left unchanged;
- downloads: gzip-encoded files, truncated files, and the User-Agent (local HTTP server).

## Credits

- **Data:** Dawn FC2 calibrated images, PDS Small Bodies Node
  (<https://sbnarchive.psi.edu/pds3/dawn/fc/>). Sierks et al. (2011), *The Dawn Framing Camera*,
  Space Sci. Rev. 163, 263–327.
- **Rotation model:** Archinal et al. (2018), IAU WGCCRE 2015.
- **Ellipsoid:** Russell et al. (2012), Science 336, 684.
- **Hera:** ESA SPICE Service, Hera kernels (<https://www.cosmos.esa.int/web/spice/spice-for-hera>):
  instrument kernel `hera_afc_v06.ti`, frames kernel `hera_v16.tf`, Didymos PCK
  `hera_didymos_v06.tpc`.
- **Least-squares matching:** Gruen (1985), *Adaptive least squares correlation*, S. Afr. J.
  Photogramm. Remote Sens. Cartogr. 14, 175–187.
- **COLMAP:** Schönberger & Frahm (2016), *Structure-from-Motion Revisited*, CVPR.
