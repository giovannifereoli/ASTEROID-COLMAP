"""Dataset and target-body presets.

Two kinds of image source are supported:

* ``"pds3"``: Dawn FC calibrated FITS with detached PDS3 labels that carry the pose
  (:mod:`~asteroid_colmap.download`, :mod:`~asteroid_colmap.metadata`). Adding another Dawn
  phase (e.g. Vesta Survey, or Ceres RC3 from DWNCFC2_1B) only needs a new :class:`Dataset`
  entry: the archive layout, label keywords and camera are the same.
* ``"spice"``: images whose labels give only the time and the camera, e.g. Hera AFC PDS4
  products; the pose comes from SPICE kernels (:mod:`~asteroid_colmap.ingest`).

The pipeline's length scales (outlier heights, landmark spacing, maplet neighbourhoods,
matching priors) depend on the size of the body; :class:`Tuning` holds them per dataset.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Body:
    """IAU-style rotation model and reference ellipsoid of a target body.

    The pole is fixed at ``(pole_ra_deg, pole_dec_deg)`` in J2000 and the prime meridian
    angle is ``W = w0_deg + w_rate_deg_per_day * d``, with ``d`` the TDB days since J2000
    (no precession or nutation terms).

    Attributes
    ----------
    name : str
        Body name.
    pole_ra_deg, pole_dec_deg : float
        Right ascension and declination of the north pole, J2000 (deg).
    w0_deg : float
        Prime meridian angle at J2000 (deg).
    w_rate_deg_per_day : float
        Rotation rate of the prime meridian (deg/day).
    radii_km : tuple of float
        Reference ellipsoid semi-axes ``(a, b, c)`` (km).
    frame_name : str
        Description of the body-fixed frame and its longitude convention.
    naif_name : str, optional
        SPICE name of the body, e.g. ``"DIDYMOS"``.
    spice_frame : str, optional
        SPICE body-fixed frame, e.g. ``"DIDYMOS_FIXED"``.
    rotation_is_approximate : bool
        True when the rotation model above is only a placeholder and the orientation must
        come from SPICE (the ``bf_q*`` metadata columns), as for Dimorphos, whose frame is
        defined dynamically from its orbit.
    """

    name: str
    pole_ra_deg: float
    pole_dec_deg: float
    w0_deg: float
    w_rate_deg_per_day: float
    radii_km: tuple[float, float, float]
    frame_name: str
    naif_name: str | None = None
    spice_frame: str | None = None
    rotation_is_approximate: bool = False

    @property
    def mean_radius_km(self) -> float:
        """Mean of the three ellipsoid semi-axes (km)."""
        return float(sum(self.radii_km) / 3.0)


# IAU WGCCRE 2015 (Archinal et al. 2018) model, which defines the "Claudia double-prime"
# frame used by the Dawn FC PDS labels.  Checked against the labels: with W0 = 285.39 the
# label SC_TARGET_POSITION_VECTOR (J2000) rotates onto SUB_SPACECRAFT_LATITUDE/LONGITUDE to
# < 0.001 deg.  (The older dawn_vesta_v04.tpc "Claudia" W0 = 75.39 is off by 210 deg.)
# Ellipsoid: Russell et al. (2012), Science 336, 684.
VESTA = Body(
    name="Vesta",
    pole_ra_deg=309.031,
    pole_dec_deg=42.235,
    w0_deg=285.39,
    w_rate_deg_per_day=1617.3329428,
    radii_km=(286.3, 278.6, 223.2),
    frame_name="Claudia double-prime (IAU 2015), planetocentric, east-positive longitude",
    naif_name="VESTA",
)

# Hera PCK hera_didymos_v06.tpc (ESA SPICE Service): DIDYMOS_FIXED is a PCK frame with a
# constant pole and a 2.2600 h rotation. Checked against SPICE pxform('J2000',
# 'DIDYMOS_FIXED') to 0.2 arcsec (the periodic TDB - TT term this package ignores).
DIDYMOS = Body(
    name="Didymos",
    pole_ra_deg=60.936309840897856,
    pole_dec_deg=-71.674565992873852,
    w0_deg=0.0,
    w_rate_deg_per_day=3823.0088495575224,
    radii_km=(0.40950, 0.40050, 0.30350),
    frame_name="DIDYMOS_FIXED (Hera PCK hera_didymos_v06), planetocentric, east-positive longitude",
    naif_name="DIDYMOS",
    spice_frame="DIDYMOS_FIXED",
)

# DIMORPHOS_FIXED (Hera FK hera_v16.tf) is a two-vector frame: +X towards Didymos, +Y along
# the orbital velocity relative to Didymos. Only SPICE gives it; the pole and rate below
# (Didymos' pole, the 11.367 h post-impact orbit period, Thomas et al. 2023) are placeholders
# so that the presets stay complete, and are never used when metadata come from SPICE.
DIMORPHOS = Body(
    name="Dimorphos",
    pole_ra_deg=60.936309840897856,
    pole_dec_deg=-71.674565992873852,
    w0_deg=0.0,
    w_rate_deg_per_day=360.0 / (11.367 / 24.0),
    radii_km=(0.08950, 0.08450, 0.05750),
    frame_name="DIMORPHOS_FIXED (Hera FK: +X to Didymos, +Y along the orbital velocity)",
    naif_name="DIMORPHOS",
    spice_frame="DIMORPHOS_FIXED",
    rotation_is_approximate=True,
)


@dataclass(frozen=True)
class Tuning:
    """Length scales of the pipeline for one dataset (km); ``None`` means derived.

    The derived values scale with the body or the image resolution, so that a kilometre-sized
    asteroid gets the same behaviour as Vesta: ``R`` is the mean body radius, ``s`` the median
    landmark ground sample distance (GSD) and ``rho`` the median camera range.

    Attributes
    ----------
    max_height_km : float, optional
        Catalog outliers: largest height above the ellipsoid (derived: ``0.25 R``).
    curated_spacing_km : float, optional
        Cell size of the curated landmark subset (derived: ``20 s``).
    georef_floor_km : float, optional
        Smallest rejection threshold of the camera-centre similarity fit
        (derived: ``2e-4 rho``).
    normal_radius_km : float, optional
        Maplets: neighbourhood of the local plane fit (derived: ``24 s``).
    height_bandwidth_km : float, optional
        Maplets: Gaussian kernel of the height grid (derived: ``4 s``).
    height_floor_km : float, optional
        Maplets: smallest height-outlier threshold (derived: ``2 s``).
    position_sigma_km : float, optional
        Matching: prior 1-sigma of the label position, when it is fitted
        (derived: ``2.5e-3 rho``).
    occlusion_margin_km : float, optional
        Matching: depth margin of the ellipsoid occlusion test (derived: ``0.1 R``).
    """
    max_height_km: float | None = None
    curated_spacing_km: float | None = None
    georef_floor_km: float | None = None
    normal_radius_km: float | None = None
    height_bandwidth_km: float | None = None
    height_floor_km: float | None = None
    position_sigma_km: float | None = None
    occlusion_margin_km: float | None = None


# The values every Vesta result in examples/ was made with.
VESTA_TUNING = Tuning(max_height_km=60.0, curated_spacing_km=10.0, georef_floor_km=1.0,
                      normal_radius_km=12.0, height_bandwidth_km=2.0, height_floor_km=1.0,
                      position_sigma_km=10.0, occlusion_margin_km=25.0)


@dataclass(frozen=True)
class Dataset:
    """A downloadable image set: archive location, target body and camera.

    Attributes
    ----------
    key : str
        Identifier used on the command line (``--dataset``).
    description : str
        One-line description.
    base_url : str
        Archive URL of the directory that holds ``subdirs``; ends with ``/``.
    subdirs : tuple of str
        Sub-directories (observation sequences) to list and download.
    body : Body
        Target body.
    camera : str
        Key in :data:`asteroid_colmap.camera.CAMERAS`.
    default_filters : tuple of int
        FC filter numbers downloaded when none are requested.
    source : str
        ``"pds3"`` (download, poses from the labels) or ``"spice"`` (local images, poses
        from SPICE kernels; see :mod:`~asteroid_colmap.ingest`).
    tuning : Tuning
        Length scales (:class:`Tuning`).
    mask_component : str
        Which bright connected component is the target: ``"largest"``, or ``"predicted"``
        (the one that overlaps the ellipsoid predicted from the pose most), for a target that
        can share the frame with a larger body (Dimorphos next to Didymos).
    flips : tuple of str
        Image orientations the orientation check tries
        (:data:`~asteroid_colmap.preprocess.FLIPS` or :data:`~asteroid_colmap.preprocess.ALL_FLIPS`).
    observer : str, optional
        SPICE name of the spacecraft (``"spice"`` datasets).
    exclude_bodies : tuple of str
        SPICE names of other bodies to mask out of the feature masks (e.g. Dimorphos when
        mapping Didymos), so that no keypoint lands on a body that moves differently.
    kernels_url : str, optional
        Directory of the mission's SPICE kernels (``kernels/``), for
        :func:`~asteroid_colmap.spice.download_kernels`.
    metakernel : str, optional
        Metakernel in ``kernels_url/mk/`` that lists the kernels to fetch.
    """
    key: str
    description: str
    base_url: str
    subdirs: tuple[str, ...]
    body: Body
    camera: str = "dawn_fc2_f1"
    default_filters: tuple[int, ...] = (1,)
    source: str = "pds3"
    tuning: Tuning = field(default_factory=Tuning)
    mask_component: str = "largest"
    flips: tuple[str, ...] = ("none", "ud", "lr", "rot180")
    observer: str | None = None
    exclude_bodies: tuple[str, ...] = ()
    kernels_url: str | None = None
    metakernel: str | None = None


_VESTA_FC2_1B = "https://sbnarchive.psi.edu/pds3/dawn/fc/DWNVFC2_1B/DATA/FITS/"
_HERA_KERNELS = "https://spiftp.esac.esa.int/data/SPICE/HERA/kernels/"
_ALL_FLIPS = ("none", "ud", "lr", "rot180", "transpose", "rot90", "rot270", "transverse")

DATASETS: dict[str, Dataset] = {
    "vesta-rc3": Dataset(
        key="vesta-rc3",
        description=(
            "Dawn FC2 calibrated images, Vesta approach, Rotational Characterization 3 "
            "(RC3 + RC3B), 2011-07-24/25, ~5200 km altitude, ~0.49 km/px"
        ),
        base_url=_VESTA_FC2_1B + "2011123_APPROACH/",
        subdirs=("2011205_RC3", "2011205_RC3B"),
        body=VESTA,
        tuning=VESTA_TUNING,
    ),
    "vesta-opnav": Dataset(
        key="vesta-opnav",
        description=(
            "Dawn FC2 calibrated images, Vesta approach, optical-navigation sequence OPNAV_022, "
            "2011-07-31, ~4000 km range, ~0.35 km/px (new images for NCC matching)"
        ),
        base_url=_VESTA_FC2_1B + "2011123_APPROACH/",
        subdirs=("2011212_OPNAV_022",),
        body=VESTA,
        tuning=VESTA_TUNING,
    ),
    # ESA Hera, Asteroid Framing Camera: images are local files (PDS4 or FITS), poses from
    # the ESA SPICE kernels. AFC-1 by default; pass --camera hera_afc2 for AFC-2 images.
    "hera-didymos": Dataset(
        key="hera-didymos",
        description=(
            "Hera AFC images of Didymos (local PDS4/FITS files), poses from the ESA SPICE "
            "kernels; Dimorphos is masked out of the features"
        ),
        base_url="",
        subdirs=(),
        body=DIDYMOS,
        camera="hera_afc1",
        default_filters=(),
        source="spice",
        flips=_ALL_FLIPS,
        observer="HERA",
        exclude_bodies=("DIMORPHOS",),
        kernels_url=_HERA_KERNELS,
        metakernel="hera_ops.tm",
    ),
    "hera-dimorphos": Dataset(
        key="hera-dimorphos",
        description=(
            "Hera AFC images of Dimorphos (local PDS4/FITS files), poses from the ESA SPICE "
            "kernels; the target is the bright component predicted from the pose"
        ),
        base_url="",
        subdirs=(),
        body=DIMORPHOS,
        camera="hera_afc1",
        default_filters=(),
        source="spice",
        mask_component="predicted",
        flips=_ALL_FLIPS,
        observer="HERA",
        exclude_bodies=("DIDYMOS",),
        kernels_url=_HERA_KERNELS,
        metakernel="hera_ops.tm",
    ),
}


def get_dataset(key: str) -> Dataset:
    """Look up a dataset preset.

    Parameters
    ----------
    key : str
        Key in :data:`DATASETS`, e.g. ``"vesta-rc3"``.

    Returns
    -------
    Dataset

    Raises
    ------
    KeyError
        If ``key`` is unknown; the message lists the available keys.
    """
    try:
        return DATASETS[key]
    except KeyError:
        raise KeyError(f"unknown dataset {key!r}; available: {', '.join(DATASETS)}") from None
