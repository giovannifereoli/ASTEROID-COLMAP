"""Landmark catalogs of small bodies from framing-camera images with COLMAP.

Dawn FC images of Vesta come with their pose in the PDS3 labels; Hera AFC images of Didymos
and Dimorphos get it from the ESA SPICE kernels (:mod:`~asteroid_colmap.spice`,
:mod:`~asteroid_colmap.ingest`). Pipeline stages (each is also a CLI sub-command of
``asteroid-colmap``):

1. :mod:`~asteroid_colmap.download`   - fetch calibrated FITS + PDS3 labels from the PDS SBN archive
   (Dawn), or :mod:`~asteroid_colmap.ingest` - local PDS4/FITS images + SPICE geometry (Hera)
2. :mod:`~asteroid_colmap.preprocess` - image -> 8-bit PNG, body masks, image-orientation check
3. :mod:`~asteroid_colmap.reconstruct` - COLMAP feature extraction, matching and mapping, then
   sub-pixel refinement of the tracks by least-squares matching (:mod:`~asteroid_colmap.refine`)
4. :mod:`~asteroid_colmap.georef` / :mod:`~asteroid_colmap.catalog` - tie the SfM model to the
   body-fixed frame and write the landmark catalog
5. :mod:`~asteroid_colmap.plots`      - figures
6. :mod:`~asteroid_colmap.ncc`        - find the catalog landmarks in new images by normalised
   cross-correlation and correct their poses (``templates`` and ``match``)
7. :mod:`~asteroid_colmap.pose`       - relative position and attitude of the camera from the
   matches, and a smoothed arc per sequence (``pose``)
"""

__version__ = "0.1.0"
