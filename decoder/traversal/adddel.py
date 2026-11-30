"""Encoding of the addition / deletion map, shared by computation and Anatomist palette.

Anatomist cannot stack several renderings, so one volume encodes three layers:
    [0,   100)  reconstruction at the start (scaled probability)
    [100, 200)  deletion  (present at the start, absent at the end)
    [200, 300)  addition  (absent at the start, present at the end)

The start is the end of the traversal the subject was sampled at (lowest quantile for
subjects sampled at q < 0.5, highest quantile for q >= 0.5), the end is the opposite one.
"""

import numpy as np

RECON_MAX = 100.
DEL_OFFSET = 100.
ADD_OFFSET = 200.
VMAX = 300.
EPS = 1e-1


def add_del_map(recon_low, recon_high, threshold_add=0.15, threshold_del=0.15):
    """Encode the changes from ``recon_low`` (start) to ``recon_high`` (end) in a single volume."""
    base = np.minimum(RECON_MAX - EPS, RECON_MAX * recon_low)
    # high intensity for strong addition, still some intensity for small addition
    addition = recon_high * (recon_high > recon_low + threshold_add)
    # intensity proportional to the deletion strength
    deletion = (recon_low - recon_high) * (recon_high < recon_low - threshold_del)
    addition = np.minimum(RECON_MAX - EPS, RECON_MAX * addition)
    deletion = np.minimum(RECON_MAX - EPS, RECON_MAX * deletion)
    combined = base.astype(np.float32)
    combined[deletion > 0] = DEL_OFFSET + deletion[deletion > 0]
    combined[addition > 0] = ADD_OFFSET + addition[addition > 0]
    return combined
