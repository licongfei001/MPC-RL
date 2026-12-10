"""Box bevel geometry shared by the training and deployment terrains."""

import math

import numpy as np


def validate_boxes_angle(angle):
    if angle is not None and (not math.isfinite(angle) or not 0 < angle < 90):
        raise ValueError("--boxes-angle must be finite and between 0 and 90 degrees (exclusive)")
    return angle


def box_bevel_rings(cell, bounds, height, lowest, gradient, bottom):
    """Return counterclockwise rectangular rings from the bottom to the top of a box."""
    x0, x1, y0, y1 = cell
    xmin, xmax, ymin, ymax = bounds
    clearances = (x0 - xmin, xmax - x1, y0 - ymin, ymax - y1)
    max_run = max(clearances)
    if height - lowest < max_run * gradient:
        max_run = (height - lowest) / gradient

    def ring(run, z):
        left, right = max(xmin, x0 - run), min(xmax, x1 + run)
        near, far = max(ymin, y0 - run), min(ymax, y1 + run)
        return [(left, near, z), (right, near, z), (right, far, z), (left, far, z)]

    # Include each clipping boundary so the slope of the remaining faces is preserved.
    runs = {0., max_run, *(distance for distance in clearances if 0 < distance < max_run)}
    rings = [ring(max_run, bottom)]
    rings.extend(ring(run, height - run * gradient) for run in sorted(runs, reverse=True))
    return np.asarray(rings)
