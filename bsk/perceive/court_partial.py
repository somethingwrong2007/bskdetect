"""World-space scope metadata for full-court and half-court homographies.

A homography is a projective map for the whole plane, but its parameters are
only trustworthy where the observed court geometry constrains them.  The
helpers here keep that distinction explicit so a half-court fit is validated
against the visible half instead of being extrapolated to the opposite end.
"""

from __future__ import annotations

import cv2
import numpy as np

from bsk.court import Court, FIBA


FULL_COURT_SCOPE = "full_court"
HALF_COURT_SCOPES = ("half_court_A", "half_court_B")


def court_scope_roi(scope: str, court: Court = FIBA) -> np.ndarray:
    """Return the ordered world rectangle trusted by ``scope``."""
    hw = float(court.half_width)
    if scope == FULL_COURT_SCOPE:
        x0, x1 = -float(court.half_length), float(court.half_length)
    elif scope == "half_court_A":
        x0, x1 = 0.0, float(court.half_length)
    elif scope == "half_court_B":
        x0, x1 = -float(court.half_length), 0.0
    else:
        raise ValueError(f"未知球场标定作用域: {scope}")
    return np.asarray([[x0, -hw], [x1, -hw], [x1, hw], [x0, hw]], np.float64)


def point_in_scope(point, scope: str, court: Court = FIBA,
                   margin: float = 1e-6) -> bool:
    """Whether a world point belongs to the calibrated scope."""
    try:
        xy = np.asarray(point, dtype=np.float64).reshape(2)
    except (TypeError, ValueError):
        return False
    if not np.all(np.isfinite(xy)):
        return False
    roi = court_scope_roi(scope, court)
    return bool(np.all(xy >= roi.min(axis=0) - margin) and
                np.all(xy <= roi.max(axis=0) + margin))


def project_scope(H_world_to_pixel: np.ndarray, scope: str,
                  court: Court = FIBA) -> np.ndarray | None:
    """Project a scope rectangle, rejecting horizon/degenerate projections."""
    H = np.asarray(H_world_to_pixel, dtype=np.float64)
    if H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return None
    roi = court_scope_roi(scope, court)
    hom = np.hstack([roi, np.ones((len(roi), 1), dtype=np.float64)])
    projected = hom @ H.T
    if np.any(np.abs(projected[:, 2]) < 1e-9):
        return None
    xy = projected[:, :2] / projected[:, 2:3]
    return xy if np.all(np.isfinite(xy)) else None


def plausible_scoped_homography(H_world_to_pixel: np.ndarray, scope: str,
                                image_shape: tuple[int, int],
                                court: Court = FIBA) -> bool:
    """Validate only the world region that the observations can constrain.

    This is deliberately not a replacement for ``Calibration.is_plausible``:
    full-court publication still uses that stricter check.  A partial fit must
    form a non-degenerate, convex, image-intersecting rectangle over its own
    ROI and must not explode toward the horizon.
    """
    if scope not in HALF_COURT_SCOPES:
        return False
    h, w = int(image_shape[0]), int(image_shape[1])
    if h <= 0 or w <= 0:
        return False
    projected = project_scope(H_world_to_pixel, scope, court)
    if projected is None:
        return False
    if float(np.max(np.abs(projected))) > 20.0 * max(w, h):
        return False
    x, y = projected[:, 0], projected[:, 1]
    if x.max() < 0.0 or x.min() > w - 1.0 or y.max() < 0.0 or y.min() > h - 1.0:
        return False
    image_area = float(w * h)
    area = 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))
    if not (0.015 * image_area <= area <= 8.0 * image_area):
        return False
    if x.max() - x.min() < 0.12 * w or y.max() - y.min() < 0.05 * h:
        return False
    contour = projected.reshape(-1, 1, 2).astype(np.float32)
    poly_area = abs(float(cv2.contourArea(contour)))
    hull_area = abs(float(cv2.contourArea(cv2.convexHull(contour))))
    return bool(hull_area > 1.0 and poly_area >= 0.9 * hull_area)


def apply_calibration_scope(cal, scope: str):
    """Attach scope metadata without changing the shared Calibration schema."""
    court_scope_roi(scope)  # validate before mutating the object
    cal.scope = scope
    cal.world_roi = court_scope_roi(scope).tolist()
    return cal


def calibration_scope(cal) -> str:
    scope = str(getattr(cal, "scope", FULL_COURT_SCOPE))
    court_scope_roi(scope)
    return scope


def calibration_world_roi(cal, court: Court = FIBA) -> np.ndarray:
    """Return serialized ROI metadata, falling back to the full court."""
    raw = getattr(cal, "world_roi", None)
    if raw is not None:
        roi = np.asarray(raw, dtype=np.float64)
        if roi.shape == (4, 2) and np.all(np.isfinite(roi)):
            return roi
    return court_scope_roi(calibration_scope(cal), court)


def calibration_plausible(cal, image_width: int, image_height: int) -> bool:
    """Scope-aware plausibility shared by realtime and court-map gates."""
    scope = calibration_scope(cal)
    if scope == FULL_COURT_SCOPE:
        return bool(cal.is_plausible(image_width, image_height))
    H_inv = np.asarray(cal.H_inv, dtype=np.float64)
    return plausible_scoped_homography(H_inv, scope, (image_height, image_width))


__all__ = [
    "FULL_COURT_SCOPE", "HALF_COURT_SCOPES", "apply_calibration_scope",
    "calibration_plausible", "calibration_scope", "calibration_world_roi",
    "court_scope_roi", "plausible_scoped_homography", "point_in_scope",
    "project_scope",
]
