"""Roboflow RF-DETR Keypoint 球场模型与鲁棒单应适配。"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from bsk import calibrate
from bsk.calib_keypoint import (RFDETR_KEYPOINT_NAMES, RFDETR_RELIABLE_NAMES,
                                world_rfdetr_keypoints)
from bsk.court import COURTS, project_court_polygon


class RFDETRCourtKeypointCalibrator:
    def __init__(self, weights: str | Path, court_model: str = "NBA",
                 device: str | None = None, conf_thr: float = 0.5):
        from rfdetr import RFDETRKeypointPreview

        self.court = COURTS[court_model]
        self.size = (576, 576)
        self.world = world_rfdetr_keypoints(self.court)
        self.conf_thr = conf_thr
        self.label = "rfdetr_keypoint"
        self.last_candidates = [("rfdetr_keypoint", 0.0)]
        self.model = RFDETRKeypointPreview.from_checkpoint(
            weights, num_classes=2, num_keypoints_per_class=[0, 33], device=device or "cuda",
        )

    def _predict_points(self, rgb: np.ndarray):
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        result = self.model.predict(bgr, threshold=0.5).with_nms()
        if len(result) == 0:
            return None, None
        indices = [i for i, class_id in enumerate(result.class_id) if int(class_id) == 1]
        if not indices:
            return None, None
        index = max(indices, key=lambda i: float(np.mean(result.keypoint_confidence[i])))
        name_index = {name: i for i, name in enumerate(RFDETR_KEYPOINT_NAMES)}
        selected = [name_index[name] for name in RFDETR_RELIABLE_NAMES]
        return (result.xy[index, selected].astype(np.float64),
                result.keypoint_confidence[index, selected].astype(np.float64))

    @staticmethod
    def _fit(world: np.ndarray, pixel: np.ndarray, response: np.ndarray, conf_thr: float):
        candidates = [response >= conf_thr]
        order = np.argsort(response)[::-1]
        for count in ():
            candidate = np.zeros_like(response, dtype=bool)
            candidate[order[:count]] = True
            candidates.append(candidate)
        for use in candidates:
            if int(use.sum()) < 4:
                continue
            try:
                H, mask = cv2.findHomography(world[use], pixel[use], cv2.RANSAC, 8.0,
                                             maxIters=5000, confidence=0.999)
            except cv2.error:
                continue
            if H is None or mask is None or int(mask.sum()) < 4:
                continue
            projected = (H @ np.column_stack([world[use], np.ones(int(use.sum()))]).T).T
            projected = projected[:, :2] / projected[:, 2:3]
            error = np.linalg.norm(projected - pixel[use], axis=1)
            inliers = mask.ravel().astype(bool)
            support = float(np.mean(error <= 8.0))
            median = float(np.median(error))
            if support < 0.60 or median > 10.0:
                continue
            yield H, use, inliers, float(np.mean(error[inliers])), support, median

    def calibrate(self, rgb: np.ndarray, prior=None, prior_trusted: bool = False):
        calibration, diag = self.predict(rgb)
        self.last_candidates = [("rfdetr_keypoint", float(diag.get("reproj_px", 0.0)))]
        return calibration

    def predict(self, rgb: np.ndarray):
        started = time.time()
        pixel, response = self._predict_points(rgb)
        if pixel is None or response is None:
            return None, {"ok": False, "reason": "no_court_detection",
                          "ms": (time.time() - started) * 1000}
        selected = None
        for H, use, inliers, error, support, median in self._fit(
                self.world, pixel, response, self.conf_thr):
            inlier_world = self.world[use][inliers]
            full_poly = project_court_polygon(H, self.court, "full")
            full_area = (abs(cv2.contourArea(full_poly.astype(np.float32)))
                         if full_poly is not None and np.all(np.isfinite(full_poly)) else 0.0)
            one_side = bool(np.all(inlier_world[:, 0] >= -0.5) or np.all(inlier_world[:, 0] <= 0.5))
            half = bool(full_area < 0.45 * rgb.shape[0] * rgb.shape[1] or one_side)
            court_mode = "half" if half else "full"
            H_local = H.copy()
            if half and np.mean(inlier_world[:, 0]) < 0:
                H_local = H @ np.diag([-1.0, 1.0, 1.0])
            poly = project_court_polygon(H_local, self.court, court_mode)
            if poly is None or not np.all(np.isfinite(poly)):
                continue
            margin = 0.03 * max(rgb.shape[:2])
            containment = float(np.mean([
                cv2.pointPolygonTest(np.rint(poly).astype(np.float32),
                                     (float(point[0]), float(point[1])), True) >= -margin
                for point in pixel[use]
            ]))
            calibration = calibrate.Calibration(
                H=np.linalg.inv(H_local).tolist(), H_inv=H_local.tolist(),
                reproj_error_px=error, keypoints_used=int(inliers.sum()),
                court_model=self.court.model, court_mode=court_mode, timestamp=time.time(),
            )
            if not calibration.is_plausible(
                    rgb.shape[1], rgb.shape[0],
                    max_area_ratio=4.0 if half else 6.0,
                    min_area_ratio=0.05 if half else 0.22):
                continue
            calibration.source = "rfdetr_keypoint"
            selected = calibration, use, inliers, support, median, containment
            break
        if selected is None:
            return None, {"ok": False, "reason": "homography_failed",
                          "visible": int((response >= self.conf_thr).sum()),
                          "response": response.tolist(), "ms": (time.time() - started) * 1000}
        calibration, use, inliers, support, median, containment = selected
        return calibration, {
            "ok": True, "reason": "ok", "court_mode": calibration.court_mode,
            "visible": int((response >= self.conf_thr).sum()),
            "inliers": int(inliers.sum()), "reproj_px": calibration.reproj_error_px,
            "support_ratio": support, "support_median_px": median,
            "court_containment": containment, "pixel": pixel.tolist(),
            "visible_mask": (response >= self.conf_thr).tolist(), "response": response.tolist(),
            "keypoint_names": list(RFDETR_RELIABLE_NAMES),
            "ms": (time.time() - started) * 1000,
        }

    def validate_prior(self, rgb: np.ndarray, prior) -> bool:
        pixel, response = self._predict_points(rgb)
        if pixel is None or response is None or prior is None:
            return False
        corners = np.asarray(prior[0], dtype=np.float32)
        if corners.shape != (4, 2) or not np.all(np.isfinite(corners)):
            return False
        hl, hw = self.court.half_length, self.court.half_width
        rectangles = (
            np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]], np.float32),
            np.array([[0, -hw], [hl, -hw], [hl, hw], [0, hw]], np.float32),
        )
        use = response >= max(0.30, self.conf_thr)
        if int(use.sum()) < 3:
            return False
        best = None
        for world in rectangles:
            H = cv2.getPerspectiveTransform(world, corners)
            if H is None or not np.all(np.isfinite(H)):
                continue
            projected = (H @ np.column_stack([self.world, np.ones(len(self.world))]).T).T
            projected = projected[:, :2] / projected[:, 2:3]
            distance = np.linalg.norm(projected[use] - pixel[use], axis=1)
            median = float(np.median(distance))
            if best is None or median < best[0]:
                best = median, distance
        if best is None:
            return False
        median, distance = best
        valid = int((distance <= max(20.0, 0.03 * max(rgb.shape[:2]))).sum()) >= 3
        self.last_prior_validation = {"ok": valid, "matches": int((distance <= 20.0).sum()),
                                      "median_px": median}
        return valid


__all__ = ["RFDETRCourtKeypointCalibrator"]
