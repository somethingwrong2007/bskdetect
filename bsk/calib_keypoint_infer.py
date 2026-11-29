"""球场关键点模型推理与 RANSAC 单应拟合。"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from bsk import calibrate
from bsk.calib_keypoint import (HALF_KEYPOINT_NAMES, KEYPOINT_NAMES, decode_heatmaps,
                                world_half_keypoints, world_keypoints)
from bsk.calib_seg_net import CourtLineSegNet
from bsk.calib_seg_webgpu import line_primitives
from bsk.court import COURTS, project_court_polygon


class KeypointCalibrator:
    def __init__(self, weights: str | Path, court_model: str = "FIBA",
                 size: tuple[int, int] = (540, 960), device: str | None = None,
                 conf_thr: float = 0.5):
        self.size = size
        self.court = COURTS[court_model]
        checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
        state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
        self.court_mode = str(checkpoint.get("court_mode", "full")) if isinstance(checkpoint, dict) else "full"
        self.keypoint_names = tuple(checkpoint.get("keypoint_names", ())) if isinstance(checkpoint, dict) else ()
        if not self.keypoint_names:
            self.keypoint_names = HALF_KEYPOINT_NAMES if self.court_mode == "half" else KEYPOINT_NAMES
        self.world = (world_half_keypoints(self.court) if self.court_mode == "half"
                      else world_keypoints(self.court))
        self.conf_thr = conf_thr
        self.label = "keypoint"
        self.last_candidates = [("keypoint", 0.0)]
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = CourtLineSegNet(num_keypoints=len(self.keypoint_names), pretrained=False).to(self.device)
        self.model.load_state_dict(state)
        self.model.eval()
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        primitives, _ = line_primitives(self.court)
        points, classes = [], []
        for primitive in primitives:
            world = np.asarray(primitive["world_xy"], dtype=np.float64)
            if self.court_mode == "half":
                world = world[world[:, 0] >= -1e-6]
            index = np.linspace(0, len(world) - 1, min(len(world), 48)).astype(int)
            points.append(world[index])
            classes.append(np.full(len(index), primitive["class_id"], dtype=np.int64))
        self.line_world = np.concatenate(points)
        self.line_class = np.concatenate(classes)

    def calibrate(self, rgb: np.ndarray, prior=None, prior_trusted: bool = False):
        calibration, diag = self.predict(rgb, prior=prior)
        self.last_candidates = [("keypoint", float(diag.get("reproj_px", 0.0)))]
        return calibration

    @torch.no_grad()
    def _infer(self, rgb: np.ndarray):
        h, w = self.size
        image = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        image = (image - self.mean) / self.std
        tensor = torch.from_numpy(image.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        seg, heatmaps, _coords, vis_logits = self.model(tensor)
        seg_probs = torch.softmax(seg[0], dim=0).detach().cpu().numpy()
        pixel_model, _heat_visible, _heat_response = decode_heatmaps(heatmaps, threshold=-1e9)
        response = torch.sigmoid(vis_logits[0]).detach().cpu().numpy()
        src_h, src_w = rgb.shape[:2]
        scale = np.array([[src_w / w, 0.0, 0.0], [0.0, src_h / h, 0.0], [0.0, 0.0, 1.0]])
        pixel = (scale @ np.column_stack([pixel_model[0], np.ones(len(pixel_model[0]))]).T).T[:, :2]
        return seg_probs, pixel, response, src_w, src_h

    @torch.no_grad()
    def validate_prior(self, rgb: np.ndarray, prior) -> bool:
        if prior is None:
            return False
        seg_probs, pixel, response, src_w, src_h = self._infer(rgb)
        corners = np.asarray(prior[0], dtype=np.float32)
        if corners.shape != (4, 2) or not np.all(np.isfinite(corners)):
            return False
        hl, hw = self.court.half_length, self.court.half_width
        x0, x1 = (0.0, hl) if self.court_mode == "half" else (-hl, hl)
        world_corners = np.array([[x0, -hw], [x1, -hw], [x1, hw], [x0, hw]], np.float32)
        H_prior = cv2.getPerspectiveTransform(world_corners, corners)
        if H_prior is None or not np.all(np.isfinite(H_prior)):
            return False
        prior_poly = project_court_polygon(H_prior, self.court, self.court_mode)
        if prior_poly is None or not np.all(np.isfinite(prior_poly)):
            return False
        min_area = 0.05 if self.court_mode == "half" else 0.22
        if abs(cv2.contourArea(prior_poly.astype(np.float32))) < min_area * src_w * src_h:
            return False
        projected = (H_prior @ np.column_stack([self.world, np.ones(len(self.world))]).T).T
        projected = projected[:, :2] / projected[:, 2:3]
        use = response >= 0.30
        if int(use.sum()) < 3:
            use = np.zeros_like(response, dtype=bool)
            use[np.argsort(response)[-3:]] = True
        distance = np.linalg.norm(projected[use] - pixel[use], axis=1)
        tolerance = max(20.0, 0.03 * max(src_w, src_h))
        matches = distance <= tolerance
        h, w = self.size
        scale = np.array([[src_w / w, 0.0, 0.0], [0.0, src_h / h, 0.0], [0.0, 0.0, 1.0]])
        src = np.column_stack([self.line_world, np.ones(len(self.line_world))]) @ (np.linalg.inv(scale) @ H_prior).T
        uv = src[:, :2] / src[:, 2:3]
        inside = (src[:, 2] > 1e-9) & (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) \
            & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1)
        line_score = 0.0
        if int(inside.sum()) >= 30:
            xs = np.rint(uv[inside, 0]).astype(int)
            ys = np.rint(uv[inside, 1]).astype(int)
            line_score = float(seg_probs[self.line_class[inside], ys, xs].mean())
        valid = (int(matches.sum()) >= 3
                 and (float(np.median(distance)) if len(distance) else float("inf")) <= tolerance
                 and line_score >= 0.10)
        self.last_prior_validation = {"ok": valid, "matches": int(matches.sum()),
                                      "median_px": float(np.median(distance)) if len(distance) else None,
                                      "line_score": line_score}
        return valid

    @torch.no_grad()
    def predict(self, rgb: np.ndarray, prior: tuple[np.ndarray, str] | None = None):
        started = time.time()
        seg_probs, pixel, response, src_w, src_h = self._infer(rgb)
        h, w = self.size
        scale = np.array([[src_w / w, 0.0, 0.0], [0.0, src_h / h, 0.0], [0.0, 0.0, 1.0]])
        visible = response >= self.conf_thr

        def fit(use: np.ndarray):
            if int(use.sum()) < 4:
                return None
            try:
                H_inv, mask = cv2.findHomography(self.world[use], pixel[use], cv2.RANSAC, 8.0,
                                                 maxIters=5000, confidence=0.999)
            except cv2.error:
                return None
            if H_inv is None or mask is None or int(mask.sum()) < 4:
                return None
            inliers = mask.ravel().astype(bool)
            projected = (H_inv @ np.column_stack([self.world[use], np.ones(int(use.sum()))]).T).T
            projected = projected[:, :2] / projected[:, 2:3]
            all_error = np.linalg.norm(projected - pixel[use], axis=1)
            error = float(np.mean(all_error[inliers]))
            support_ratio = float(np.mean(all_error <= 8.0))
            support_median = float(np.median(all_error))
            return H_inv, mask, error, support_ratio, support_median

        def line_score(H_inv: np.ndarray) -> float:
            src = np.column_stack([self.line_world, np.ones(len(self.line_world))]) @ (np.linalg.inv(scale) @ H_inv).T
            uv = src[:, :2] / src[:, 2:3]
            inside = (src[:, 2] > 1e-9) & (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) \
                & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1)
            if int(inside.sum()) < 30:
                return 0.0
            xs = np.rint(uv[inside, 0]).astype(int)
            ys = np.rint(uv[inside, 1]).astype(int)
            return float(seg_probs[self.line_class[inside], ys, xs].mean())

        candidates = [visible]
        for threshold in (0.30, 0.15):
            candidate = response >= threshold
            if not any(np.array_equal(candidate, item) for item in candidates):
                candidates.append(candidate)
        order = np.argsort(response)[::-1]
        for k in (10, 12, 16):
            candidate = np.zeros_like(visible)
            candidate[order[:k]] = True
            if not any(np.array_equal(candidate, item) for item in candidates):
                candidates.append(candidate)
        def court_containment(H_inv: np.ndarray, use: np.ndarray) -> float:
            poly = project_court_polygon(H_inv, self.court, self.court_mode)
            if poly is None or not np.all(np.isfinite(poly)):
                return 0.0
            margin = 0.03 * max(src_w, src_h)
            contour = np.rint(poly).astype(np.float32)
            values = [cv2.pointPolygonTest(contour, (float(p[0]), float(p[1])), True) >= -margin
                      for p in pixel[use]]
            return float(np.mean(values)) if values else 0.0

        selected = None
        for candidate in candidates:
            result = fit(candidate)
            if result is None:
                continue
            H_inv, mask, error, support_ratio, support_median = result
            if support_ratio < 0.60 or support_median > 10.0:
                continue
            score = line_score(H_inv)
            strong_support = int(mask.sum()) >= 6 and support_ratio >= 0.80 and support_median <= 3.0
            min_line_score = 0.20 if self.court_mode == "half" else 0.25
            if score < min_line_score and not strong_support:
                continue
            check_use = visible if int(visible.sum()) >= 4 else candidate
            containment = court_containment(H_inv, check_use)
            if containment < 0.75:
                continue
            try:
                H = np.linalg.inv(H_inv)
            except np.linalg.LinAlgError:
                continue
            calibration = calibrate.Calibration(
                H=H.tolist(), H_inv=H_inv.tolist(), reproj_error_px=error,
                keypoints_used=int(mask.sum()), court_model=self.court.model,
                court_mode=self.court_mode, timestamp=time.time(),
            )
            if not calibration.is_plausible(src_w, src_h, max_area_ratio=4.0,
                                             min_area_ratio=0.05 if self.court_mode == "half" else 0.22):
                continue
            selected = calibration, mask, error, score, support_ratio, support_median, containment
            break
        if selected is None:
            return None, {"ok": False, "reason": "homography_failed", "visible": int(visible.sum()),
                          "response": response.tolist(), "ms": (time.time() - started) * 1000}
        calibration, mask, error, score, support_ratio, support_median, containment = selected
        calibration.source = "keypoint"
        return calibration, {
            "ok": True, "reason": "ok", "court_mode": self.court_mode,
            "keypoint_names": list(self.keypoint_names), "visible": int(visible.sum()),
            "inliers": int(mask.sum()), "reproj_px": error, "line_score": score,
            "support_ratio": support_ratio, "support_median_px": support_median,
            "court_containment": containment,
            "pixel": pixel.tolist(), "visible_mask": visible.tolist(), "response": response.tolist(),
            "ms": (time.time() - started) * 1000,
        }


__all__ = ["KeypointCalibrator"]
