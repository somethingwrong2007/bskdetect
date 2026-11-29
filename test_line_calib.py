from __future__ import annotations

import cv2
import numpy as np

from bsk.calib_keypoint_infer import KeypointCalibrator

from bsk.calibrate import Calibration
from bsk.calib_keypoint import HALF_KEYPOINT_NAMES, KEYPOINT_NAMES, world_half_keypoints
from bsk.court import COURTS, all_court_keypoints, project_court_polygon
from bsk.dev.keypoint_calib_gate import _half_error, _half_gt
from bsk.perceive.court_map import _inside_world
from bsk.render import draw_court_lines
from bsk.line_calib import (
    CL_BOUNDARY,
    CL_CENTER_CIRCLE,
    CL_CENTER_LINE,
    CL_PAINT,
    CL_THREE_POINT,
    LineCalibrator,
    CalibrationTracker,
    _project,
    court_line_samples,
)


def test_templates_match_webgpu_geometry() -> None:
    for court in (COURTS["FIBA"], COURTS["NBA"]):
        samples = court_line_samples(court, step=0.25)
        boundary = samples[CL_BOUNDARY]
        assert np.isclose(np.max(np.abs(boundary[:, 0])), court.half_length + court.line_half)
        assert np.isclose(np.max(np.abs(boundary[:, 1])), court.half_width + court.line_half)

        center_line = samples[CL_CENTER_LINE]
        assert np.isclose(np.max(np.abs(center_line[:, 1])),
                          court.half_width + court.line_half + court.center_line_extension)

        circle = samples[CL_CENTER_CIRCLE]
        assert np.allclose(np.linalg.norm(circle, axis=1), court.center_circle_center_radius)

        paint = samples[CL_PAINT]
        assert np.isclose(np.max(np.abs(paint[:, 1])),
                          court.paint_width / 2 + court.line_half)

        three = samples[CL_THREE_POINT]
        for side, sign in (("A", 1), ("B", -1)):
            rim_x, _ = court.rim_pos(side)
            expected = np.array([rim_x - sign * court.three_pt_center_radius, 0.0])
            assert np.min(np.linalg.norm(three - expected, axis=1)) < 0.3


def test_paint_initializer_recovers_lane() -> None:
    court = COURTS["FIBA"]
    shape = (540, 960)
    quad = np.array([[120, 430], [840, 430], [760, 80], [220, 80]], np.float32)
    world_rect = np.array([[-court.half_length, -court.half_width],
                           [court.half_length, -court.half_width],
                           [court.half_length, court.half_width],
                           [-court.half_length, court.half_width]], np.float32)
    homography = cv2.getPerspectiveTransform(world_rect, quad)
    pred = np.zeros(shape, np.uint8)
    baseline = court.half_length
    free_throw = baseline - court.free_throw_center_dist
    lane_half = court.paint_width / 2 + court.line_half
    segments = [
        ((baseline, -lane_half), (free_throw, -lane_half)),
        ((baseline, lane_half), (free_throw, lane_half)),
        ((free_throw, -lane_half), (free_throw, lane_half)),
        ((baseline, -court.half_width), (baseline, court.half_width)),
    ]
    for index, (start, end) in enumerate(segments):
        points, _ = _project(homography, np.array([start, end], np.float64))
        class_id = CL_PAINT if index < 3 else CL_BOUNDARY
        cv2.line(pred, tuple(np.round(points[0]).astype(int)),
                 tuple(np.round(points[1]).astype(int)), class_id, 3)

    calibrator = LineCalibrator(court=court, size=shape, weights=None, device="cpu")
    candidates = calibrator._init_from_paint(pred, court, shape)
    lane = np.array([[baseline, -lane_half], [baseline, lane_half],
                     [free_throw, lane_half], [free_throw, -lane_half]], np.float64)
    target, _ = _project(homography, lane)
    errors = [float(np.max(np.linalg.norm(_project(candidate, lane)[0] - target, axis=1)))
              for candidate, _source in candidates]
    assert errors and min(errors) < 3.0


def test_half_court_polygon_and_calibration_roundtrip(tmp_path) -> None:
    court = COURTS["NBA"]
    world = np.array([[0, -court.half_width], [court.half_length, -court.half_width],
                      [court.half_length, court.half_width], [0, court.half_width]], np.float32)
    pixel = np.array([[120, 450], [850, 450], [760, 80], [210, 80]], np.float32)
    H_inv = cv2.getPerspectiveTransform(world, pixel)
    assert np.allclose(project_court_polygon(H_inv, court, "half"), pixel, atol=1e-3)
    full_poly = project_court_polygon(H_inv, court, "full")
    assert full_poly[:, 0].min() < 0
    assert np.allclose(full_poly[:, 0].max(), 850, atol=1e-3)

    calibration = Calibration(H=np.linalg.inv(H_inv).tolist(), H_inv=H_inv.tolist(),
                              reproj_error_px=1.0, keypoints_used=6, court_model="NBA",
                              timestamp=1.0, court_mode="half")
    path = tmp_path / "homography.json"
    calibration.save(path)
    assert Calibration.load(path).court_mode == "half"
    assert calibration.is_plausible(960, 540, max_area_ratio=4.0, min_area_ratio=0.05)

    class DummyCalibrator:
        label = "dummy"
        last_candidates = [("keypoint", 0.0)]

    tracker = CalibrationTracker(DummyCalibrator(), async_fit=False)
    tracker._apply(calibration, (540, 960), 2.0)
    assert tracker._calib is not None
    assert tracker._calib.court_mode == "half"
    assert np.allclose(tracker._project_corners(tracker._calib), pixel, atol=1e-3)


def test_half_court_render_does_not_extrapolate_other_half() -> None:
    court = COURTS["NBA"]
    world = np.array([[0, -court.half_width], [court.half_length, -court.half_width],
                      [court.half_length, court.half_width], [0, court.half_width]], np.float32)
    pixel = np.array([[150, 450], [850, 450], [760, 80], [220, 80]], np.float32)
    H_inv = cv2.getPerspectiveTransform(world, pixel)
    image = np.zeros((540, 960, 3), np.uint8)
    draw_court_lines(image, H_inv, court, court_mode="half")
    assert not image[:, :100].any()
    assert image[200:400, 500:900].any()


def test_half_b_view_normalizes_to_local_world() -> None:
    court = COURTS["NBA"]
    size = (540, 960)
    visibility = {kp.name: kp.pos[0] <= 0 or kp.name.startswith("mid_")
                  for kp in all_court_keypoints(court)}
    record = {"court_model": "NBA", "image_size": list(size),
              "H_world_to_px": [[50, 0, 450], [0, 50, 250], [0, 0, 1]],
              "keypoints": [{"name": name, "visible": visibility.get(name, False)}
                            for name in KEYPOINT_NAMES]}
    side, points, visible, H = _half_gt(record, size)
    assert side == "B"
    projected = cv2.perspectiveTransform(world_half_keypoints(court).reshape(-1, 1, 2), H)[:, 0]
    assert np.allclose(points, projected, atol=1e-3)
    assert visible.shape == (len(HALF_KEYPOINT_NAMES),)
    assert visible[:9].all()
    calibration = Calibration(H=np.linalg.inv(H).tolist(), H_inv=H.tolist(),
                              reproj_error_px=0.0, keypoints_used=9, court_model="NBA",
                              timestamp=1.0, court_mode="half")
    error = _half_error(record, calibration, size, court)
    assert error["sym_rmse_m"] < 1e-6
    assert _inside_world(12.0, 0.0, court, 0.5, "half")
    assert not _inside_world(-5.0, 0.0, court, 0.5, "half")
    assert _inside_world(-5.0, 0.0, court, 0.5, "full")


def test_half_prior_validation_uses_local_corners() -> None:
    from types import SimpleNamespace

    size = (540, 960)
    court = COURTS["NBA"]
    world = np.array([[0, -court.half_width], [court.half_length, -court.half_width],
                      [court.half_length, court.half_width], [0, court.half_width]], np.float32)
    pixel = np.array([[120, 450], [850, 450], [760, 80], [210, 80]], np.float32)
    H_inv = cv2.getPerspectiveTransform(world, pixel)
    keypoints = cv2.perspectiveTransform(world_half_keypoints(court).reshape(-1, 1, 2), H_inv)[:, 0]
    fake = SimpleNamespace(court=court, court_mode="half", world=world_half_keypoints(court),
                           size=size, line_world=np.column_stack([np.linspace(0, 14, 40), np.zeros(40)]),
                           line_class=np.ones(40, np.int64))
    fake._infer = lambda _rgb: (np.ones((6, 540, 960), np.float32), keypoints,
                                np.ones(len(HALF_KEYPOINT_NAMES), np.float32), 960, 540)
    assert KeypointCalibrator.validate_prior(fake, np.zeros((540, 960, 3), np.uint8),
                                             (pixel, "NBA"))
    assert not KeypointCalibrator.validate_prior(fake, np.zeros((540, 960, 3), np.uint8),
                                                 (pixel + 100, "NBA"))


