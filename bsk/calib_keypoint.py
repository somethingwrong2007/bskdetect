"""球场关键点回归数据契约与解码。

关键点由精确 H_world_to_px 投影生成，并用 finalize 的可见性结果监督，
避免让模型学习被替补席/人物遮挡的伪标签。
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from bsk.court import Court

KEYPOINT_NAMES = (
    "A_baseline_left", "A_baseline_right", "B_baseline_right", "B_baseline_left",
    "mid_left", "mid_right",
    "A_corner_left", "A_corner_right", "B_corner_right", "B_corner_left",
    "A_ft_left", "A_ft_right", "B_ft_right", "B_ft_left",
    "A_rim", "B_rim",
)
HALF_KEYPOINT_NAMES = (
    "baseline_left", "baseline_right", "corner_left", "corner_right",
    "ft_left", "ft_right", "rim", "mid_left", "mid_right",
    "ft_circle_left", "ft_circle_right", "arc_apex", "arc_left", "arc_right",
    "backboard_left", "backboard_right",
)
RFDETR_KEYPOINT_NAMES = (
    "01", "02", "04", "05", "07", "08", "09", "10", "11", "12", "13", "14",
    "15", "16", "17", "19", "21", "23", "25", "26", "27", "28", "29", "30",
    "31", "32", "33", "34", "35", "37", "38", "40", "41",
)
RFDETR_RELIABLE_NAMES = (
    "01", "02", "04", "05", "07", "08", "09", "10", "11", "12", "13", "14",
    "15", "16", "17",
)
RFDETR_WORLD_NBA = np.array([
    [-14.304, -7.601], [-14.261, -6.604], [-14.200, -2.092], [-14.190, 3.031],
    [-14.269, 7.640], [-14.300, 8.719], [-9.642, 0.235], [0.566, -6.593],
    [0.814, 7.023], [5.354, -2.273], [5.383, 0.074], [5.420, 2.584],
    [14.329, -7.610], [15.110, -0.003], [14.304, 7.609],
], dtype=np.float64)
_HALF_SOURCE_NAMES = {
    "A": ("A_baseline_left", "A_baseline_right", "A_corner_left", "A_corner_right",
          "A_ft_left", "A_ft_right", "A_rim", "mid_left", "mid_right"),
    "B": ("B_baseline_left", "B_baseline_right", "B_corner_left", "B_corner_right",
          "B_ft_left", "B_ft_right", "B_rim", "mid_left", "mid_right"),
}


def world_rfdetr_keypoints(court: Court) -> np.ndarray:
    scale = np.array([court.half_length / 14.325, court.half_width / 7.62])
    return RFDETR_WORLD_NBA * scale


def world_keypoints(court: Court) -> np.ndarray:
    from bsk.court import all_court_keypoints

    points = {kp.name: np.asarray(kp.pos, dtype=np.float64) for kp in all_court_keypoints(court)}
    return np.stack([points[name] for name in KEYPOINT_NAMES])


def project_keypoints(record: dict, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    from bsk.calib_seg_webgpu import project_points

    court_model = record["court_model"]
    from bsk.court import COURTS

    world = world_keypoints(COURTS[court_model])
    H = np.asarray(record["H_world_to_px"], dtype=np.float64)
    src_h, src_w = record["image_size"]
    h, w = size
    scale = np.array([[w / src_w, 0.0, 0.0], [0.0, h / src_h, 0.0], [0.0, 0.0, 1.0]])
    pixel, valid = project_points(world, scale @ H)
    visibility = {k["name"]: bool(k.get("visible", False)) for k in record.get("keypoints", [])}
    visible = valid & np.array([visibility.get(name, False) for name in KEYPOINT_NAMES])
    return pixel.astype(np.float32), visible


def decode_heatmaps(heatmaps: torch.Tensor, threshold: float = 0.25) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回像素坐标、可见性、最大响应。"""
    if heatmaps.ndim == 2:
        heatmaps = heatmaps.unsqueeze(0)
    b, k, h, w = heatmaps.shape
    flat = heatmaps.flatten(2)
    probs = F.softmax(flat, dim=-1)
    xs = torch.linspace(0, w - 1, w, device=heatmaps.device, dtype=heatmaps.dtype)
    ys = torch.linspace(0, h - 1, h, device=heatmaps.device, dtype=heatmaps.dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    u = (probs * xx.flatten()).sum(-1)
    v = (probs * yy.flatten()).sum(-1)
    response = flat.max(-1).values
    coords = torch.stack([u, v], dim=-1).cpu().numpy()
    response = response.cpu().numpy()
    return coords, response >= threshold, response


def _broadcast_augment(image: np.ndarray, points: np.ndarray, visible: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    image = np.clip(image * np.random.uniform(0.75, 1.25) + np.random.uniform(-0.06, 0.06), 0, 1)
    image = image ** np.random.uniform(0.85, 1.15)
    hsv = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
    hsv[..., 0] = (hsv[..., 0].astype(np.int16) + np.random.randint(-8, 9)) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * np.random.uniform(0.8, 1.2), 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * np.random.uniform(0.85, 1.15), 0, 255)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0
    if np.random.rand() < 0.35:
        image = cv2.GaussianBlur(image, (0, 0), float(np.random.uniform(0.3, 1.2)))
    if np.random.rand() < 0.5:
        image = np.clip(image + np.random.normal(0, np.random.uniform(0.005, 0.025), image.shape), 0, 1)
    ok, encoded = cv2.imencode(".jpg", (image * 255).astype(np.uint8),
                               [cv2.IMWRITE_JPEG_QUALITY, int(np.random.randint(45, 96))])
    if ok:
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)[:, :, ::-1].astype(np.float32) / 255.0
    if np.random.rand() < 0.65:
        bar_h = int(h * np.random.uniform(0.06, 0.11))
        covered = visible & (points[:, 1] > h - bar_h - 3)
        if not covered.any():
            image[-bar_h:] = image[-bar_h:] * 0.55
            for _ in range(int(np.random.randint(1, 4))):
                x0 = int(np.random.randint(0, max(1, w - 120)))
                bw = int(np.random.randint(40, 140))
                image[-bar_h + 3:-3, x0:min(w, x0 + bw)] *= np.random.uniform(0.75, 1.1)
    return image.astype(np.float32)


def world_half_keypoints(court: Court) -> np.ndarray:
    hl, hw = court.half_length, court.half_width
    corner_y = hw - court.three_pt_corner_center_dist
    ft_x = hl - court.free_throw_center_dist
    ft_hw = court.paint_width / 2 + court.line_half
    rim_x, _ = court.rim_pos("A")
    ft_r = court.free_throw_circle_center_radius
    arc_r = court.three_pt_center_radius
    diagonal = arc_r / np.sqrt(2.0)
    backboard_x = hl - court.backboard_from_baseline
    return np.array([
        [hl, -hw], [hl, hw], [hl, -corner_y], [hl, corner_y],
        [ft_x, -ft_hw], [ft_x, ft_hw], [rim_x, 0.0], [0.0, -hw], [0.0, hw],
        [ft_x, -ft_r], [ft_x, ft_r], [rim_x - arc_r, 0.0],
        [rim_x - diagonal, -diagonal], [rim_x - diagonal, diagonal],
        [backboard_x, -court.backboard_width / 2], [backboard_x, court.backboard_width / 2],
    ], dtype=np.float64)


def half_keypoint_view(record: dict, size: tuple[int, int]) -> tuple[str, np.ndarray, np.ndarray]:
    from bsk.calib_seg_webgpu import project_points
    from bsk.court import COURTS

    points, visible = project_keypoints(record, size)
    index = {name: i for i, name in enumerate(KEYPOINT_NAMES)}
    src_h, src_w = record["image_size"]
    h, w = size
    scale = np.array([[w / src_w, 0.0, 0.0], [0.0, h / src_h, 0.0], [0.0, 0.0, 1.0]])
    H = np.asarray(record["H_world_to_px"], dtype=np.float64)
    extra_world = world_half_keypoints(COURTS[record["court_model"]])[9:]
    extra = {}
    scores = {}
    for side in ("A", "B"):
        world = extra_world.copy()
        if side == "B":
            world[:, 0] *= -1
        pixel, valid = project_points(world, scale @ H)
        inside = valid & (pixel[:, 0] >= 0) & (pixel[:, 0] < w) \
            & (pixel[:, 1] >= 0) & (pixel[:, 1] < h)
        extra[side] = (pixel, inside)
        scores[side] = sum(bool(visible[index[name]]) for name in _HALF_SOURCE_NAMES[side][:7]) \
            + int(inside.sum())
    base_a = sum(bool(visible[index[name]]) for name in _HALF_SOURCE_NAMES["A"][:7])
    base_b = sum(bool(visible[index[name]]) for name in _HALF_SOURCE_NAMES["B"][:7])
    if base_a >= 4 and base_b <= 3:
        side = "A"
    elif base_b >= 4 and base_a <= 3:
        side = "B"
    elif scores["A"] >= 6 and scores["B"] <= 5:
        side = "A"
    elif scores["B"] >= 6 and scores["A"] <= 5:
        side = "B"
    else:
        raise ValueError("record does not contain a visible half court")
    selected = [index[name] for name in _HALF_SOURCE_NAMES[side]]
    extra_pixel, inside = extra[side]
    return side, np.concatenate([points[selected], extra_pixel]), \
        np.concatenate([visible[selected], inside])


class CourtKeypointDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir: Path, size: tuple[int, int] = (540, 960), augment: bool = False,
                 real_augment: bool = False, half: bool = False):
        self.data_dir = Path(data_dir)
        self.size = size
        self.augment = augment
        self.real_augment = real_augment
        self.half = half
        self.records = json.loads((self.data_dir / "meta.json").read_text(encoding="utf-8"))
        self.sides: list[str] = []
        if half:
            filtered = []
            for record in self.records:
                try:
                    side, _points, _visible = half_keypoint_view(record, self.size)
                except ValueError:
                    continue
                filtered.append(record)
                self.sides.append(side)
            self.records = filtered
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        record = self.records[idx]
        image = cv2.imread(str(self.data_dir / "images" / f"{record['idx']:06d}.jpg"))
        if image is None:
            raise FileNotFoundError(record["idx"])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = self.size
        image = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        with Image.open(self.data_dir / "masks" / f"{record['idx']:06d}.png") as mask_image:
            mask = np.asarray(mask_image, dtype=np.uint8)
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        if self.half:
            side, points, visible = half_keypoint_view(record, self.size)
            if side == "B":
                image = image[:, ::-1].copy()
                mask = mask[:, ::-1].copy()
                points[:, 0] = w - 1 - points[:, 0]
        else:
            points, visible = project_keypoints(record, self.size)
        if self.augment and np.random.rand() < 0.5:
            image = image[:, ::-1].copy()
            mask = mask[:, ::-1].copy()
            points[:, 0] = w - 1 - points[:, 0]
        image = image.astype(np.float32) / 255.0
        if self.real_augment:
            image = _broadcast_augment(image, points, visible)
        image = (image - self.mean) / self.std
        return (torch.from_numpy(image.transpose(2, 0, 1)),
                torch.from_numpy(mask.astype(np.int64)),
                torch.from_numpy(points), torch.from_numpy(visible))


__all__ = ["KEYPOINT_NAMES", "HALF_KEYPOINT_NAMES", "RFDETR_KEYPOINT_NAMES",
           "RFDETR_RELIABLE_NAMES", "CourtKeypointDataset", "decode_heatmaps",
           "half_keypoint_view", "project_keypoints", "world_half_keypoints",
           "world_keypoints", "world_rfdetr_keypoints"]
