"""PR16 关键点驱动的球场线渲染。

真实转播帧上的三个硬约束：
  1. 只用 3 个共线底线点拟合 H 会往远端斜，边线越走越偏；
  2. 三分弧若强制过两个"底线端点"会被撑大（那两个点是直线段起点，不在弧上）；
  3. 逐点吸附白线会被球员/裁判白衣带出锯齿，必须约束成单个投影圆。

实现分两层：
  * 低频（refresh 帧）：在**世界坐标**里用白线证据精修远边线、禁区交点、三分弧；
  * 每帧：用当前标定 H 把世界几何投影到像素。

这样镜头移动/变焦时线条跟着 H 走，不会出现"慢测很准、播放时全乱"的滞后。
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np
from scipy.optimize import least_squares

from bsk.perceive.court_keypoints import KEYPOINT_SPECS

_WORLD = {name: np.asarray(pos, dtype=np.float64) for name, pos in KEYPOINT_SPECS}
_LANE_HALF = 2.45
_SIDELINE_HALF = 7.55
_BASELINE_X = 14.0
_FT_X = 8.2

_GROUPS = {
    1: {
        "baseline": ["corner_A_far", "corner_B_far", "three_corner_A_near", "three_corner_A_far"],
        "lane": ["ft_A_near", "ft_A_far"],
        "apex": "three_apex_A",
        "three": ["three_corner_A_near", "three_corner_A_far"],
    },
    -1: {
        "baseline": ["corner_A_near", "corner_B_near", "three_corner_B_near", "three_corner_B_far"],
        "lane": ["ft_B_near", "ft_B_far"],
        "apex": "three_apex_B",
        "three": ["three_corner_B_near", "three_corner_B_far"],
    },
}


def _white_mask(rgb: np.ndarray) -> np.ndarray:
    """低开销白线证据：低饱和高亮阈值。

    完整 white_evidence 在 1080p 上约 100ms，不能进实时主循环；这里的通道
    只服务窄走廊（边线/弧/禁区边），白衣/logo 由走廊和 RANSAC 剔除。
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = ((hsv[:, :, 2] > 140) & (hsv[:, :, 1] < 70)).astype(np.float32)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def _local_world(name: str, side: int) -> np.ndarray:
    x, y = _WORLD[name]
    if name.startswith("ft_"):
        y = math.copysign(_LANE_HALF, y)
    return np.array([x * side, y], dtype=np.float64)


def _project(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def _fit_circle(pts: np.ndarray) -> tuple[float, float, float]:
    A = np.column_stack([pts[:, 0], pts[:, 1], np.ones(len(pts))])
    b = np.sum(pts ** 2, axis=1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = sol[0] * 0.5, sol[1] * 0.5
    return float(cx), float(cy), float(math.sqrt(max(sol[2] + cx * cx + cy * cy, 1e-9)))


class PR16CourtOverlay:
    """世界坐标球场几何 + 每帧 H 投影的覆盖层。"""

    def __init__(self, refresh: int = 4, color=(0, 255, 255), thick: int = 2):
        self.refresh = max(1, int(refresh))
        self.color = color
        self.thick = thick
        self.world_lines: list[tuple[np.ndarray, np.ndarray]] = []
        self.world_polys: list[np.ndarray] = []
        self.H_draw: np.ndarray | None = None
        self._last_frame = -10 ** 9
        self.last_build_ms = 0.0

    def invalidate(self) -> None:
        self._last_frame = -10 ** 9

    def update(self, rgb: np.ndarray, H_inv: np.ndarray, detections, frame_no: int,
               force: bool = False) -> bool:
        """每帧更新 H；几何只在 refresh 帧或跳帧时重算。"""
        self.H_draw = np.asarray(H_inv, dtype=np.float64)
        jumped = frame_no < 0 or frame_no < self._last_frame or abs(frame_no - self._last_frame) >= self.refresh
        if not force and not jumped and self.world_polys:
            return False
        t0 = time.perf_counter()
        try:
            ok = self._build(rgb, self.H_draw, detections)
        except Exception:
            ok = False
        self.last_build_ms = (time.perf_counter() - t0) * 1000.0
        self._last_frame = frame_no
        return ok

    # ---- build world geometry ---------------------------------------
    def _build(self, rgb: np.ndarray, H_passed: np.ndarray, detections) -> bool:
        named = {d.name: d for d in (detections or []) if float(getattr(d, "confidence", 0.0)) >= 0.35}
        if not named:
            return False
        side = 1 if sum(n in named for n in _GROUPS[1]["baseline"]) >= \
            sum(n in named for n in _GROUPS[-1]["baseline"]) else -1
        group = _GROUPS[side]

        world, pixel = [], []
        for name in group["baseline"] + group["lane"]:
            if name in named:
                world.append(_local_world(name, side))
                pixel.append(named[name].pixel)
        H_local = None
        if len(world) >= 4:
            W = np.asarray(world, dtype=np.float64)
            P = np.asarray(pixel, dtype=np.float64)
            H, mask = cv2.findHomography(W, P, cv2.RANSAC, 8.0, maxIters=3000, confidence=0.999)
            if H is not None and np.all(np.isfinite(H)):
                inl = mask.ravel().astype(bool) if mask is not None else np.ones(len(W), bool)
                if int(inl.sum()) >= 4:
                    res = np.linalg.norm(_project(H, W[inl]) - P[inl], axis=1)
                    if float(np.median(res)) <= 8.0 and float(np.linalg.cond(H)) <= 2.0e5:
                        H_local = H
        if H_local is None:
            H_local = H_passed.copy()
        Hi = np.linalg.inv(H_local)

        def to_world(px):
            q = Hi @ np.array([px[0], px[1], 1.0])
            return q[:2] / q[2]

        h, w = rgb.shape[:2]
        white = _white_mask(rgb)
        lines: list[tuple[np.ndarray, np.ndarray]] = []
        polys: list[np.ndarray] = []

        lines.append((np.array([_BASELINE_X, -_SIDELINE_HALF]), np.array([_BASELINE_X, _SIDELINE_HALF])))
        lines.append((np.array([0.0, _SIDELINE_HALF]), np.array([_BASELINE_X, _SIDELINE_HALF])))
        lines.append(self._far_sideline_world(white, H_local, to_world))

        lane_corners, near_ints = self._lane_world(named, group, side, H_local, white, w, h, to_world)
        for c, p in zip(lane_corners, near_ints):
            lines.append((c, p))
        lines.append((np.array([_FT_X, -_LANE_HALF]), np.array([_FT_X, _LANE_HALF])))
        th = np.linspace(-math.pi / 2, math.pi / 2, 48)
        polys.append(np.c_[_FT_X + 1.8 * np.cos(th), 1.8 * np.sin(th)])

        # 三分线：缺顶点/缺任一底角点时退回标准三分线模板，保证整条线不消失。
        arc = self._three_point_world(named, group, side, H_local, white, w, h, to_world)
        if arc is None:
            arc = self._three_template(side)
        if arc is not None:
            straights, poly = arc
            lines.extend(straights)
            polys.append(poly)

        self.world_lines = lines
        self.world_polys = polys
        return True

    def _far_sideline_world(self, white, H_local, to_world):
        p0 = _project(H_local, [[_BASELINE_X, -_SIDELINE_HALF]])[0]
        p1 = _project(H_local, [[0.0, -_SIDELINE_HALF]])[0]
        d = p1 - p0
        L = float(np.linalg.norm(d))
        if L < 1e-6:
            return np.array([0.0, -_SIDELINE_HALF]), np.array([_BASELINE_X, -_SIDELINE_HALF])
        d /= L
        n = np.array([-d[1], d[0]])
        h, w = white.shape[:2]
        mx = 0.15 * w
        quad = np.array([
            p0 + n * 45 - d * mx, p0 - n * 45 - d * mx,
            p1 - n * 45 + d * mx, p1 + n * 45 + d * mx,
        ], np.float32)
        x0 = int(max(0, np.floor(quad[:, 0].min())))
        y0 = int(max(0, np.floor(quad[:, 1].min())))
        x1 = int(min(w, np.ceil(quad[:, 0].max()) + 1))
        y1 = int(min(h, np.ceil(quad[:, 1].max()) + 1))
        if x1 - x0 < 10 or y1 - y0 < 10:
            return np.array([0.0, -_SIDELINE_HALF]), np.array([_BASELINE_X, -_SIDELINE_HALF])
        crop = (white[y0:y1, x0:x1] > 0.2).astype(np.uint8) * 255
        roi = np.zeros_like(crop)
        cv2.fillPoly(roi, [np.rint(quad - [x0, y0]).astype(np.int32)], 255)
        sub = cv2.bitwise_and(crop, roi)
        segs = cv2.HoughLinesP(sub, 1, np.pi / 180, 40, minLineLength=70, maxLineGap=30)
        if segs is None:
            return np.array([0.0, -_SIDELINE_HALF]), np.array([_BASELINE_X, -_SIDELINE_HALF])
        best, best_score = None, 1e18
        base_ang = math.atan2(d[1], d[0])
        for xa, ya, xb, yb in np.asarray(segs).reshape(-1, 4):
            sd = np.array([xb - xa, yb - ya], float)
            sl = np.linalg.norm(sd)
            if sl < 70:
                continue
            sd /= sl
            dang = abs((math.atan2(sd[1], sd[0]) - base_ang + math.pi / 2) % math.pi - math.pi / 2)
            if dang > math.radians(8):
                continue
            mid = np.array([(xa + xb) * 0.5 + x0, (ya + yb) * 0.5 + y0])
            dist = abs((mid - p0) @ n)
            score = dist + dang * 200.0
            if score < best_score:
                best_score, best = score, (np.array([xa + x0, ya + y0], float), np.array([xb + x0, yb + y0], float))
        if best is None:
            return np.array([0.0, -_SIDELINE_HALF]), np.array([_BASELINE_X, -_SIDELINE_HALF])
        a, b = best
        bd = b - a
        bd /= np.linalg.norm(bd)
        m = (a + b) * 0.5

        def at(x_target):
            return m + bd * ((x_target - m[0]) / max(bd[0], 1e-6))

        return to_world(at(p1[0])), to_world(at(p0[0]))

    def _lane_world(self, named, group, side, H_local, white, w, h, to_world):
        corners = (np.array([_FT_X, -_LANE_HALF]), np.array([_FT_X, _LANE_HALF]))
        base = [n for n in group["baseline"] if n in named]
        fallback = (np.array([_BASELINE_X, -_LANE_HALF]), np.array([_BASELINE_X, _LANE_HALF]))
        if len(base) < 2:
            return corners, fallback
        P = np.array([named[n].pixel for n in base], float)
        best = None
        for i in range(len(P)):
            for j in range(i + 1, len(P)):
                dv = P[j] - P[i]
                L = float(np.linalg.norm(dv))
                if best is None or L > best[0]:
                    best = (L, P[i], P[j])
        if best is None:
            return corners, fallback
        _, pa, pb = best
        d = pb - pa
        d /= np.linalg.norm(d)
        ys, ts = [], []
        for n in base:
            ys.append(_local_world(n, side)[1])
            ts.append((np.asarray(named[n].pixel, float) - pa) @ d)
        ys = np.asarray(ys)
        ts = np.asarray(ts)
        order = np.argsort(ts)
        ys, ts = ys[order], ts[order]
        A = np.column_stack([ys, np.ones(len(ys)), -ys * ts])
        ab, *_ = np.linalg.lstsq(A, ts, rcond=None)

        def pt_y(y):
            t = (ab[0] * y + ab[1]) / (ab[2] * y + 1.0)
            return pa + t * d

        def refine(F, P0):
            wv = P0 - F
            L = np.linalg.norm(wv)
            if L < 1e-6:
                return P0
            wv /= L
            nv = np.array([-wv[1], wv[0]])
            C = []
            for frac in np.linspace(0.2, 0.85, 8):
                basep = F + wv * L * frac
                bestp, bestv = None, 0.0
                for off in np.arange(-8, 8.01, 0.5):
                    u, v = basep + nv * off
                    iu, iv = int(round(u)), int(round(v))
                    if 0 <= iu < w and 0 <= iv < h and white[iv, iu] > bestv:
                        bestv, bestp = white[iv, iu], np.array([u, v])
                if bestp is not None and bestv > 0.3:
                    C.append(bestp)
            if len(C) < 4:
                return P0
            C = np.asarray(C)
            m = C.mean(0)
            _, _, vv = np.linalg.svd(C - m)
            ld = vv[0] / np.linalg.norm(vv[0])
            M = np.column_stack([d, -ld])
            sol, *_ = np.linalg.lstsq(M, m - pa, rcond=None)
            return pa + sol[0] * d

        far_name, near_name = group["lane"]
        p_far = pt_y(-_LANE_HALF)
        p_near = pt_y(_LANE_HALF)
        if far_name in named:
            p_far = refine(np.asarray(named[far_name].pixel, float), p_far)
        if near_name in named:
            p_near = refine(np.asarray(named[near_name].pixel, float), p_near)
        ints = (to_world(p_far), to_world(p_near))
        return corners, ints

    def _three_template(self, side: int):
        """标准三分线兜底：缺顶点/底角点时也画完整三分线。"""
        cx, r, yc = 12.425, 7.24, 6.6
        if r * r <= yc * yc:
            return None
        tx = cx - math.sqrt(r * r - yc * yc)
        straights = [
            (np.array([_BASELINE_X, -yc]), np.array([tx, -yc])),
            (np.array([_BASELINE_X, yc]), np.array([tx, yc])),
        ]
        a1 = math.atan2(-yc, tx - cx)
        a2 = math.atan2(yc, tx - cx)
        aa = np.linspace(a1, a2 - 2 * math.pi, 140)
        poly = np.c_[cx + r * np.cos(aa), r * np.sin(aa)]
        return straights, poly

    def _three_point_world(self, named, group, side, H_local, white, w, h, to_world):
        if group["apex"] not in named:
            return None
        three = [n for n in group["three"] if n in named]
        if len(three) < 2:
            return None
        wx = np.array([_local_world(n, side) for n in three])
        Hi = np.linalg.inv(H_local)
        apex_px = np.asarray(named[group["apex"]].pixel, dtype=np.float64)
        qa = Hi @ np.array([apex_px[0], apex_px[1], 1.0])
        apex_w = qa[:2] / qa[2]
        if len(three) >= 3:
            c0 = _fit_circle(np.vstack([wx, apex_w]))
        else:
            r0 = 7.24
            c0 = (apex_w[0] + r0, apex_w[1], r0)
        cx0, cy0, r0 = c0
        ang = np.linspace(math.atan2(wx[0, 1] - cy0, wx[0, 0] - cx0),
                          math.atan2(wx[-1, 1] - cy0, wx[-1, 0] - cx0) - 2 * math.pi, 220)
        arc_img = _project(H_local, np.c_[cx0 + r0 * np.cos(ang), cy0 + r0 * np.sin(ang)])
        N = len(arc_img)
        tang0 = np.gradient(arc_img, axis=0)
        tang0 /= np.maximum(np.linalg.norm(tang0, axis=1, keepdims=True), 1e-9)
        norm0 = np.stack([-tang0[:, 1], tang0[:, 0]], 1)
        grid = np.arange(-12, 12.01, 1.0)
        pos = arc_img[6:N - 6, None, :] + norm0[6:N - 6, None, :] * grid[None, :, None]
        uu = np.rint(pos[..., 0]).astype(np.int32)
        vv = np.rint(pos[..., 1]).astype(np.int32)
        valid = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
        vals = np.zeros(pos.shape[:2], np.float32)
        vals[valid] = white[vv[valid], uu[valid]]
        good = vals > 0.2
        wsum = (vals * good).sum(1)
        cent = (vals * good * grid[None, :]).sum(1) / np.maximum(wsum, 1e-6)
        ok = (good.sum(1) >= 3) & (wsum > 0.6)
        offs = np.full(N, np.nan)
        offs[6:N - 6][ok] = cent[ok]
        idx = np.arange(N)
        good = np.isfinite(offs)
        if good.sum() < 8:
            return None
        offs = np.interp(idx, idx[good], offs[good])
        k = np.exp(-0.5 * (np.arange(-6, 7) / 3.0) ** 2)
        k /= k.sum()
        offs = np.convolve(offs, k, mode="same")
        tang = np.stack([np.gradient(arc_img[:, 0]), np.gradient(arc_img[:, 1])], 1)
        tang /= np.linalg.norm(tang, axis=1, keepdims=True)
        arc2 = arc_img + np.stack([-tang[:, 1], tang[:, 0]], 1) * offs[:, None]
        C = np.array([to_world(p) for p in arc2[8:-8]])
        if len(C) < 20:
            return None
        if len(C) > 120:
            C = C[:: max(1, len(C) // 120)]
        rng = np.random.default_rng(0)
        best = None
        for _ in range(60):
            i = rng.choice(len(C), 3, replace=False)
            ccx, ccy, rr = _fit_circle(C[i])
            if not np.isfinite(rr) or rr <= 0:
                continue
            res = np.abs(np.hypot(C[:, 0] - ccx, C[:, 1] - ccy) - rr)
            n = int((res < 0.06).sum())
            if best is None or n > best[0]:
                best = (n, ccx, ccy, rr)
        if best is None or best[0] < 20:
            return None
        _, cx, cy, r = best
        res = np.abs(np.hypot(C[:, 0] - cx, C[:, 1] - cy) - r)
        inl = C[res < 0.06]
        if len(inl) < 20:
            return None

        # 顶点硬约束：圆必须严格过检测顶点，白线样本只调圆心。
        def apex_res(p):
            ccx, ccy = p
            rr = math.hypot(apex_w[0] - ccx, apex_w[1] - ccy)
            return np.hypot(inl[:, 0] - ccx, inl[:, 1] - ccy) - rr

        sol = least_squares(apex_res, [cx, cy], loss="soft_l1", f_scale=0.04, max_nfev=40)
        cx, cy = float(sol.x[0]), float(sol.x[1])
        r = math.hypot(apex_w[0] - cx, apex_w[1] - cy)

        straights = []
        txs = []
        for wpt in wx:
            yc = wpt[1]
            if r * r <= yc * yc:
                return None
            tx = cx - math.sqrt(r * r - yc * yc)
            txs.append(tx)
            straights.append((np.array([wx[0][0], yc]), np.array([tx, yc])))
        a1 = math.atan2(wx[0][1] - cy, txs[0] - cx)
        a2 = math.atan2(wx[-1][1] - cy, txs[-1] - cx)
        aa = np.linspace(a1, a2 - 2 * math.pi, 160)
        poly = np.c_[cx + r * np.cos(aa), cy + r * np.sin(aa)]
        return straights, poly

    # ---- draw --------------------------------------------------------
    def draw(self, img: np.ndarray) -> None:
        H = self.H_draw
        if H is None:
            return
        for a, b in self.world_lines:
            uv = _project(H, np.vstack([a, b]))
            if np.all(np.isfinite(uv)):
                cv2.line(img, tuple(np.rint(uv[0]).astype(int)), tuple(np.rint(uv[1]).astype(int)),
                         self.color, self.thick, cv2.LINE_AA)
        for poly in self.world_polys:
            uv = _project(H, poly)
            if np.all(np.isfinite(uv)):
                cv2.polylines(img, [np.rint(uv).astype(np.int32)], False,
                              self.color, self.thick, cv2.LINE_AA)


def draw_pr16_court(img: np.ndarray, H_inv: np.ndarray, detections, court_mode: str = "half",
                    color=(0, 255, 255), thick: int = 2) -> PR16CourtOverlay | None:
    overlay = PR16CourtOverlay(refresh=1, color=color, thick=thick)
    if overlay.update(img, H_inv, detections, 0, force=True):
        overlay.draw(img)
        return overlay
    return None
