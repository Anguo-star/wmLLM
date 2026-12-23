"""Two-frame RGB measurements in pixels, with u right and v down."""

from numbers import Integral, Real

import cv2
import numpy as np

_ARUCO = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def _id(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or not 0 <= value < 50
    ):
        raise ValueError("标记 ID 必须是 0 到 49 的整数")
    return int(value)


def marker_image(marker_id=0):
    """Printable DICT_4X4_50 marker, including a one-cell white margin."""
    code = cv2.aruco.generateImageMarker(_ARUCO, _id(marker_id), 480)
    return cv2.cvtColor(np.pad(code, 80, constant_values=255), cv2.COLOR_GRAY2RGB)


def _missing(reason):
    return {"flow": None, "points": [], "count": 0, "reason": reason}


def _result(p, q, flow, reason):
    return {
        "flow": flow.tolist(),
        "points": np.column_stack((p[:24], q[:24])).astype(float).round(2).tolist(),
        "count": len(p),
        "reason": reason,
    }


def _center(corners):
    # A tilted square's projected center is the intersection of its diagonals.
    square = np.float32([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    transform = cv2.getPerspectiveTransform(square, corners)
    return transform[:2, 2] / transform[2, 2]


def _marker(before, after, mask, marker_id):
    detector = cv2.aruco.ArucoDetector(_ARUCO)

    def detections(image):
        corners, ids, _ = detector.detectMarkers(image)
        found = {}
        if ids is not None:
            for i, box in zip(ids.ravel().tolist(), corners):
                found.setdefault(i, []).append(box.reshape(4, 2))
        return found

    first, last = detections(before), detections(after)
    common = first.keys() & last.keys()
    if marker_id is not None:
        common &= {_id(marker_id)}
    if mask is not None:
        common = {
            i
            for i in common
            if any(mask[tuple(_center(box).astype(int)[::-1])] for box in first[i])
        }
    if not common:
        return _missing("两帧未找到同一 ID 的 4×4 标记，请检查遮挡、白边和起始区域")
    if len(common) != 1:
        return _missing("两帧有多个相同的标记 ID，请指定其中一个")
    i = common.pop()
    if len(first[i]) != 1 or len(last[i]) != 1:
        return _missing("同一 ID 的标记出现多次，无法唯一匹配")
    p, q = first[i][0], last[i][0]
    result = _result(p, q, _center(q) - _center(p), f"标记 {i} 的图像中心位移")
    result["marker_id"] = i
    return result


def _natural(before, after, mask):
    points, quality = cv2.goodFeaturesToTrackWithQuality(
        before, 500, 0.002, 8, mask, blockSize=5
    )
    # A relative threshold alone can turn sensor noise in a blank region into corners.
    if points is None or (quality >= 0.0005).sum() < 6:
        return _missing("起始区域纹理不足，请选择有清晰细节的区域")
    p = points[quality >= 0.0005]
    q, ok, error = cv2.calcOpticalFlowPyrLK(before, after, p, None)
    back, ok_back, error_back = cv2.calcOpticalFlowPyrLK(after, before, q, None)
    valid = (
        (ok.ravel() == 1)
        & (ok_back.ravel() == 1)
        & (error.ravel() < 16)
        & (error_back.ravel() < 16)
        & (np.linalg.norm(back - p, axis=1) < 1)
        & (q >= 0).all(axis=1)
        & (q < before.shape[::-1]).all(axis=1)
        & (np.linalg.norm(q - p, axis=1) >= 0.8)
    )
    p, q = p[valid], q[valid]
    if len(p) < 6:
        return _missing("跟踪不到足够的细节，请检查遮挡或选择移动更明显的两张图")

    # Ignore static pixels. Allow modest parallax, but reject a second coherent motion.
    delta = q - p
    center = np.median(delta, axis=0)
    radius = max(1.0, 0.25 * np.linalg.norm(center))
    residual = np.linalg.norm(delta - center, axis=1)
    agree = residual <= radius
    other = delta[residual > 2 * radius]
    neighbors = np.linalg.norm(other[:, None] - other, axis=2) < 1.5
    if agree.sum() < max(6, 0.65 * len(p)) or (neighbors.sum(axis=1) >= 5).any():
        return _missing("运动方向或幅度存在冲突，请缩小起始区域")
    return _result(
        p[agree],
        q[agree],
        np.median(delta[agree], axis=0),
        "一致运动特征的像素位移中位数",
    )


def measure(before, after, mode, roi=None, marker_id=None):
    """Measure apparent motion only. An optional normalized ROI selects start points."""
    for image in (before, after):
        if (
            not isinstance(image, np.ndarray)
            or image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[2] != 3
            or not image.size
        ):
            raise ValueError("需要两张 uint8 RGB 图像")
    if before.shape != after.shape:
        raise ValueError("同一视角的两帧分辨率必须相同")
    mask = None
    if roi is not None:
        if (
            not isinstance(roi, (list, tuple))
            or len(roi) != 4
            or not all(isinstance(v, Real) and not isinstance(v, bool) for v in roi)
            or not (0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1)
        ):
            raise ValueError("起始区域应为 0 到 1 之间的 [x0, y0, x1, y1]")
        h, w = before.shape[:2]
        x0, y0 = np.floor(np.asarray(roi[:2]) * [w, h]).astype(int)
        x1, y1 = np.ceil(np.asarray(roi[2:]) * [w, h]).astype(int)
        mask = np.zeros((h, w), np.uint8)
        mask[y0:y1, x0:x1] = 255
    a, b = (cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in (before, after))
    if mode == "marker":
        return _marker(a, b, mask, marker_id)
    if mode == "natural":
        return _natural(a, b, mask)
    raise ValueError("测量方式应为 marker 或 natural")
