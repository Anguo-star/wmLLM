"""Two-frame image measurements, independent of a simulator or device."""

import json

import cv2
import numpy as np
import pytest

from examples.real2sim.console.visual import marker_image, measure


def texture(seed=1):
    return np.random.default_rng(seed).integers(0, 256, (192, 320, 3), dtype=np.uint8)


def test_printable_marker_and_unique_identity():
    before = marker_image(49)
    assert before.dtype == np.uint8 and before.shape[2] == 3
    assert before[0].min() == 255 and before[:, 0].min() == 255
    after = np.roll(before, (7, -13), axis=(0, 1))
    result = measure(before, after, "marker")
    assert result["flow"] == pytest.approx([-13, 7])
    assert result["marker_id"] == 49 and result["count"] == 4
    for x, y, u, v in result["points"]:
        assert [u - x, v - y] == pytest.approx(result["flow"])
    assert measure(before, marker_image(0), "marker")["flow"] is None
    assert measure(before, after, "marker", marker_id=0)["flow"] is None
    assert measure(before, np.zeros_like(before), "marker")["flow"] is None


def test_marker_tracks_projected_center_under_perspective():
    before = marker_image()
    transform = np.array([[1.1, 0, 10], [0.1, 0.9, 15], [0.0006, 0, 1]])
    after = cv2.warpPerspective(before, transform, (640, 640), borderValue=(255,) * 3)
    center = np.array([319.5, 319.5])
    image_point = transform @ np.r_[center, 1]
    expected = image_point[:2] / image_point[2] - center
    assert measure(before, after, "marker")["flow"] == pytest.approx(expected, abs=1)


def test_multiple_markers_need_a_unique_correspondence():
    first, second = (marker_image(i)[::4, ::4] for i in (0, 9))
    both = np.hstack((first, second))
    moved = np.roll(both, 7, axis=1)
    assert measure(both, moved, "marker")["flow"] is None
    assert measure(both, moved, "marker", marker_id=0)["flow"] == pytest.approx([7, 0])
    right = measure(both, moved, "marker", roi=[0.5, 0, 1, 1])
    assert right["marker_id"] == 9 and right["flow"] == pytest.approx([7, 0])
    duplicate = np.hstack((first, first))
    for a, b in ((both, duplicate), (duplicate, both)):
        assert measure(a, b, "marker", marker_id=0)["flow"] is None


def test_natural_tracks_apparent_motion_and_limits_display_points():
    before = texture()
    after = np.roll(before, (-3, 7), axis=(0, 1))
    for a, b, expected in ((before, after, [7, -3]), (after, before, [-7, 3])):
        result = measure(a, b, "natural")
        assert result["flow"] == pytest.approx(expected, abs=0.1)
        assert result["count"] > 24 == len(result["points"])
        assert all(len(pair) == 4 for pair in result["points"])
        json.dumps(result, allow_nan=False)


def test_natural_rejects_multiple_motions_and_accepts_an_initial_region():
    before = texture()
    left, right = np.split(before, 2, axis=1)
    after = np.hstack((np.roll(left, 6, axis=1), np.roll(right, -6, axis=1)))
    result = measure(before, after, "natural")
    assert result["flow"] is None and "冲突" in result["reason"]
    for roi, dx in (([0, 0, 0.5, 1], 6), ([0.5, 0, 1, 1], -6)):
        result = measure(before, after, "natural", roi=roi)
        assert result["flow"] == pytest.approx([dx, 0], abs=0.1)
        assert all(roi[0] <= row[0] / 320 < roi[2] for row in result["points"])
    # A static background must not dominate the only moving features.
    assert measure(before, np.hstack((after[:, :160], right)), "natural")[
        "flow"
    ] == pytest.approx([6, 0], abs=0.1)


def test_no_guess_for_weak_texture_static_features_or_unrelated_frames():
    before = texture()
    weak = before // 128 + 120
    for a, b in (
        (before, before.copy()),
        (before, texture(2)),
        (weak, np.roll(weak, 6, axis=1)),
        (np.zeros_like(before), before),
    ):
        result = measure(a, b, "natural")
        assert result["flow"] is None and result["reason"]
        assert result["count"] == 0 and result["points"] == []


def test_invalid_frames_regions_and_ids():
    before = texture()
    for bad in (before[1:], before.astype(float), before[:, :, 0], None):
        with pytest.raises(ValueError):
            measure(before, bad, "natural")
    for bad in ([0, 0, 0, 1], [0, 0, 1, 2], [0, 0, np.nan, 1], [0, 1], "bad"):
        with pytest.raises(ValueError):
            measure(before, before, "natural", roi=bad)
    for bad in (-1, 50, 0.5, True, "3"):
        with pytest.raises(ValueError):
            marker_image(bad)
        with pytest.raises(ValueError):
            measure(before, before, "marker", marker_id=bad)
    with pytest.raises(ValueError):
        measure(before, before, "depth")


def test_console_rejects_unusable_images_and_identifies_repeated_pixels():
    import base64

    from examples.real2sim.console.server import image_measurement

    tag = image_measurement({"mode": "print", "marker_id": 6})["png"]
    data = {"mode": "marker", "before": tag, "after": tag}
    first = image_measurement(data)
    assert first["marker_id"] == 6 and first["flow"] == [0, 0]
    gray = cv2.imdecode(
        np.frombuffer(base64.b64decode(tag), np.uint8), cv2.IMREAD_GRAYSCALE
    )
    data["after"] = base64.b64encode(
        cv2.imencode(".png", gray, [cv2.IMWRITE_PNG_COMPRESSION, 0])[1]
    ).decode()
    assert image_measurement(data)["after_id"] == first["after_id"]
    with pytest.raises(ValueError):
        image_measurement(dict(data, after="junk"))


def test_validation_endpoint_accepts_only_measurements():
    from examples.real2sim.console.server import fit_record

    sample = {
        "axes": {"lift": "mm"},
        "channels": {"x": "px", "y": "px"},
        "samples": [{"command": {"lift": 10}, "response": {"x": 12, "y": -5}}],
        "holdouts": [{"command": {"lift": 5}, "response": {"x": 6, "y": -2}}],
        "tolerances": {"head": [["x", "y"], 3]},
    }
    assert fit_record(sample)["verified"]["head"]["plus"]["lift"]
    with pytest.raises(ValueError):
        fit_record(dict(sample, profile={}))
