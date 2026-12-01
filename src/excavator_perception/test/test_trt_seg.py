"""YOLO-seg post-processing, on synthetic model outputs (no GPU)."""

import numpy as np

from excavator_perception.trt_seg import letterbox, nms, postprocess


def test_letterbox_keeps_aspect_and_centres():
    img = np.zeros((720, 1280, 3), np.uint8)
    x, lb = letterbox(img, 640)
    assert x.shape == (1, 3, 640, 640) and x.dtype == np.float32
    assert lb.scale == 0.5 and lb.pad_x == 0 and lb.pad_y == 140


def test_nms_drops_overlaps_keeps_separate():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], float)
    keep = nms(boxes, np.array([0.9, 0.8, 0.7]), 0.5)
    assert list(keep) == [0, 2]


def _fake_outputs(box_in, score, coef_sign=+1.0):
    """One anchor carrying the detection; 32 prototypes where #0 is +10 everywhere."""
    out0 = np.zeros((1, 37, 8400), np.float32)
    x1, y1, x2, y2 = box_in
    out0[0, :4, 7] = [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]
    out0[0, 4, 7] = score
    out0[0, 5, 7] = coef_sign          # mask coefficient for prototype 0
    protos = np.zeros((1, 32, 160, 160), np.float32)
    protos[0, 0] = 10.0
    return out0, protos


def test_mask_and_box_map_back_through_letterbox():
    _, lb = letterbox(np.zeros((720, 1280, 3), np.uint8), 640)
    # Box covering the lower half of the real image, in letterboxed coordinates:
    # image spans y 140..500 at scale 0.5, so lower half = y 320..500.
    out0, protos = _fake_outputs((0, 320, 640, 500), 0.9)
    (d,) = postprocess(out0, protos, lb, num_classes=1)
    assert d.mask.shape == (720, 1280)
    np.testing.assert_allclose(d.box, [0, 360, 1280, 720], atol=1)
    assert d.mask[400:, :].mean() > 0.98          # inside the box: mask on
    assert d.mask[:340, :].mean() < 0.01          # above it: cropped off


def test_low_score_and_negative_mask_give_nothing():
    _, lb = letterbox(np.zeros((480, 640, 3), np.uint8), 640)
    assert postprocess(*_fake_outputs((0, 0, 100, 100), 0.2), lb, 1, conf=0.5) == []
    (d,) = postprocess(*_fake_outputs((0, 80, 640, 560), 0.9, coef_sign=-1.0), lb, 1)
    assert not d.mask.any()                       # sigmoid(-10) < threshold
