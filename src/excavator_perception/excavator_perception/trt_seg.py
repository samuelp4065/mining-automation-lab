"""YOLO segmentation on TensorRT, for the limestone model.

    from excavator_perception.trt_seg import YoloSegTRT
    seg = YoloSegTRT("~/models/limestone-seg-fp16.engine")
    dets = seg(bgr_image)            # list of Detection(box, score, class_id, mask)
    mask = seg.union_mask(dets)      # HxW bool, every detection OR'd together

Two halves:

* Pre/post-processing (letterbox, NMS, mask assembly) is plain NumPy and
  unit-tested without a GPU.
* TrtRunner talks to TensorRT. GPU buffers go through libcudart via ctypes
  instead of pycuda / cuda-python, so the node needs nothing installed beyond
  what JetPack ships.

Model output layout (Ultralytics YOLO-seg export, not end-to-end):
    output0  (1, 4 + nc + 32, 8400)  box cx, cy, w, h (input pixels), class
                                     scores, 32 mask coefficients per anchor
    output1  (1, 32, 160, 160)       mask prototypes
A detection's mask is sigmoid(coefficients . prototypes), cropped to its box.
NMS is not in the graph, so it is done here.
"""

import ctypes
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Pre/post-processing (pure NumPy)
# ---------------------------------------------------------------------------

@dataclass
class Letterbox:
    scale: float
    pad_x: int
    pad_y: int
    src_w: int
    src_h: int
    size: int


def letterbox(bgr, size=640, pad_value=114):
    """Resize keeping aspect ratio, pad to size x size. Returns (CHW float32 RGB 0..1, Letterbox)."""
    h, w = bgr.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    canvas = np.full((size, size, 3), pad_value, np.uint8)
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    chw = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.ascontiguousarray(chw[None]), Letterbox(scale, pad_x, pad_y, w, h, size)


def nms(boxes, scores, iou_threshold):
    """Greedy NMS. boxes (N,4) as x1,y1,x2,y2. Returns kept indices, best first."""
    order = np.argsort(-scores)
    keep = []
    areas = (boxes[:, 2] - boxes[:, 0]).clip(0) * (boxes[:, 3] - boxes[:, 1]).clip(0)
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = (xx2 - xx1).clip(0) * (yy2 - yy1).clip(0)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_threshold]
    return np.array(keep, dtype=int)


@dataclass
class Detection:
    box: np.ndarray        # x1, y1, x2, y2 in source-image pixels
    score: float
    class_id: int
    mask: np.ndarray       # HxW bool, source-image size


def postprocess(out0, protos, lb, num_classes, conf=0.5, iou=0.5, mask_threshold=0.5, max_det=20):
    """Raw outputs -> detections in source-image coordinates."""
    pred = out0[0].T                                    # (8400, 4 + nc + 32)
    cls_scores = pred[:, 4:4 + num_classes]
    class_id = cls_scores.argmax(axis=1)
    score = cls_scores[np.arange(len(pred)), class_id]
    sel = score >= conf
    if not sel.any():
        return []
    pred, score, class_id = pred[sel], score[sel], class_id[sel]

    cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    keep = nms(boxes, score, iou)[:max_det]
    boxes, score, class_id, coefs = boxes[keep], score[keep], class_id[keep], pred[keep, 4 + num_classes:]

    # Masks at prototype resolution (160x160 over the 640x640 letterboxed input).
    c, ph, pw = protos.shape[1:]
    m = 1.0 / (1.0 + np.exp(-(coefs @ protos[0].reshape(c, -1))))
    m = m.reshape(-1, ph, pw)

    # Undo the letterbox: crop the padded region, resize to the source image.
    s = ph / lb.size
    y0, x0 = int(round(lb.pad_y * s)), int(round(lb.pad_x * s))
    y1 = int(round((lb.size - lb.pad_y) * s))
    x1 = int(round((lb.size - lb.pad_x) * s))

    dets = []
    for b, sc, cid, mk in zip(boxes, score, class_id, m):
        mk = cv2.resize(mk[y0:y1, x0:x1], (lb.src_w, lb.src_h), interpolation=cv2.INTER_LINEAR)
        src_box = np.array([(b[0] - lb.pad_x) / lb.scale, (b[1] - lb.pad_y) / lb.scale,
                            (b[2] - lb.pad_x) / lb.scale, (b[3] - lb.pad_y) / lb.scale])
        src_box[[0, 2]] = src_box[[0, 2]].clip(0, lb.src_w)
        src_box[[1, 3]] = src_box[[1, 3]].clip(0, lb.src_h)
        # Crop to the box, as Ultralytics does: the prototype mask leaks outside it.
        crop = np.zeros_like(mk, dtype=bool)
        bx1, by1, bx2, by2 = src_box.round().astype(int)
        crop[by1:by2, bx1:bx2] = True
        dets.append(Detection(src_box, float(sc), int(cid), (mk > mask_threshold) & crop))
    return dets


# ---------------------------------------------------------------------------
# TensorRT runner (libcudart via ctypes)
# ---------------------------------------------------------------------------

class _Cuda:
    H2D, D2H = 1, 2

    def __init__(self):
        self.lib = ctypes.CDLL("libcudart.so")
        self.lib.cudaGetErrorString.restype = ctypes.c_char_p

    def check(self, err, what):
        if err != 0:
            raise RuntimeError(f"CUDA {what} failed: {self.lib.cudaGetErrorString(err).decode()}")

    def malloc(self, nbytes):
        ptr = ctypes.c_void_p()
        self.check(self.lib.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(nbytes)), "cudaMalloc")
        return ptr

    def free(self, ptr):
        self.lib.cudaFree(ptr)

    def copy(self, dst, src, nbytes, kind):
        self.check(self.lib.cudaMemcpy(dst, src, ctypes.c_size_t(nbytes), kind), "cudaMemcpy")

    def stream(self):
        s = ctypes.c_void_p()
        self.check(self.lib.cudaStreamCreate(ctypes.byref(s)), "cudaStreamCreate")
        return s

    def sync(self, stream):
        self.check(self.lib.cudaStreamSynchronize(stream), "cudaStreamSynchronize")


class TrtRunner:
    """Runs a static-shape TensorRT engine on numpy arrays."""

    def __init__(self, engine_path):
        import tensorrt as trt

        self.cuda = _Cuda()
        logger = trt.Logger(trt.Logger.WARNING)
        data = Path(engine_path).expanduser().read_bytes()
        self.engine = trt.Runtime(logger).deserialize_cuda_engine(data)
        if self.engine is None:
            raise RuntimeError(f"could not load {engine_path} (built with another TensorRT version?)")
        self.context = self.engine.create_execution_context()
        self.stream = self.cuda.stream()
        self.inputs, self.outputs, self.device = {}, {}, {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            host = np.empty(shape, dtype=dtype)
            self.device[name] = self.cuda.malloc(host.nbytes)
            self.context.set_tensor_address(name, self.device[name].value)
            (self.inputs if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
             else self.outputs)[name] = host

    def __call__(self, **inputs):
        for name, arr in inputs.items():
            host = self.inputs[name]
            np.copyto(host, arr, casting="same_kind")
            self.cuda.copy(self.device[name], host.ctypes.data_as(ctypes.c_void_p), host.nbytes, _Cuda.H2D)
        if not self.context.execute_async_v3(self.stream.value):
            raise RuntimeError("TensorRT inference failed")
        self.cuda.sync(self.stream)
        for name, host in self.outputs.items():
            self.cuda.copy(host.ctypes.data_as(ctypes.c_void_p), self.device[name], host.nbytes, _Cuda.D2H)
        return {k: v.copy() for k, v in self.outputs.items()}

    def close(self):
        for ptr in self.device.values():
            self.cuda.free(ptr)
        self.device = {}

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class YoloSegTRT:
    def __init__(self, engine_path, conf=0.5, iou=0.5, mask_threshold=0.5):
        self.runner = TrtRunner(engine_path)
        (self.in_name, in_arr), = self.runner.inputs.items()
        self.size = in_arr.shape[2]
        outs = sorted(self.runner.outputs.items(), key=lambda kv: kv[1].ndim)
        (self.det_name, det), (self.proto_name, proto) = outs
        self.num_classes = det.shape[1] - 4 - proto.shape[1]
        self.conf, self.iou, self.mask_threshold = conf, iou, mask_threshold

    def __call__(self, bgr):
        x, lb = letterbox(bgr, self.size)
        out = self.runner(**{self.in_name: x})
        return postprocess(out[self.det_name], out[self.proto_name], lb, self.num_classes,
                           self.conf, self.iou, self.mask_threshold)

    @staticmethod
    def union_mask(dets, shape=None):
        if not dets:
            return np.zeros(shape, bool) if shape else None
        m = dets[0].mask.copy()
        for d in dets[1:]:
            m |= d.mask
        return m
