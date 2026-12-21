from dataclasses import dataclass
import os

import cv2
import numpy as np
import onnxruntime as ort

from src.common import MODELS

CLASSES = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
CLASSES_UK = {
    1: "Велосипед",
    2: "Легковий автомобіль",
    3: "Мотоцикл",
    5: "Автобус",
    7: "Вантажівка",
}


@dataclass
class Detection:
    box: np.ndarray  # xyxy in source pixels
    score: float
    cls: int


def ious(a, b):
    a, b = np.asarray(a).reshape(-1, 4), np.asarray(b).reshape(-1, 4)
    wh = np.maximum(
        0, np.minimum(a[:, None, 2:], b[:, 2:]) - np.maximum(a[:, None, :2], b[:, :2])
    )
    inter = wh.prod(axis=2)
    area_a = np.maximum(0, a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = np.maximum(0, b[:, 2:] - b[:, :2]).prod(axis=1)
    return inter / np.maximum(1e-12, area_a[:, None] + area_b - inter)


def letterbox(image, side):
    h, w = image.shape[:2]
    ratio = side / max(h, w)
    nw, nh = max(1, round(w * ratio)), max(1, round(h * ratio))
    x, y = (side - nw) // 2, (side - nh) // 2
    canvas = np.full((side, side, 3), 114, np.uint8)
    canvas[y : y + nh, x : x + nw] = cv2.resize(image, (nw, nh))
    tensor = (
        np.ascontiguousarray(
            canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32
        )
        / 255
    )
    return tensor, (nw / w, nh / h), (x, y)


class ONNXInferenceEngine:
    def __init__(self, config, models_dir=MODELS, threads=None):
        self.config = config
        path = models_dir / f"{config.arch}-{config.precision.lower()}.onnx"
        if not path.is_file():
            raise FileNotFoundError(f"Відсутня модель {path.name}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads or max(
            1, int(os.getenv("TRAFFIC_THREADS", "2"))
        )
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(
            str(path), opts, providers=["CPUExecutionProvider"]
        )
        self.input = self.session.get_inputs()[0].name

    def infer(self, frame):
        tensor, scale, pad = letterbox(frame, self.config.resolution)
        out = self.session.run(None, {self.input: tensor})[0][0]
        if self.config.arch == "yolov10n":  # end-to-end TopK: xyxy, confidence, class
            boxes, scores, classes = out[:, :4].copy(), out[:, 4], out[:, 5].astype(int)
        else:  # Ultralytics v8: [4 + COCO classes, anchors]; xywh, class probabilities
            predictions = out.T
            classes = predictions[:, 4:].argmax(axis=1)
            scores = predictions[np.arange(len(predictions)), 4 + classes]
            center, size = predictions[:, :2], predictions[:, 2:4]
            boxes = np.column_stack((center - size / 2, center + size / 2))
        keep = np.flatnonzero(np.isin(classes, list(CLASSES)) & (scores >= 0.10))
        if self.config.arch != "yolov10n" and len(keep):
            xywh = boxes[keep].copy()
            xywh[:, 2:] -= xywh[:, :2]
            nms = cv2.dnn.NMSBoxesBatched(
                xywh.tolist(),
                scores[keep].tolist(),
                classes[keep].tolist(),
                0.0999,
                0.50,
            )
            keep = keep[np.asarray(nms, dtype=int).ravel()]
        h, w = frame.shape[:2]
        boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - pad[0]) / scale[0], 0, w)
        boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - pad[1]) / scale[1], 0, h)
        return [
            Detection(boxes[i].astype(float), float(scores[i]), int(classes[i]))
            for i in keep
            if boxes[i, 2] > boxes[i, 0] and boxes[i, 3] > boxes[i, 1]
        ]
