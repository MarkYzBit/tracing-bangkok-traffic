"""Vehicle detector for Bangkok CCTV images.

Single baseline model: Ultralytics YOLO11m (COCO pretrained).
Predictions are observations, NOT validated congestion or traffic-flow labels.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ultralytics import YOLO

VEHICLE_CLASSES = ("car", "motorcycle", "bus", "truck")


@dataclass
class DetectorConfig:
    weights: str = "yolo11m.pt"
    imgsz: int = 640
    confidence: float = 0.25
    iou: float = 0.50
    device: str = "cpu"
    batch: int = 8


class VehicleDetector:
    def __init__(self, config: DetectorConfig):
        self.config = config
        self.model = YOLO(config.weights)
        self.class_ids = [
            int(k) for k, value in self.model.names.items()
            if str(value) in VEHICLE_CLASSES
        ]
        if not self.class_ids:
            raise ValueError("Selected model does not contain vehicle classes.")

    def infer(self, image_paths: list[Path]):
        """Yield (input_path, image summary, detection records) in input order."""
        if not image_paths:
            return
        cfg = self.config
        results = self.model.predict(
            source=[str(p) for p in image_paths],
            imgsz=cfg.imgsz,
            conf=cfg.confidence,
            iou=cfg.iou,
            classes=self.class_ids,
            device=cfg.device,
            batch=cfg.batch,
            stream=True,
            verbose=False,
        )
        for image_path, result in zip(image_paths, results, strict=True):
            counts = {f"{name}_count": 0 for name in VEHICLE_CLASSES}
            detections = []
            if result.boxes is not None:
                for box in result.boxes:
                    name = str(result.names[int(box.cls.item())])
                    if name not in VEHICLE_CLASSES:
                        continue
                    counts[f"{name}_count"] += 1
                    x1, y1, x2, y2 = [float(x) for x in box.xyxy[0].tolist()]
                    detections.append({
                        "class_name": name,
                        "confidence": float(box.conf.item()),
                        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    })
            summary = {
                **counts,
                "total_vehicle_count": sum(counts.values()),
                "image_width": int(result.orig_shape[1]),
                "image_height": int(result.orig_shape[0]),
            }
            yield image_path, summary, detections
