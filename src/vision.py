"""Task 1.2 - YOLO object detection with Python classes and three attributes."""
from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO

from src.utils import record_run

LOGGER = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
YOLO_MODEL = "yolo11n.pt"
OBJECTS_PER_IMAGE = 3
MIN_OBJECTS = 3
PALETTE: dict[str, tuple[int, int, int]] = {
    "black": (0, 0, 0),
    "white": (255, 255, 255),
    "gray": (128, 128, 128),
    "red": (220, 30, 30),
    "green": (30, 150, 30),
    "blue": (30, 60, 220),
    "yellow": (230, 220, 30),
    "brown": (120, 75, 40),
    "orange": (240, 130, 30),
}
_CLASSES: dict[str, type["DetectedObject"]] = {}


@dataclass
class DetectedObject:
    """Base class for one detected object with three visual attributes."""

    label: str
    confidence: float
    bbox: tuple[int, int, int, int]
    color: str
    size: str
    position: str

    def to_dict(self) -> dict[str, Any]:
        """Return the object as a plain dictionary for JSON export."""
        return asdict(self)

    def __repr__(self) -> str:
        return f"{self.label} ({self.color}, {self.size}, {self.position})"


def make_class(label: str) -> type[DetectedObject]:
    """Create one DetectedObject subclass per label, e.g. 'tree' -> Tree (bonus)."""
    name = "".join(
        part.capitalize() for part in re.split(r"[^0-9A-Za-z]+", str(label)) if part
    ) or "Object"
    if name not in _CLASSES:
        _CLASSES[name] = type(
            name,
            (DetectedObject,),
            {
                "__module__": __name__,
                "__doc__": f"Detected object labelled '{label}'.",
            },
        )
    return _CLASSES[name]


def dominant_color(crop: Image.Image) -> str:
    """Return the palette colour closest to the pixels of the object crop."""
    rgb = np.asarray(crop.resize((32, 32))).reshape(-1, 3).astype(float)
    names = list(PALETTE)
    palette = np.array(list(PALETTE.values()), dtype=float)
    distances = ((rgb[:, None, :] - palette[None, :, :]) ** 2).sum(axis=2)
    nearest = distances.argmin(axis=1)
    return names[int(np.bincount(nearest, minlength=len(names)).argmax())]


def size_bucket(area_ratio: float) -> str:
    """Classify an object by its relative area in the image."""
    if area_ratio < 0.10:
        return "small"
    if area_ratio < 0.35:
        return "medium"
    return "large"


def position_bucket(center_x_ratio: float) -> str:
    """Classify an object by the horizontal centre of its box."""
    if center_x_ratio < 1 / 3:
        return "left"
    if center_x_ratio > 2 / 3:
        return "right"
    return "center"


class ImageAnalyzer:
    """Detect three objects per image and compute three attributes each."""

    def __init__(
        self,
        images_dir: str | Path = "data/images",
        outputs_dir: str | Path = "outputs",
        model_name: str = YOLO_MODEL,
        objects_per_image: int = OBJECTS_PER_IMAGE,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.outputs_dir = Path(outputs_dir)
        self.model_name = model_name
        self.objects_per_image = objects_per_image

    def _select_boxes(self, boxes: Any) -> list[Any]:
        """Select the most confident boxes, preferring distinct object classes."""
        ordered = sorted(
            enumerate(boxes), key=lambda pair: float(pair[1].conf.item()), reverse=True
        )
        chosen: list[int] = []
        seen: set[int] = set()
        for index, box in ordered:
            class_id = int(box.cls.item())
            if class_id not in seen:
                chosen.append(index)
                seen.add(class_id)
                if len(chosen) >= self.objects_per_image:
                    break
        if len(chosen) < self.objects_per_image:
            for index, _ in ordered:
                if index not in chosen:
                    chosen.append(index)
                    if len(chosen) >= self.objects_per_image:
                        break
        chosen.sort(key=lambda index: float(boxes[index].conf.item()), reverse=True)
        return [boxes[index] for index in chosen]

    def run(self) -> None:
        """Detect objects in every image and write JSON plus annotated copies."""
        images = sorted(
            path
            for path in self.images_dir.glob("*")
            if path.suffix.lower() in IMAGE_SUFFIXES
        ) if self.images_dir.exists() else []
        if not images:
            LOGGER.warning("No images found in %s; nothing to analyse", self.images_dir)
        model = YOLO(self.model_name)
        annotated_dir = self.outputs_dir / "annotated"
        annotated_dir.mkdir(parents=True, exist_ok=True)
        results: list[dict[str, Any]] = []
        for path in images:
            original = Image.open(path).convert("RGB")
            width, height = original.size
            annotated = original.copy()
            draw = ImageDraw.Draw(annotated)
            prediction = model(original, verbose=False)[0]
            objects: list[DetectedObject] = []
            for box in self._select_boxes(prediction.boxes):
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(width, x2), min(height, y2)
                if x2 <= x1 or y2 <= y1:
                    continue
                label = str(prediction.names[int(box.cls.item())])
                crop = original.crop((x1, y1, x2, y2))
                area_ratio = ((x2 - x1) * (y2 - y1)) / float(width * height)
                center_x = (x1 + x2) / (2.0 * width)
                attributes = {
                    "label": label,
                    "confidence": round(float(box.conf.item()), 4),
                    "bbox": (x1, y1, x2, y2),
                    "color": dominant_color(crop),
                    "size": size_bucket(area_ratio),
                    "position": position_bucket(center_x),
                }
                obj = make_class(label)(**attributes)
                objects.append(obj)
                draw.rectangle(
                    (x1, y1, x2, y2),
                    outline="red",
                    width=max(2, round(min(width, height) / 200)),
                )
                draw.text(
                    (x1 + 3, max(0, y1 - 12)),
                    f"{label} {attributes['confidence']:.2f}",
                    fill="red",
                )
            if len(objects) < MIN_OBJECTS:
                LOGGER.warning(
                    "%s has only %d detections (need at least %d)",
                    path.name,
                    len(objects),
                    MIN_OBJECTS,
                )
            annotated.save(annotated_dir / f"{path.stem}.jpg", quality=92)
            LOGGER.info("%s: %s", path.name, ", ".join(repr(obj) for obj in objects))
            results.append(
                {"image_id": path.stem, "objects": [obj.to_dict() for obj in objects]}
            )
        out_path = self.outputs_dir / "image_objects.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        LOGGER.info("Saved %s (%d images)", out_path, len(results))
        record_run(
            "vision",
            {"detector": {"model": self.model_name, "classes": len(getattr(model, "names", {}))}},
        )
