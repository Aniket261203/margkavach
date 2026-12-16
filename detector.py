from typing import Any, Dict, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from priority_engine import compute_rmpi


class MargKavachDetector:
    def __init__(
        self, model_path: str = "yolov8n.pt", conf_thresh: float = 0.35
    ) -> None:
        """Load the YOLO object detection model."""
        self.model = YOLO(model_path)
        self.conf = conf_thresh

    def process_frame(
        self,
        frame: np.ndarray,
        road_type: str = "NH",
        current_speed: float = 40.0,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Draw detection telemetry and calculate dynamic RMPI metrics."""
        if frame.size == 0:
            raise ValueError("frame must not be empty")

        height, width = frame.shape[:2]
        frame_area = float(width * height)

        results = self.model(frame, conf=self.conf, verbose=False)
        boxes = results[0].boxes
        defect_count = len(boxes)
        max_area_ratio = 0.0

        for box in boxes:
            x1, y1, x2, y2 = (int(value) for value in box.xyxy[0].tolist())
            box_area = max(0, x2 - x1) * max(0, y2 - y1)
            max_area_ratio = max(max_area_ratio, box_area / frame_area)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 215, 255), 2)

            line_len = min(x2 - x1, y2 - y1) // 4
            cv2.line(
                frame,
                (x1, y1),
                (x1 + line_len, y1),
                (0, 255, 255),
                3,
            )
            cv2.line(
                frame,
                (x1, y1),
                (x1, y1 + line_len),
                (0, 255, 255),
                3,
            )

            conf_val = float(box.conf[0].item())
            cv2.putText(
                frame,
                f"POTHOLE {conf_val:.2f}",
                (x1, max(y1 - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                2,
            )

        metrics = compute_rmpi(
            road_class=road_type,
            defect_count=defect_count,
            total_area_ratio=max_area_ratio,
            speed_kmh=current_speed,
        )

        cv2.rectangle(frame, (0, 0), (width, 45), (15, 23, 42), -1)
        rmpi_val = metrics.get("rmpi_score", 0.0)
        priority_str = metrics.get("priority_level", "LOW")
        hud_text = (
            f"MARG KAVACH | {road_type} | RMPI: {rmpi_val} ({priority_str})"
        )
        cv2.putText(
            frame,
            hud_text,
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 229, 255),
            2,
        )

        return frame, metrics