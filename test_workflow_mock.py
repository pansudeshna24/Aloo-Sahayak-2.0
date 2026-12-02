"""Mock-only smoke check for the visual workflow manager."""
import numpy as np
from PIL import Image

from backend.ai.coordinator.workflow_manager import WorkflowManager


class FakeSegmentation:
    enabled = True

    def predict(self, image_rgb):
        return {
            "status": "success",
            "leaf_segmentation": {"leaf_count": 1},
            "disease_segmentation": {"lesion_pixels": 20},
            "severity": {
                "status": "success",
                "overall_severity_percent": 5.0,
            },
            "visualizations": {},
        }


class FakeClip:
    def analyze_image(self, image):
        return {
            "display_name": "Early Blight",
            "confidence": 0.9,
            "all_candidates": [],
        }


def main():
    manager = WorkflowManager(
        segmentation_service=FakeSegmentation(),
        clip_analyzer=FakeClip(),
    )
    image = Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8))
    result = manager.analyze_visual(image)

    assert result["clip"]["display_name"] == "Early Blight"
    assert result["segmentation"]["status"] == "success"
    assert result["severity"]["overall_severity_percent"] == 5.0

    print("Workflow mock check passed")
    print(result["evidence"])


if __name__ == "__main__":
    main()
