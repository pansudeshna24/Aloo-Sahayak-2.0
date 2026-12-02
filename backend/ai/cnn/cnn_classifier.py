
"""
Unified Potato CNN Classifier

Active model:
    ConvNeXt-Tiny Real-Image Adapted

The inference implementation loads the checkpoint and metadata.
"""

from backend.ai.cnn.inference import ConvNeXtInference


class PotatoCNNClassifier:

    def __init__(self):
        self.classifier = ConvNeXtInference()

        print(
            "Potato CNN initialized: "
            "ConvNeXt-Tiny Real-Image Adapted"
        )

    @property
    def class_names(self):
        return self.classifier.class_names

    @property
    def device(self):
        return self.classifier.device

    @property
    def model_name(self):
        return self.classifier.model_name

    @property
    def model_version(self):
        return self.classifier.model_version

    def preprocess_image(self, image):
        return self.classifier.preprocess_image(image)

    def predict(self, image):
        result = self.classifier.predict(image)

        if not isinstance(result, dict):
            raise RuntimeError(
                "ConvNeXt inference returned an invalid result."
            )

        required = ("prediction", "confidence")

        for key in required:
            if key not in result:
                raise RuntimeError(
                    f"ConvNeXt output is missing '{key}'."
                )

        return result
