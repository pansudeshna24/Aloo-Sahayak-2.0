
import unittest

from backend.services.reconciliation_service import (
    reconcile_diagnoses,
    normalize_disease
)


class TestReconciliationService(unittest.TestCase):

    def make_cot(self, diagnosis, confirmed=True):

        return {
            "diagnosis": diagnosis,
            "confirmation_met": confirmed,
            "session_completed": True
        }

    def make_cnn(self, diagnosis, confidence=90):

        return {
            "prediction": diagnosis,
            "confidence": confidence,
            "model_version": "real_image_adapted"
        }

    def test_label_normalization(self):

        self.assertEqual(
            normalize_disease("Potato___Early_blight"),
            "early blight"
        )

        self.assertEqual(
            normalize_disease("Potato___healthy"),
            "healthy"
        )

        self.assertEqual(
            normalize_disease("Black_Scurf"),
            "black scurf"
        )

    def test_agreement(self):

        result = reconcile_diagnoses(
            self.make_cnn("Potato___Early_blight"),
            self.make_cot("Early Blight")
        )

        self.assertEqual(
            result["status"],
            "AGREEMENT"
        )

    def test_disagreement(self):

        result = reconcile_diagnoses(
            self.make_cnn("Potato___Late_blight"),
            self.make_cot("Early Blight")
        )

        self.assertEqual(
            result["status"],
            "DISAGREEMENT"
        )

        self.assertIsNone(
            result["final_candidate"]
        )

    def test_cot_outside_cnn_scope(self):

        result = reconcile_diagnoses(
            self.make_cnn("Potato___Early_blight"),
            self.make_cot("Blackleg-related wilt")
        )

        self.assertEqual(
            result["status"],
            "COT_OUTSIDE_CNN_SCOPE"
        )

        self.assertFalse(
            result["cnn_is_comparable"]
        )

    def test_low_confidence(self):

        result = reconcile_diagnoses(
            self.make_cnn(
                "Potato___Early_blight",
                confidence=45
            ),
            self.make_cot("Early Blight")
        )

        self.assertEqual(
            result["status"],
            "LOW_CNN_CONFIDENCE"
        )

    def test_image_unavailable(self):

        result = reconcile_diagnoses(
            None,
            self.make_cot("Early Blight")
        )

        self.assertEqual(
            result["status"],
            "IMAGE_UNAVAILABLE"
        )

    def test_unconfirmed_cot(self):

        result = reconcile_diagnoses(
            self.make_cnn("Potato___Early_blight"),
            self.make_cot(
                "Early Blight",
                confirmed=False
            )
        )

        self.assertEqual(
            result["status"],
            "INSUFFICIENT_EVIDENCE"
        )

    def test_incomplete_cot_session(self):

        cot = self.make_cot("Early Blight")
        cot["session_completed"] = False

        result = reconcile_diagnoses(
            self.make_cnn("Potato___Early_blight"),
            cot
        )

        self.assertEqual(
            result["status"],
            "COT_IN_PROGRESS"
        )


if __name__ == "__main__":
    unittest.main()
