"""Fast checks for artifact-safe preprocessing and registry behavior."""

from __future__ import annotations

import unittest

from PIL import Image

from components.ui import media_data_uri
from services.artifacts import load_confusion_matrices, load_model_metrics
from services.inference import ARCHITECTURES, _as_probabilities, load_registry, prepare_preview


class InferenceFoundationTests(unittest.TestCase):
    def test_registry_exposes_all_research_architectures(self) -> None:
        registry, error = load_registry()
        self.assertEqual(tuple(registry), ARCHITECTURES)
        self.assertIsNone(error)
        active = next(spec for spec in registry.values() if spec.active)
        self.assertEqual(active.name, "EfficientNetB0")
        self.assertEqual(active.input_size, (128, 128))
        self.assertEqual(active.color_mode, "grayscale")
        self.assertEqual(active.class_names, ("Defective", "Non-defective"))
        self.assertEqual(active.threshold, 0.5)

    def test_preview_is_rgb_and_exact_size(self) -> None:
        source = Image.new("L", (360, 180), color=120)
        output = prepare_preview(source, (128, 128))
        self.assertEqual(output.mode, "RGB")
        self.assertEqual(output.size, (128, 128))

    def test_notebook_preview_contract_is_grayscale_stretch(self) -> None:
        source = Image.new("RGB", (320, 180), color=(200, 100, 50))
        output = prepare_preview(source, (128, 128), "grayscale", "stretch")
        self.assertEqual(output.mode, "L")
        self.assertEqual(output.size, (128, 128))

    def test_binary_threshold_maps_sigmoid_to_class_one(self) -> None:
        probabilities, predicted = _as_probabilities([0.7], 2, 0.5)
        self.assertEqual(predicted, 1)
        self.assertAlmostEqual(probabilities[0], 0.3)
        self.assertAlmostEqual(probabilities[1], 0.7)

    def test_measured_artifacts_load(self) -> None:
        metrics = load_model_metrics()
        matrices = load_confusion_matrices()
        self.assertTrue(metrics.ready, metrics.error)
        self.assertTrue(matrices.ready, matrices.error)
        self.assertEqual(len(metrics.data), 4)
        self.assertEqual(matrices.data["EfficientNetB0"]["matrix"], [[453, 0], [0, 262]])

    def test_deployment_media_is_embeddable(self) -> None:
        media = {
            "molten-iron-hero.webp": "data:image/webp;base64,",
            "foundryvision-hero.mp4": "data:video/mp4;base64,",
            "automotive-line.webp": "data:image/webp;base64,",
            "brake-rotor.webp": "data:image/webp;base64,",
            "machine-vision.webp": "data:image/webp;base64,",
            "pump-impeller.webp": "data:image/webp;base64,",
            "casting-housing.webp": "data:image/webp;base64,",
            "optical-inspection.webp": "data:image/webp;base64,",
            "automotive-assembly.webp": "data:image/webp;base64,",
        }
        for filename, prefix in media.items():
            with self.subTest(filename=filename):
                self.assertTrue(media_data_uri(filename).startswith(prefix))


if __name__ == "__main__":
    unittest.main()
