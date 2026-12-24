"""Fast checks for artifact-safe preprocessing and registry behavior."""

from __future__ import annotations

import unittest

from PIL import Image

from services.inference import ARCHITECTURES, load_registry, prepare_preview


class InferenceFoundationTests(unittest.TestCase):
    def test_registry_exposes_all_research_architectures(self) -> None:
        registry, _ = load_registry()
        self.assertEqual(tuple(registry), ARCHITECTURES)

    def test_preview_is_rgb_and_exact_size(self) -> None:
        source = Image.new("L", (360, 180), color=120)
        output = prepare_preview(source, (128, 128))
        self.assertEqual(output.mode, "RGB")
        self.assertEqual(output.size, (128, 128))


if __name__ == "__main__":
    unittest.main()
