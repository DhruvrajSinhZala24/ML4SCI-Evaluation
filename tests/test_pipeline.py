from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from model import DeepLenseNet
from preprocessing import MANIFEST_NAME, generate_synthetic_data, get_dataloaders
from utils import load_checkpoint


class PipelineTests(unittest.TestCase):
    def test_generate_synthetic_data_creates_expected_layout(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir) / "data"
            generate_synthetic_data(
                base_dir=data_dir,
                num_train=20,
                num_val=10,
                num_test=10,
                image_size=32,
                seed=7,
                force=True,
            )

            self.assertTrue((data_dir / MANIFEST_NAME).exists())

            expected_counts = {"train": 10, "val": 5, "test": 5}
            for split, expected_per_class in expected_counts.items():
                for class_name in ("no_lens", "lens"):
                    images = list((data_dir / split / class_name).glob("*.png"))
                    self.assertEqual(len(images), expected_per_class)

    def test_get_dataloaders_returns_expected_tensor_shapes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir) / "data"
            generate_synthetic_data(
                base_dir=data_dir,
                num_train=20,
                num_val=10,
                num_test=10,
                image_size=32,
                seed=11,
                force=True,
            )

            train_loader, val_loader, test_loader = get_dataloaders(
                data_dir=data_dir,
                batch_size=4,
                num_workers=0,
                seed=11,
            )

            for loader in (train_loader, val_loader, test_loader):
                images, labels = next(iter(loader))
                self.assertEqual(tuple(images.shape[1:]), (1, 32, 32))
                self.assertEqual(tuple(labels.shape[1:]), (1,))

    def test_load_checkpoint_supports_raw_state_dict(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "raw_state_dict.pth"
            torch.save(DeepLenseNet().state_dict(), checkpoint_path)

            checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
            self.assertIn("model_state_dict", checkpoint)
            self.assertIn("feature_extractor.0.weight", checkpoint["model_state_dict"])


if __name__ == "__main__":
    unittest.main()
