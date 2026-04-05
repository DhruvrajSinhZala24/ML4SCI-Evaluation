from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms

from utils import load_json, save_json


CLASS_NAMES = ("no_lens", "lens")
MANIFEST_NAME = "synthetic_manifest.json"
DATASET_VERSION = 2


def _rotated_grid(
    image_size: int,
    rotation: float = 0.0,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    coordinates = np.linspace(-(image_size - 1) / 2, (image_size - 1) / 2, image_size, dtype=np.float32)
    y, x = np.meshgrid(coordinates, coordinates, indexing="ij")

    x = x - offset_x
    y = y - offset_y

    cos_angle = np.cos(rotation)
    sin_angle = np.sin(rotation)
    x_rot = cos_angle * x + sin_angle * y
    y_rot = -sin_angle * x + cos_angle * y
    return x_rot, y_rot


def _add_elliptical_gaussian(
    image: np.ndarray,
    image_size: int,
    amplitude: float,
    sigma_x: float,
    sigma_y: float,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    rotation: float = 0.0,
) -> np.ndarray:
    x_rot, y_rot = _rotated_grid(
        image_size=image_size,
        rotation=rotation,
        offset_x=offset_x,
        offset_y=offset_y,
    )
    gaussian = np.exp(-0.5 * ((x_rot / sigma_x) ** 2 + (y_rot / sigma_y) ** 2))
    return image + amplitude * gaussian


def _add_arc(
    image: np.ndarray,
    image_size: int,
    amplitude: float,
    radius: float,
    thickness: float,
    anchor_angle: float,
    angular_width: float,
    axis_ratio: float,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    rotation: float = 0.0,
) -> np.ndarray:
    x_rot, y_rot = _rotated_grid(
        image_size=image_size,
        rotation=rotation,
        offset_x=offset_x,
        offset_y=offset_y,
    )

    elliptical_radius = np.sqrt((x_rot / axis_ratio) ** 2 + y_rot**2)
    polar_angle = np.arctan2(y_rot, x_rot)
    wrapped_angle = np.angle(np.exp(1j * (polar_angle - anchor_angle)))

    radial_profile = np.exp(-0.5 * ((elliptical_radius - radius) / thickness) ** 2)
    angular_profile = np.exp(-0.5 * (wrapped_angle / angular_width) ** 2)
    return image + amplitude * radial_profile * angular_profile


def _add_star_field(image: np.ndarray, image_size: int, rng: np.random.Generator) -> np.ndarray:
    num_sources = int(rng.integers(2, 6))
    for _ in range(num_sources):
        image = _add_elliptical_gaussian(
            image=image,
            image_size=image_size,
            amplitude=float(rng.uniform(0.08, 0.25)),
            sigma_x=float(rng.uniform(0.6, 1.2)),
            sigma_y=float(rng.uniform(0.6, 1.2)),
            offset_x=float(rng.uniform(-28, 28)),
            offset_y=float(rng.uniform(-28, 28)),
            rotation=float(rng.uniform(0, 2 * np.pi)),
        )
    return image


def _apply_psf_blur(image: np.ndarray) -> np.ndarray:
    return (
        4 * image
        + 2 * np.roll(image, 1, axis=0)
        + 2 * np.roll(image, -1, axis=0)
        + 2 * np.roll(image, 1, axis=1)
        + 2 * np.roll(image, -1, axis=1)
        + np.roll(np.roll(image, 1, axis=0), 1, axis=1)
        + np.roll(np.roll(image, 1, axis=0), -1, axis=1)
        + np.roll(np.roll(image, -1, axis=0), 1, axis=1)
        + np.roll(np.roll(image, -1, axis=0), -1, axis=1)
    ) / 16.0


def _normalize_image(image: np.ndarray) -> np.ndarray:
    lower, upper = np.percentile(image, [1.0, 99.7])
    scale = max(upper - lower, 1e-6)
    normalized = np.clip((image - lower) / scale, 0.0, 1.0)
    return (normalized * 255).astype(np.uint8)


def _make_background(image_size: int, rng: np.random.Generator) -> np.ndarray:
    base = rng.normal(loc=0.08, scale=0.05, size=(image_size, image_size))
    gradient_x = np.linspace(0.0, rng.uniform(0.02, 0.08), image_size, dtype=np.float32)
    gradient_y = np.linspace(0.0, rng.uniform(0.02, 0.08), image_size, dtype=np.float32)
    gradient = gradient_x[None, :] + gradient_y[:, None]
    return np.clip(base + gradient, 0.0, None)


def _build_lens_image(image_size: int, rng: np.random.Generator) -> np.ndarray:
    image = _make_background(image_size=image_size, rng=rng)

    image = _add_elliptical_gaussian(
        image=image,
        image_size=image_size,
        amplitude=float(rng.uniform(0.7, 1.0)),
        sigma_x=float(rng.uniform(3.5, 6.5)),
        sigma_y=float(rng.uniform(3.5, 7.5)),
        rotation=float(rng.uniform(0, 2 * np.pi)),
    )

    image = _add_star_field(image=image, image_size=image_size, rng=rng)

    arc_rotation = float(rng.uniform(0, 2 * np.pi))
    anchor_angle = float(rng.uniform(-np.pi, np.pi))
    axis_ratio = float(rng.uniform(0.75, 1.15))
    radius = float(rng.uniform(11.0, 18.0))
    thickness = float(rng.uniform(1.0, 2.5))
    offset_x = float(rng.uniform(-3.0, 3.0))
    offset_y = float(rng.uniform(-3.0, 3.0))

    image = _add_arc(
        image=image,
        image_size=image_size,
        amplitude=float(rng.uniform(0.35, 0.7)),
        radius=radius,
        thickness=thickness,
        anchor_angle=anchor_angle,
        angular_width=float(rng.uniform(0.18, 0.45)),
        axis_ratio=axis_ratio,
        offset_x=offset_x,
        offset_y=offset_y,
        rotation=arc_rotation,
    )

    if rng.random() < 0.7:
        image = _add_arc(
            image=image,
            image_size=image_size,
            amplitude=float(rng.uniform(0.18, 0.45)),
            radius=radius + float(rng.uniform(-1.0, 1.0)),
            thickness=thickness + float(rng.uniform(0.1, 0.6)),
            anchor_angle=anchor_angle + np.pi + float(rng.uniform(-0.45, 0.45)),
            angular_width=float(rng.uniform(0.18, 0.4)),
            axis_ratio=axis_ratio,
            offset_x=offset_x,
            offset_y=offset_y,
            rotation=arc_rotation,
        )

    image = _apply_psf_blur(image)
    image += rng.normal(loc=0.0, scale=0.02, size=image.shape)
    return _normalize_image(image)


def _build_no_lens_image(image_size: int, rng: np.random.Generator) -> np.ndarray:
    image = _make_background(image_size=image_size, rng=rng)

    image = _add_elliptical_gaussian(
        image=image,
        image_size=image_size,
        amplitude=float(rng.uniform(0.65, 0.95)),
        sigma_x=float(rng.uniform(4.0, 7.5)),
        sigma_y=float(rng.uniform(4.0, 8.0)),
        rotation=float(rng.uniform(0, 2 * np.pi)),
    )

    for _ in range(int(rng.integers(1, 4))):
        image = _add_elliptical_gaussian(
            image=image,
            image_size=image_size,
            amplitude=float(rng.uniform(0.18, 0.5)),
            sigma_x=float(rng.uniform(1.5, 4.8)),
            sigma_y=float(rng.uniform(1.5, 4.8)),
            offset_x=float(rng.uniform(-20.0, 20.0)),
            offset_y=float(rng.uniform(-20.0, 20.0)),
            rotation=float(rng.uniform(0, 2 * np.pi)),
        )

    if rng.random() < 0.45:
        image = _add_arc(
            image=image,
            image_size=image_size,
            amplitude=float(rng.uniform(0.08, 0.22)),
            radius=float(rng.uniform(9.0, 20.0)),
            thickness=float(rng.uniform(2.5, 4.5)),
            anchor_angle=float(rng.uniform(-np.pi, np.pi)),
            angular_width=float(rng.uniform(0.4, 1.0)),
            axis_ratio=float(rng.uniform(0.5, 1.4)),
            offset_x=float(rng.uniform(-10.0, 10.0)),
            offset_y=float(rng.uniform(-10.0, 10.0)),
            rotation=float(rng.uniform(0, 2 * np.pi)),
        )

    image = _add_star_field(image=image, image_size=image_size, rng=rng)
    image = _apply_psf_blur(image)
    image += rng.normal(loc=0.0, scale=0.025, size=image.shape)
    return _normalize_image(image)


def _class_counts(num_train: int, num_val: int, num_test: int) -> dict[str, int]:
    requested_counts = {"train": num_train, "val": num_val, "test": num_test}
    for split, total in requested_counts.items():
        if total % 2 != 0:
            raise ValueError(f"{split} sample count must be even, received {total}.")
    return {split: total // 2 for split, total in requested_counts.items()}


def _expected_manifest(
    base_dir: Path,
    num_train: int,
    num_val: int,
    num_test: int,
    image_size: int,
    seed: int,
) -> dict[str, object]:
    return {
        "dataset_version": DATASET_VERSION,
        "image_size": image_size,
        "seed": seed,
        "base_dir": str(base_dir),
        "splits": {
            "train": num_train,
            "val": num_val,
            "test": num_test,
        },
        "classes": list(CLASS_NAMES),
    }


def _dataset_has_expected_counts(base_dir: Path, counts_per_class: dict[str, int]) -> bool:
    for split, expected_count in counts_per_class.items():
        for class_name in CLASS_NAMES:
            class_dir = base_dir / split / class_name
            if not class_dir.exists():
                return False
            num_images = len(list(class_dir.glob("*.png")))
            if num_images != expected_count:
                return False
    return True


def _clear_split_directories(base_dir: Path, counts_per_class: dict[str, int]) -> None:
    for split in counts_per_class:
        for class_name in CLASS_NAMES:
            class_dir = base_dir / split / class_name
            if not class_dir.exists():
                continue
            for image_path in class_dir.glob("*.png"):
                image_path.unlink()


def generate_synthetic_data(
    base_dir: str | Path,
    num_train: int = 1000,
    num_val: int = 200,
    num_test: int = 200,
    image_size: int = 64,
    seed: int = 42,
    force: bool = False,
) -> None:
    """
    Generates a configurable synthetic DeepLense-style dataset.
    """
    destination = Path(base_dir)
    counts_per_class = _class_counts(num_train=num_train, num_val=num_val, num_test=num_test)
    manifest_path = destination / MANIFEST_NAME
    requested_manifest = _expected_manifest(
        base_dir=destination,
        num_train=num_train,
        num_val=num_val,
        num_test=num_test,
        image_size=image_size,
        seed=seed,
    )

    dataset_is_complete = _dataset_has_expected_counts(destination, counts_per_class)
    manifest_matches = manifest_path.exists() and load_json(manifest_path) == requested_manifest

    if dataset_is_complete and manifest_matches and not force:
        print("Synthetic dataset already matches the requested configuration. Skipping generation.")
        return

    if dataset_is_complete and not force:
        print("Existing synthetic dataset detected. Reusing current files. Pass --force-data to regenerate.")
        return

    if destination.exists():
        _clear_split_directories(destination, counts_per_class)

    print("Generating synthetic DeepLense dataset...")
    rng = np.random.default_rng(seed)

    builders = {
        "lens": _build_lens_image,
        "no_lens": _build_no_lens_image,
    }

    for split, samples_per_class in counts_per_class.items():
        for class_name in CLASS_NAMES:
            class_dir = destination / split / class_name
            class_dir.mkdir(parents=True, exist_ok=True)

            for index in range(samples_per_class):
                image_array = builders[class_name](image_size=image_size, rng=rng)
                image = Image.fromarray(image_array, mode="L")
                image.save(class_dir / f"{split}_{class_name}_{index:04d}.png")

    save_json(manifest_path, requested_manifest)
    print(f"Synthetic dataset generated at {destination}")


class GravitationalLensDataset(Dataset):
    """
    PyTorch Dataset for reading synthetic DeepLense image patches.
    """

    def __init__(self, data_dir: str | Path, split: str = "train", transform=None):
        self.data_dir = Path(data_dir) / split
        self.transform = transform
        self.image_paths: list[str] = []
        self.labels: list[int] = []

        for label, class_name in enumerate(CLASS_NAMES):
            class_dir = self.data_dir / class_name
            if not class_dir.exists():
                raise FileNotFoundError(f"Directory {class_dir} is missing. Run data generation first.")
            for image_path in sorted(class_dir.glob("*.png")):
                self.image_paths.append(str(image_path))
                self.labels.append(label)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path = self.image_paths[idx]
        with Image.open(image_path) as image_handle:
            image = image_handle.convert("L")

        if self.transform is not None:
            image = self.transform(image)

        label = torch.tensor([self.labels[idx]], dtype=torch.float32)
        return image, label


def get_dataloaders(
    data_dir: str | Path,
    batch_size: int = 32,
    num_workers: int = 0,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Returns DataLoaders for train, val, and test splits.
    """
    train_transform = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(degrees=180, fill=0),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )

    train_dataset = GravitationalLensDataset(data_dir=data_dir, split="train", transform=train_transform)
    val_dataset = GravitationalLensDataset(data_dir=data_dir, split="val", transform=eval_transform)
    test_dataset = GravitationalLensDataset(data_dir=data_dir, split="test", transform=eval_transform)

    loader_generator = torch.Generator().manual_seed(seed)
    pin_memory = torch.cuda.is_available()
    persistent_workers = num_workers > 0

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        generator=loader_generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )

    return train_loader, val_loader, test_loader
