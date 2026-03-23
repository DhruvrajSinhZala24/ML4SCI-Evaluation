import os
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from PIL import Image

def generate_synthetic_data(base_dir, num_train=1000, num_val=200, num_test=200):
    """
    Generates synthetic DeepLense-like astrophysical images.
    Lenses have subtle curved bright structures (simulating Einstein rings/arcs).
    Non-lenses have central or off-center unstructured blobs.
    """
    splits = {
        "train": num_train,
        "val": num_val,
        "test": num_test
    }
    
    classes = ["lens", "no_lens"]
    
    # Check if data already exists to avoid regenerating
    example_class_dir = os.path.join(base_dir, "train", "lens")
    if os.path.exists(example_class_dir):
        if len([f for f in os.listdir(example_class_dir) if f.endswith('.png')]) >= num_train // 2:
            print("Synthetic data already exists. Skipping generation.")
            return

    print("Generating synthetic DeepLense data...")
    img_size = 64
    np.random.seed(42) # Reproducibility
    
    for split, num_samples in splits.items():
        for cls_name in classes:
            path = os.path.join(base_dir, split, cls_name)
            os.makedirs(path, exist_ok=True)
            
            samples_per_class = num_samples // 2
            for i in range(samples_per_class):
                # Background noise (Poisson/Gaussian mix simulating sky background)
                bg_noise = np.random.normal(loc=0.1, scale=0.08, size=(img_size, img_size))
                bg_noise = np.clip(bg_noise, 0, 1)
                
                img = bg_noise
                
                # Central massive object (present in all images as foreground galaxy)
                y, x = np.ogrid[-img_size//2 : img_size//2, -img_size//2 : img_size//2]
                r_central = np.sqrt(x**2 + y**2)
                central_blob = np.exp(-r_central**2 / (2 * 4**2)) * 0.9
                
                img = img + central_blob
                
                if cls_name == "lens":
                    # Add arced structure representing lensed background galaxy
                    angle = np.random.uniform(0, 2 * np.pi)
                    r_arc = np.abs(r_central - np.random.uniform(12, 18))  # Einstein ring radius ~12-18
                    
                    # Make it a partial arc rather than full ring
                    theta = np.arctan2(y, x)
                    arc_mask = np.exp(-(theta - angle)**2 / 0.8)
                    
                    arc = np.exp(-r_arc**2 / (2 * 1.5**2)) * arc_mask * np.random.uniform(0.5, 0.8)
                    img = img + arc
                else:
                    # Add secondary off-center blob/substructure instead of lensed arc
                    offset_x, offset_y = np.random.randint(-20, 20, size=2)
                    y2, x2 = np.ogrid[-img_size//2-offset_y : img_size//2-offset_y, -img_size//2-offset_x : img_size//2-offset_x]
                    r2 = np.sqrt(x2**2 + y2**2)
                    sec_blob = np.exp(-r2**2 / (2 * 3**2)) * np.random.uniform(0.4, 0.7)
                    img = img + sec_blob
                
                # Normalize clearly into 8-bit image formats
                img = np.clip(img * 255, 0, 255).astype(np.uint8)
                pil_img = Image.fromarray(img, mode="L")
                pil_img.save(os.path.join(path, f"{split}_{cls_name}_{i:04d}.png"))
                
    print(f"Data generation complete at {base_dir}")

class GravitationalLensDataset(Dataset):
    """
    PyTorch Dataset for reading synthetic DeepLense image patches.
    """
    def __init__(self, data_dir, split="train", transform=None):
        self.data_dir = os.path.join(data_dir, split)
        self.transform = transform
        self.image_paths = []
        self.labels = []
        
        for label, cls_name in enumerate(["no_lens", "lens"]):
            cls_dir = os.path.join(self.data_dir, cls_name)
            if not os.path.exists(cls_dir):
                raise FileNotFoundError(f"Directory {cls_dir} missing. Run data generation first.")
            for fname in os.listdir(cls_dir):
                if fname.endswith(".png"):
                    self.image_paths.append(os.path.join(cls_dir, fname))
                    self.labels.append(label)
                    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("L")  # Grayscale morphology
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
            
        # BCEWithLogitsLoss expects float targets matching output dimensions (batch_size, 1)
        return image, torch.tensor([label], dtype=torch.float32)

def get_dataloaders(data_dir, batch_size=32):
    """
    Returns DataLoaders for train, val, test splits.
    Includes data augmentation for the training split.
    """
    # Data Augmentation for training targeting astrophysical symmetries
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(90), # Gravitational lenses are rotationally invariant
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    
    # Only scaling/normalization for val/test
    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    
    train_dataset = GravitationalLensDataset(data_dir, split="train", transform=train_transform)
    val_dataset = GravitationalLensDataset(data_dir, split="val", transform=eval_transform)
    test_dataset = GravitationalLensDataset(data_dir, split="test", transform=eval_transform)
    
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader
