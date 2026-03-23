import torch
import torch.nn as nn

class DeepLenseNet(nn.Module):
    """
    A Convolutional Neural Network designed for binary classification of 
    astrophysical images (Gravity Lens vs No Lens).
    Expects input shape matching the generated synthetic dataset: (1, 64, 64).
    """
    def __init__(self):
        super(DeepLenseNet, self).__init__()
        
        # Block 1
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2) 
            # Output size: (16, 32, 32)
        )
        
        # Block 2
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
            # Output size: (32, 16, 16)
        )
        
        # Block 3
        self.conv_block3 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
            # Output size: (64, 8, 8)
        )
        
        # Fully connected classification head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 256),
            nn.ReLU(),
            nn.Dropout(p=0.5), # Regularization to prevent overfitting on background noise
            nn.Linear(256, 1)  # Single logit output for binary classification
        )

    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = self.classifier(x)
        return x
