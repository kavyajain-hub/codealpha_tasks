import torch
import torch.nn as nn
import torch.nn.functional as F

class MNISTCNN(nn.Module):
    def __init__(self):
        super(MNISTCNN, self).__init__()
        # First Conv layer: 1 input channel (grayscale), 32 output channels, 3x3 kernel
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        
        # Second Conv layer: 32 input channels, 64 output channels, 3x3 kernel
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        # Max pooling layer (2x2)
        self.pool = nn.MaxPool2d(2, 2)
        
        # Dropout layers to prevent overfitting
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        
        # Fully connected layers
        # Size reduction: 28x28 -> MaxPool(14x14) -> MaxPool(7x7)
        # Linear input size: 64 channels * 7 * 7 = 3136
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        # Input shape: [B, 1, 28, 28]
        x = self.pool(F.relu(self.bn1(self.conv1(x))))  # Output shape: [B, 32, 14, 14]
        x = self.pool(F.relu(self.bn2(self.conv2(x))))  # Output shape: [B, 64, 7, 7]
        x = self.dropout1(x)
        
        # Flatten
        x = x.view(-1, 64 * 7 * 7)
        
        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        return x

if __name__ == "__main__":
    # Test model shape consistency
    model = MNISTCNN()
    test_tensor = torch.randn(1, 1, 28, 28)
    output = model(test_tensor)
    print("Model initialized successfully!")
    print(f"Input shape:  {test_tensor.shape}")
    print(f"Output shape: {output.shape}")  # Should be [1, 10]
