import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def get_dataloaders(data_dir="./data", batch_size=64, num_workers=0):
    # Create data directory if not exists
    os.makedirs(data_dir, exist_ok=True)
    
    # MNIST normalization parameters
    # Mean: 0.1307, Std: 0.3081
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    # Download and load training dataset
    train_dataset = datasets.MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transform
    )
    
    # Download and load test dataset
    test_dataset = datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )
    
    return train_loader, test_loader, train_dataset, test_dataset

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(__file__))
    train_loader, test_loader, train_ds, test_ds = get_dataloaders(os.path.join(base_dir, "data"))
    print("MNIST Dataset loaded successfully!")
    print(f"Number of training samples: {len(train_ds)}")
    print(f"Number of testing samples:  {len(test_ds)}")
    
    # Get a batch
    images, labels = next(iter(train_loader))
    print(f"Batch image shape: {images.shape}")  # Should be [batch_size, 1, 28, 28]
    print(f"Batch label shape: {labels.shape}")  # Should be [batch_size]
