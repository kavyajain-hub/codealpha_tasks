import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from src.dataset import get_dataloaders
from src.model import MNISTCNN

def predict_random_image():
    base_dir = os.path.dirname(__file__)
    data_dir = os.path.join(base_dir, "data")
    model_path = os.path.join(base_dir, "models", "mnist_cnn.pth")
    plots_dir = os.path.join(base_dir, "plots")
    
    if not os.path.exists(model_path):
        print(f"Model file {model_path} not found. Please run main.py first.")
        return
        
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load dataset
    _, test_loader, _, test_ds = get_dataloaders(data_dir=data_dir)
    
    # Initialize and load model
    model = MNISTCNN()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    # Pick a random image
    np.random.seed(None) # Truly random
    idx = np.random.randint(len(test_ds))
    image, label = test_ds[idx]
    
    # Inference
    input_tensor = image.unsqueeze(0).to(device) # Add batch dimension [1, 1, 28, 28]
    with torch.no_grad():
        output = model(input_tensor)
        probs = torch.softmax(output, dim=1).cpu().numpy()[0]
        pred = np.argmax(probs)
        
    print(f"\nTarget Index: {idx}")
    print(f"True Label: {label}")
    print(f"Predicted:  {pred} with confidence {probs[pred]*100:.2f}%")
    
    # Plotting
    plt.figure(figsize=(6, 5))
    # Denormalize
    img_np = image.squeeze().numpy() * 0.3081 + 0.1307
    img_np = np.clip(img_np, 0, 1)
    
    plt.imshow(img_np, cmap='gray')
    color = 'green' if pred == label else 'red'
    plt.title(f"True: {label} | Pred: {pred} ({probs[pred]*100:.2f}%)", color=color, fontsize=14)
    plt.axis('off')
    
    # Save prediction visualization
    os.makedirs(plots_dir, exist_ok=True)
    save_path = os.path.join(plots_dir, "single_prediction.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved prediction image to: {save_path}")

if __name__ == "__main__":
    predict_random_image()
