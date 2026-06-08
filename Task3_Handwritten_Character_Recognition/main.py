import os
import sys
import torch

# Add src directory to sys path
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from src.dataset import get_dataloaders
from src.model import MNISTCNN
from src.train import run_training
from src.evaluate import (
    get_predictions, plot_training_history, 
    plot_confusion_matrix, plot_sample_predictions, 
    generate_evaluation_report
)

def main():
    base_dir = os.path.dirname(__file__)
    data_dir = os.path.join(base_dir, "data")
    models_dir = os.path.join(base_dir, "models")
    plots_dir = os.path.join(base_dir, "plots")
    
    # Ensure directories exist
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device selected: {device}")
    
    # 1. Load Data
    print("\n--- Step 1: Loading MNIST dataset ---")
    train_loader, test_loader, train_ds, test_ds = get_dataloaders(data_dir=data_dir, batch_size=64)
    print("Data load complete.")
    
    # 2. Instantiate Model
    model = MNISTCNN()
    
    # 3. Train
    print("\n--- Step 2: Training CNN ---")
    epochs = 4 # 4 epochs is more than enough to get > 98% accuracy
    history = run_training(model, train_loader, test_loader, epochs=epochs, lr=0.001, device=device)
    
    # Save Model Weights
    model_path = os.path.join(models_dir, "mnist_cnn.pth")
    torch.save(model.state_dict(), model_path)
    print(f"\nTrained weights successfully saved to: {model_path}")
    
    # 4. Evaluate
    print("\n--- Step 3: Evaluating model on Test Set ---")
    preds, targets, probs = get_predictions(model, test_loader, device)
    
    # Generate metric reports
    generate_evaluation_report(targets, preds)
    
    # Generate and save plots
    print("\n--- Step 4: Generating performance visualization plots ---")
    plot_training_history(history, os.path.join(plots_dir, "training_history.png"))
    plot_confusion_matrix(targets, preds, os.path.join(plots_dir, "confusion_matrix.png"))
    plot_sample_predictions(test_ds, preds, targets, probs, os.path.join(plots_dir, "sample_predictions.png"))
    
    print("\nTask 3 pipeline finished successfully!")

if __name__ == "__main__":
    main()
