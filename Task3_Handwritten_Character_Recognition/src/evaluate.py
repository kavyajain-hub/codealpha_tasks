import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

def get_predictions(model, dataloader, device):
    model.eval()
    all_preds = []
    all_targets = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
            
    return np.array(all_preds), np.array(all_targets), np.array(all_probs)

def plot_training_history(history, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss plot
    ax1.plot(epochs, history['train_loss'], 'o-', label='Train Loss', color='#e74c3c')
    ax1.plot(epochs, history['val_loss'], 's-', label='Validation Loss', color='#2980b9')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training & Validation Loss')
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.5)
    
    # Accuracy plot
    ax2.plot(epochs, history['train_acc'], 'o-', label='Train Accuracy', color='#2ecc71')
    ax2.plot(epochs, history['val_acc'], 's-', label='Validation Accuracy', color='#9b59b6')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Training & Validation Accuracy')
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Training history plot saved to: {save_path}")

def plot_confusion_matrix(targets, preds, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    cm = confusion_matrix(targets, preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=list(range(10)), yticklabels=list(range(10)))
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Confusion matrix plot saved to: {save_path}")

def plot_sample_predictions(test_dataset, preds, targets, probs, save_path, num_samples=16):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Find random sample indices
    np.random.seed(42)
    indices = np.random.choice(len(test_dataset), num_samples, replace=False)
    
    cols = int(np.sqrt(num_samples))
    rows = num_samples // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(10, 10))
    axes = axes.flatten()
    
    for idx, sample_idx in enumerate(indices):
        image, _ = test_dataset[sample_idx]
        pred_label = preds[sample_idx]
        true_label = targets[sample_idx]
        confidence = probs[sample_idx][pred_label] * 100
        
        # Denormalize image for plotting (from MNIST transform)
        # transform used: Normalize((0.1307,), (0.3081,))
        img_np = image.squeeze().numpy() * 0.3081 + 0.1307
        img_np = np.clip(img_np, 0, 1)
        
        axes[idx].imshow(img_np, cmap='gray')
        
        color = 'green' if pred_label == true_label else 'red'
        axes[idx].set_title(f"Pred: {pred_label} ({confidence:.1f}%)\nTrue: {true_label}", color=color)
        axes[idx].axis('off')
        
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Sample predictions plot saved to: {save_path}")

def generate_evaluation_report(targets, preds):
    print("\n==================== CNN MNIST Evaluation ====================")
    accuracy = np.mean(targets == preds)
    print(f"Overall Test Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(targets, preds, digits=4))
