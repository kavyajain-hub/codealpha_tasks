# Task 3: Handwritten Character Recognition

This project implements a Deep Learning Convolutional Neural Network (CNN) in PyTorch to identify handwritten digits (0–9) using the classic MNIST dataset.

## Project Structure

```text
Task3_Handwritten_Character_Recognition/
├── data/                         # Contains downloaded MNIST raw files
├── models/
│   └── mnist_cnn.pth             # Trained PyTorch CNN model weights (state dict)
├── plots/
│   ├── training_history.png      # Epoch-wise train/val loss & accuracy curves
│   ├── confusion_matrix.png      # Heatmap of actual vs. predicted labels
│   ├── sample_predictions.png    # Grid showing test predictions and confidence
│   └── single_prediction.png     # Single prediction run sample
├── src/
│   ├── dataset.py                # PyTorch DataLoader and Transforms
│   ├── model.py                  # PyTorch CNN architecture
│   ├── train.py                  # PyTorch model training and validation loops
│   └── evaluate.py               # Model evaluation, matrix generation, and plotting
├── main.py                       # Orchestrator to run the entire training pipeline
├── predict.py                    # Inference script to run prediction on a random image
└── README.md                     # This documentation file
```

## Model Architecture

The model is built using PyTorch's `nn.Module` with the following structure:
1. **Convolutional Layer 1**: 1 input channel (grayscale), 32 output channels, 3x3 kernel size, padding of 1.
2. **Batch Normalization 1**: Normalises features to improve stability and convergence.
3. **Activation Function**: ReLU.
4. **Max Pooling 1**: 2x2 kernel size, stride 2 (reduces size from 28x28 to 14x14).
5. **Convolutional Layer 2**: 32 input channels, 64 output channels, 3x3 kernel size, padding of 1.
6. **Batch Normalization 2**: Feature normalisation.
7. **Activation Function**: ReLU.
8. **Max Pooling 2**: 2x2 kernel size, stride 2 (reduces size from 14x14 to 7x7).
9. **Regularization (Dropout 1)**: 25% drop rate to prevent overfitting.
10. **Flatten**: Transforms the 3D tensor (`64 x 7 x 7 = 3136` elements) to a 1D tensor.
11. **Fully Connected Layer 1**: Dense projection to 128 units, followed by ReLU.
12. **Regularization (Dropout 2)**: 50% drop rate.
13. **Fully Connected Layer 2 (Output)**: 10 units representing the output logits for classes 0 to 9.

## Training Configuration
- **Optimizer**: Adam (learning rate = 0.001)
- **Loss Function**: Cross-Entropy Loss
- **Batch Size**: 64
- **Epochs**: 4

## Performance Metrics

After training for 4 epochs, the model achieved:
- **Test Accuracy**: **99.08%**
- **Test Loss**: ~0.03

Visual plots representing the training progress, classification confusion matrix, and prediction grids are located under the `plots/` directory.

## Execution

### Run Training Pipeline
To download the dataset, train the network, and save evaluation metrics and plots:
```bash
python main.py
```

### Run Inference
To load the model and make a prediction on a random test digit:
```bash
python predict.py
```
This saves a visual verification plot to `plots/single_prediction.png` showing the test image and classification confidence.
