# Self-Pruning Neural Network with L1 Regularization

This project implements a self-pruning feed-forward neural network for CIFAR-10 image classification using PyTorch. The network automatically prunes unnecessary weights during training through a gating mechanism combined with L1 regularization.

## Features

- Custom `PrunableLinear` layer with learnable gate scores
- L1 regularization on gate values to encourage sparsity
- Automatic weight pruning during training
- Evaluation of sparsity levels and classification accuracy

## Project Structure

```
self_pruning_nn/
├── notebooks/
│   └── self_pruning_nn.ipynb  # Complete implementation and experiments
├── data/                     # CIFAR-10 dataset (downloaded automatically)
├── requirements.txt          # Python dependencies
└── README.md                # This file
```

## Installation

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the Jupyter notebook `notebooks/self_pruning_nn.ipynb` which contains:
- Environment setup
- Data loading
- Model training with different λ values
- Evaluation and visualization
- Results comparison

## Key Components

### PrunableLinear Layer
- Contains weight, bias, and gate_scores parameters
- Applies sigmoid to gate_scores for gating
- Prunes weights by element-wise multiplication

### Loss Function
- Total Loss = CrossEntropy Loss + λ × Sparsity Loss
- Sparsity Loss = sum of all gate values

### Training
- Uses Adam optimizer
- Trains on CIFAR-10 dataset
- Monitors both accuracy and sparsity

## Results

The notebook will generate:
- Table comparing λ values, test accuracy, and sparsity percentage
- Histogram plot of gate value distributions
- **All outputs saved as images in the `outputs/` directory**:
  - `gate_distribution_untrained.png` - Initial gate distribution
  - `gate_distribution_lambda_[X]_[value].png` - Gate distributions for each λ
  - `results_table.png` - Results table as image

## Insight

By applying L1 regularization to the sigmoid gates, the network learns to keep only the most important connections, resulting in an efficient and compressed model that maintains classification performance.