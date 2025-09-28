# CNN Experiment and Analysis: MNIST Classification

## 📊 Executive Summary

This project presents a comprehensive analysis of three Convolutional Neural Network (CNN) architectures for MNIST digit classification, progressively optimizing from a 50K parameter baseline to a highly efficient 6,918 parameter model. The final model (Model 3) achieves **99.44% test accuracy** with only **6,918 parameters**, demonstrating that architectural depth and proper training techniques can outperform parameter-heavy approaches.

### Key Findings
- **Model 1**: 48,922 parameters → 99.27% test accuracy (baseline)
- **Model 2**: 8,682 parameters → 98.90% test accuracy (size optimization)
- **🏆 Model 3**: 6,918 parameters → **99.44% test accuracy** (optimal architecture)

**Final Result**: A compact CNN with fewer than 8K parameters achieving >99.4% test accuracy on MNIST, proving that depth matters more than parameter count when properly designed.

---

## 🎯 Project Overview

This repository contains three progressive CNN experiments designed to optimize model efficiency while maintaining high accuracy on the MNIST dataset. Each model iteration focused on different optimization strategies, ultimately achieving superior performance with minimal parameters.

### Dataset
- **MNIST**: 28×28 grayscale images of handwritten digits (0-9)
- **Training set**: 60,000 images
- **Test set**: 10,000 images

---

## 🔬 Experiment Details

### Model 1: Baseline Architecture (50K Parameters)

**Objective**: Establish a full setup baseline model with approximately 50K parameters.

**Results**:
- **Parameters**: 48,922
- **Training Accuracy**: 99.81%
- **Test Accuracy**: 99.27%
- **Train-Test Gap**: ~0.54%

**Analysis**: 
Despite the higher parameter count, the model achieved strong performance with minimal overfitting (train-test gap of only ~0.5%). The network proved slightly over-parameterized for the MNIST task but maintained excellent generalization. The excess parameters, while making the model heavier than intended, did not lead to significant overfitting. This baseline demonstrated that even with substantial parameters, proper training can maintain good generalization.

**Key Insights**:
- High parameter count doesn't necessarily lead to overfitting with proper training
- Minimal train-test gap indicates good generalization
- Model serves as effective baseline for optimization experiments

---

### Model 2: Size Optimization (Layer Reduction & Regularization)

**Objective**: Reduce model size through layer optimization, max pooling, and regularization while maintaining performance.

**Results**:
- **Parameters**: 8,682 (82% reduction from Model 1)
- **Training Accuracy**: 99.21%
- **Test Accuracy**: 98.90%
- **Train-Test Gap**: ~0.31%
- **Training Epochs**: 15

**Architecture Improvements**:
- Layer optimization techniques
- Aggressive downsampling with max pooling
- Global average pooling implementation
- Enhanced regularization strategies

**Analysis**:
The updated architecture successfully reduced parameter count to ~8.7K through strategic layer optimization and aggressive downsampling. The performance impact was minimal (0.37% test accuracy drop) considering the dramatic 82% parameter reduction. The smaller train-test gap (0.31%) indicates even better generalization than the baseline model.

**Key Insights**:
- Aggressive parameter reduction possible with minimal performance loss
- Max pooling and global average pooling effective for size optimization
- Better generalization with smaller, more efficient architectures

---

### Model 3: Optimal Compact Architecture (6.9K Parameters) ⭐

**Objective**: Design a compact CNN with fewer than 8K parameters achieving >99.4% test accuracy on MNIST within ~15 epochs.

**Results**:
- **Parameters**: 6,918 (86% reduction from Model 1, 20% reduction from Model 2)
- **Training Accuracy**: 98.72%
- **Test Accuracy**: **99.44%** (highest achieved)
- **Train-Test Gap**: ~0.72%
- **Training Epochs**: ~15

**Architecture Innovation**:
- **Multi-conv blocks**: 3-block CNN with Christmas tree structure
- **Depth over width**: Proving depth matters more than parameter count
- **Optimized training setup**: AdamW optimizer with cosine annealing
- **Advanced techniques**: BatchNorm, light dropout, data augmentation

**Training Configuration**:
- **Optimizer**: AdamW (lr=0.0015, weight_decay=1e-4)
- **Scheduler**: Cosine annealing
- **Regularization**: BatchNorm + light dropout
- **Data Augmentation**: Optimized augmentation strategy

**🏆 Final Analysis - Key Breakthrough**:
The most significant finding is that **multi-conv blocks outperform single-conv architectures**, demonstrating that **depth matters more than parameter count** when properly designed. The 3-block CNN with Christmas tree structure achieved the highest test accuracy (99.44%) while using the fewest parameters (6,918).

**Critical Success Factors**:
1. **Architectural Depth**: Multi-conv blocks provide better feature learning
2. **Christmas Tree Structure**: Progressive feature extraction
3. **Optimized Training**: AdamW with cosine annealing ensures stable convergence
4. **Proper Regularization**: BatchNorm and light dropout prevent overfitting
5. **Data Augmentation**: Enhances generalization without parameter increase

---

## 📁 Repository Structure

```
session6/
├── Model1.ipynb          # Baseline model experiment (Jupyter)
├── Model1.py             # Baseline model implementation (Python)
├── Model2.ipynb          # Size optimization experiment (Jupyter)
├── Model2.py             # Size optimization implementation (Python)
├── Model3.ipynb          # Optimal compact architecture (Jupyter)
├── Model3.py             # Final optimal model implementation (Python)
└── README.md             # This documentation
```

## 🚀 Getting Started

### Prerequisites
- Python 3.7+
- PyTorch
- NumPy
- Matplotlib
- Jupyter Notebook

### Installation
```bash
# Clone the repository
git clone <repository-url>
cd session6

# Install dependencies
pip install torch torchvision numpy matplotlib jupyter
```

### Running Experiments
Each model can be run independently:

```bash
# Run baseline model
python Model1.py

# Run optimized model
python Model2.py

# Run final optimal model
python Model3.py
```

Or explore the interactive notebooks:
```bash
jupyter notebook Model1.ipynb  # Baseline analysis
jupyter notebook Model2.ipynb  # Size optimization
jupyter notebook Model3.ipynb  # Final optimal architecture
```

## 📈 Performance Comparison

| Model | Parameters | Train Accuracy | Test Accuracy | Train-Test Gap | Efficiency Score* |
|-------|------------|----------------|---------------|----------------|-------------------|
| Model 1 | 48,922 | 99.81% | 99.27% | 0.54% | 2.03 |
| Model 2 | 8,682 | 99.21% | 98.90% | 0.31% | 11.39 |
| **Model 3** | **6,918** | **98.72%** | **99.44%** | **0.72%** | **14.38** |

*Efficiency Score = Test Accuracy / (Parameters / 1000)

## 🎯 Key Takeaways

1. **Depth Over Width**: Multi-conv blocks with proper depth significantly outperform wide, shallow architectures
2. **Parameter Efficiency**: Model 3 achieves the highest accuracy with the fewest parameters
3. **Architecture Matters**: The Christmas tree structure proves optimal for compact CNNs
4. **Training Optimization**: AdamW with cosine annealing and proper regularization crucial for performance
5. **Generalization**: Smaller, well-designed models can achieve better generalization than larger counterparts

## 🔬 Technical Insights

### Why Model 3 Succeeded
- **Multi-conv blocks**: Enable hierarchical feature learning
- **Christmas tree structure**: Progressive feature refinement
- **Optimized training**: AdamW + cosine annealing for stable convergence
- **Smart regularization**: BatchNorm + light dropout balance
- **Data augmentation**: Enhanced generalization without complexity increase

### Lessons Learned
- Parameter count alone doesn't determine model capability
- Architectural depth with proper design beats parameter-heavy approaches
- Training optimization is as important as architecture design
- Smaller models can achieve superior performance with right techniques

## 📚 Future Work

- Extend analysis to more complex datasets (CIFAR-10, ImageNet)
- Explore different architectural patterns for compact CNNs
- Investigate quantization and pruning techniques
- Analyze computational efficiency and inference speed

---

**Final Result**: Model 3 represents the optimal balance of efficiency and performance, achieving 99.44% test accuracy with only 6,918 parameters, proving that intelligent architecture design and training optimization can outperform parameter-heavy approaches.
