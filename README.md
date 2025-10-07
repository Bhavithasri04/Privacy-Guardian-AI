# Privacy-Guardian AI: Balancing Accuracy and Privacy in Deep Learning

This project provides a practical exploration into the field of Privacy-Preserving Machine Learning (PPML), specifically focusing on the implementation of Differential Privacy (DP) for image classification. Using the popular MNIST dataset, we train Convolutional Neural Networks (CNNs) and analyze the inherent trade-off between model accuracy and the strength of privacy guarantees.

The entire workflow, from hyperparameter tuning to privacy analysis and result visualization, is contained within a single, reproducible Python script powered by PyTorch and Google's Opacus library.

## Project Overview

The core objective is to answer the question: **"How much model accuracy do we sacrifice to achieve a certain level of privacy?"**

To do this, we conduct a series of experiments:
1.  **Hyperparameter Tuning:** We first find the optimal learning rate and batch size for a baseline CNN model to ensure a fair comparison.
2.  **Baseline Performance:** We establish non-private accuracy benchmarks using both a simple and a more advanced CNN architecture.
3.  **Differentially Private Training:** We integrate the Opacus `PrivacyEngine` to train the simple CNN with varying levels of privacy noise.
4.  **Analysis & Visualization:** We systematically measure the impact of different privacy parameters (noise multiplier, gradient clipping norm) on the model's test accuracy and its privacy budget, quantified by epsilon ($\epsilon$). The results are then summarized and plotted to visualize the trade-off.

---

## Results: The Privacy-Accuracy Trade-off

Our experiments clearly demonstrate that stronger privacy guarantees (achieved by adding more noise) lead to a decrease in model accuracy. The key metric for privacy in this context is **Epsilon ($\epsilon$)**, where a *lower* epsilon signifies *stronger* privacy.

The graph below visualizes this relationship. The red dashed line represents the accuracy of the non-private baseline model. As epsilon decreases (moving left on the first chart) or as the noise multiplier increases (moving right on the second chart), the model's accuracy drops, quantifying the cost of privacy.

*(Note: You would typically embed an image here by adding `![Privacy vs. Accuracy Trade-off](privacy_accuracy_tradeoff.png)` after uploading the image to your repository.)*

### Summary of Findings

| Model / Privacy Setting | Accuracy (%) | Epsilon ($\epsilon$) | Notes |
| :--- | :---: | :---: | :--- |
| **Non-Private Baseline (SimpleCNN)** | **98.49%** | - | Benchmark performance with optimal hyperparameters. |
| **Non-Private Advanced (AdvancedCNN)** | **99.11%** | - | Higher capacity model, better accuracy. |
| **Private Model (Noise=1.1, Norm=1.0)** | **95.21%** | 1.13 | Strong privacy, noticeable accuracy drop. |
| **Private Model (Noise=0.9, Norm=1.0)**| **96.48%** | 1.34 | Moderate privacy, better accuracy. |
| **Private Model (Noise=0.7, Norm=1.5)**| **97.02%** | 1.70 | Weaker privacy, accuracy is closer to baseline. |

*(Note: The exact accuracy and epsilon values may vary slightly on different runs due to the stochastic nature of model training and data augmentation.)*

---

## How to Run This Project

### 1. Prerequisites
You need Python 3 and the following libraries installed:
* `torch` & `torchvision`
* `opacus`
* `tqdm`
* `pandas`
* `matplotlib`
* `google-colab` (if running in Google Colab)

### 2. Installation
You can install all required libraries with a single command:
```bash
pip install torch torchvision opacus tqdm pandas matplotlib -q
