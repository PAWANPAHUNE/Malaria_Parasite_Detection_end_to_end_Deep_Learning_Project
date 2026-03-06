# Malaria Parasite Detection — End-to-End Deep Learning Project

## Overview

This project presents a comprehensive, end-to-end implementation of a deep learning pipeline for the detection of malaria parasites in cell images. Using the TensorFlow Datasets malaria dataset, the project spans the full model development lifecycle — from raw data ingestion and preprocessing through model architecture design, training, evaluation, and experiment tracking in a production-oriented MLOps environment.

The primary objective is to build a robust binary classification system capable of distinguishing between parasitized and uninfected blood cell images with high diagnostic accuracy. The project is structured to reflect industry-standard practices in deep learning engineering and serves as a reference implementation for applied computer vision in the medical imaging domain.

---

## Project Structure

```
Malaria_Parasite_Detection/
├── experiments.py               # Core training and experimentation script
├── saved_models/                # Persisted model checkpoints and final weights
├── logs/                        # TensorBoard logs and training histories
├── data/                        # Preprocessed data artifacts (if applicable)
└── README.md
```

---

## Dataset

- **Source**: TensorFlow Datasets — `malaria`
- **Total Samples**: 27,558 cell images
- **Classes**: Parasitized, Uninfected (binary classification)
- **Split**: 80% training / 10% validation / 10% test
- **Preprocessing**: Resize to 224x224, normalization to [0, 1]

---

## Technical Scope

### 1. Neural Network Foundations with TensorFlow
- Task formulation and problem framing for supervised classification
- Data ingestion, pipeline construction, and train/val/test splitting
- Linear regression as a baseline model for car price prediction
- Loss function design, optimizer configuration, and gradient-based training
- Performance measurement, validation strategy, and corrective diagnostics

### 2. Convolutional Neural Networks for Malaria Diagnosis
- Data visualization and exploratory analysis of cell image distributions
- Preprocessing pipeline using `tf.data` with batching, shuffling, and prefetching
- Theoretical foundations of convolutional neural networks — receptive fields, feature maps, pooling
- LeNet-inspired architecture implementation with BatchNormalization and ReLU activations
- Binary cross-entropy loss formulation for two-class classification
- Model training, evaluation on held-out test data, and persistence to Google Drive

### 3. Advanced Model Architectures
- **Functional API**: Construction of non-sequential computation graphs supporting skip connections, multi-input and multi-output architectures
- **Model Subclassing**: Custom model classes via `tf.keras.Model` for full architectural control
- **Custom Layers**: Implementation of bespoke layer logic with trainable parameters

### 4. Classification Model Evaluation
- Precision, recall, and accuracy — definitions, trade-offs, and contextual interpretation in medical diagnostics
- Confusion matrix analysis for false positive and false negative profiling
- ROC curve generation and AUC scoring for threshold-independent performance assessment

### 5. Performance Optimization
- TensorFlow Callbacks — early stopping, reduce-on-plateau, and custom callback design
- Learning rate scheduling strategies — step decay, exponential decay, cosine annealing
- Model checkpointing for best-weight preservation across training epochs
- Diagnosing and mitigating overfitting and underfitting through regularization techniques

### 6. Data Augmentation
- Augmentation using `tf.image` and Keras preprocessing layers
- Mixup augmentation — interpolation-based sample synthesis
- CutMix augmentation — patch-based label mixing for improved generalization
- Albumentations integration for advanced augmentation pipelines

### 7. Advanced TensorFlow
- Custom loss functions and evaluation metrics via `tf.keras`
- Eager execution versus graph mode — performance implications and debugging considerations
- Custom training loops with `tf.GradientTape` for fine-grained control over the optimization process

### 8. TensorBoard Integration
- Scalar logging for loss and accuracy across training epochs
- Computation graph visualization for architecture inspection
- Hyperparameter comparison across experimental runs
- Profiling and performance bottleneck identification

### 9. MLOps with Weights and Biases
- Experiment tracking — logging hyperparameters, metrics, and artifacts per run
- Hyperparameter tuning via W&B Sweeps with Bayesian and grid search strategies
- Dataset versioning for reproducible data pipelines
- Model versioning and artifact registry for deployment-ready model management

---

## Model Architecture

The primary model is a modified LeNet-5 architecture adapted for binary classification on 224x224 RGB input:

```
Input (224, 224, 3)
Conv2D(6, kernel_size=3, activation=relu)
BatchNormalization
MaxPool2D(2, 2)
Conv2D(16, kernel_size=5, activation=relu)
BatchNormalization
MaxPool2D(2, 2)
Flatten
Dense(100, activation=relu)
BatchNormalization
Dense(10, activation=relu)
Dense(1, activation=sigmoid)
```

- **Optimizer**: Adam (lr=0.001)
- **Loss**: Binary Cross-Entropy
- **Metrics**: Accuracy, Precision, Recall, AUC

---

## Environment and Dependencies

```bash
pip install tensorflow tensorflow-datasets numpy matplotlib
pip install wandb albumentations
```

**Runtime**: Google Colab with GPU acceleration (T4/A100) connected via VS Code Remote

**Python**: 3.9+

**TensorFlow**: 2.x

---

## Saving and Loading Models

Models are persisted in HDF5 format and stored in Google Drive for session persistence across Colab runtimes:

```python
# Save
lenet_model.save('/content/drive/MyDrive/saved_models/lenet_model.h5')

# Load
model = tf.keras.models.load_model('/content/drive/MyDrive/saved_models/lenet_model.h5')
```

---

## Results

| Metric    | Value  |
|-----------|--------|
| Accuracy  | ~94%   |
| Precision | TBD    |
| Recall    | TBD    |
| AUC       | TBD    |

Results are logged per experiment run via Weights and Biases for full reproducibility.

---