# Phishing URL Detection using Character-Level CNN and Conformal Prediction

## Overview
This project implements a deep learning-based phishing URL detection system using an enhanced **Character-level Convolutional Neural Network (CharCNN)**. The model learns URL patterns directly from raw URL strings using character-level representations, without relying on manually engineered lexical, host, or domain features.

A **Split Conformal Prediction (CP)** layer is integrated on top of the classifier to provide formal, distribution-free coverage guarantees and to quantify prediction reliability — allowing the system to abstain when neither class is sufficiently supported.

On the held-out Custom test set, the model achieves a **98.81% F1-score**, a 7.65-percentage-point improvement over the X-PHIDE (XGBoost) baseline, while the conformal layer achieves empirical coverage of **89.75%** at a target of 90% ($\alpha = 0.1$).

## Features
- Character-level URL encoding (vocabulary size 82; max sequence length 300)
- Multi-scale CNN feature extraction with five parallel kernel sizes (3, 5, 7, 9, 11)
- Raw URL classification without handcrafted features
- Binary phishing URL detection
- Split Conformal Prediction for uncertainty estimation and selective prediction
- Cross-dataset (zero-shot) evaluation across four datasets
- Domain-shift detection via empirical coverage degradation

## Project Structure
```
url_based_phishing_detection/
│
├── article/
│   ├── phishing_charcnn_conformal.tex   # Full paper (IEEEtran)
│   └── images/
│       ├── diagram.png                  # Pipeline overview figure
│       ├── app.png                      # Interactive UI screenshot
│       ├── result.png                   # Detailed output example
│       ├── f1-score.PNG                 # F1-score comparison chart
│       └── roc_auc_curve.png            # ROC-AUC curves
│
├── models/
│   └── char_cnn.pt                      # Trained CharCNN model
│
├── data/
│   ├── best_latest_dataset_extended.csv        # Custom dataset (train/calibration/test)
│   ├── grembedding_features_extended.csv       # GramBeddings (zero-shot)
│   ├── phiusill_test_enhanced_features.csv     # PhiUSIIL (zero-shot)
│   └── LegitPhish_clean.csv                    # LegitPhish (zero-shot)
│
├── outputs/
│   └── result.txt                             # Evaluation results
│
├── src/
│   ├── char_cnn.py               # Train the CharCNN model
│   ├── split_cp.py               # Implement Split Conformal Prediction
│   ├── leakage_check.py          # Remove overlapping URLs from LegitPhish
│   ├── app.py                    # Interactive UI for URL analysis
│   ├── run_metrics.py            # Generate evaluation metrics after training
│   └── metrics.py                # Define evaluation metrics
│
├── requirements.txt
└── README.md
```

## Model Architecture
The proposed three-phase pipeline (see `article/images/diagram.png` for the full diagram):

```
Raw URL
  |
  v
Character Mapping (vocab size 82) + Padding/Truncation to length 300
  |
  v
Character Embedding Layer (300 x 32)
  |
  v
Parallel 1D Convolutional Layers (kernels: 3, 5, 7, 9, 11 | 128 filters each)
  |
  v
Global Max-Pooling per branch -> Concatenate (640-dim feature vector)
  |
  v
Fully Connected Layer (640 -> 64, ReLU) + Dropout (0.3)
  |
  v
Fully Connected Layer (64 -> 1) + Sigmoid
  |
  v
Phishing Probability
  |
  v
Split Conformal Prediction Layer (post-hoc)
  - Non-conformity score: s(x,y) = 1 - P(Y=y|X=x)
  - Threshold q calibrated as the 0.9-quantile on the calibration split
  - Prediction sets: singleton (accept) or empty (abstain)
  |
  v
Prediction Set (singleton / empty) + Coverage Guarantee
```

## Dataset Format
The dataset should contain:

| Column | Description |
|--------|-------------|
| url | URL string |
| phishing | Binary label (0 = benign, 1 = phishing) |

Example:

| url | phishing |
|-----|----------|
| https://google.com | 0 |
| https://secure-login-example.com | 1 |

### Datasets Used in the Paper
| Dataset | Role | Size |
|---------|------|------|
| Custom | Train (70%) / Calibration (15%) / Test (15%) | 75,738 URLs |
| PhiUSIIL | Zero-shot cross-dataset evaluation | 47,103 URLs (evaluation subset) |
| GramBeddings | Zero-shot cross-dataset evaluation | 639,723 URLs |
| LegitPhish | Zero-shot cross-dataset evaluation (leakage-filtered) | 98,815 URLs |

## Installation

Install dependencies:
```bash
pip install -r requirements.txt
```

### Requirements
```
torch==2.5.1
numpy==2.1.3
pandas==2.2.3
scikit-learn==1.6.1
matplotlib==3.10.0
tqdm==4.67.1
```

## Model Configuration
Parameters used in the paper:

| Parameter | Value |
|-----------|-------|
| Maximum URL Length | 300 |
| Vocabulary Size | 82 |
| Batch Size | 256 |
| Epochs | 8 |
| Learning Rate | 0.001 |
| Embedding Dimension | 32 |
| CNN Filters per Branch | 128 |
| Kernel Sizes | 3, 5, 7, 9, 11 |
| Hidden Layer Dimension | 64 |
| Dropout Rate | 0.3 |
| Target Miscoverage ($\alpha$) | 0.1 (90% target coverage) |

## Conformal Prediction
The Split Conformal Prediction module adds uncertainty estimation to the classifier using a **probability-based non-conformity score**:

$$s(x,y) = 1 - P(Y=y|X=x)$$

Instead of only producing a single prediction:
```
Prediction: phishing
```

the model outputs a calibrated prediction set:
```
Prediction Set: {phishing}          # confident, accepted automatically
Prediction Set: {}                  # abstention (neither class sufficiently supported)
```

The system produces **only singleton or empty prediction sets** (0% ambiguity rate across all datasets) because with $q=0.009786$, the conditions for accepting both classes cannot hold simultaneously.

Coverage serves as a practical reliability indicator: coverage near 90% suggests in-distribution trustworthiness, while coverage below ~60% signals major domain mismatch and should trigger manual review.

## Results Summary

| Dataset | Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---------|-------|----------|-----------|--------|----------|---------|
| Custom (held-out) | X-PHIDE | 90.72% | 88.00% | 94.56% | 91.16% | 97.50% |
| Custom (held-out) | **CharCNN + CP (ours)** | **98.79%** | **98.61%** | **99.01%** | **98.81%** | **99.87%** |
| GramBeddings (zero-shot) | X-PHIDE | 70.65% | 67.31% | 80.35% | 73.25% | 74.98%* |
| GramBeddings (zero-shot) | **CharCNN + CP (ours)** | 64.98% | 59.23% | **96.16%** | 73.31% | **86.61%** |
| PhiUSIIL (zero-shot) | X-PHIDE | 72.16% | 65.48% | 73.76% | 69.37% | 79.96%* |
| PhiUSIIL (zero-shot) | **CharCNN + CP (ours)** | **98.77%** | **99.92%** | **97.20%** | **98.54%** | **99.64%** |
| LegitPhish (zero-shot) | X-PHIDE | N/A | N/A | N/A | N/A | N/A |
| LegitPhish (zero-shot) | **CharCNN + CP (ours)** | **99.62%** | **99.86%** | **99.54%** | **99.70%** | **99.95%** |

*ROC-AUC for X-PHIDE on zero-shot datasets is estimated from the operating threshold reported in the original study rather than a full threshold sweep.*

### Conformal Coverage by Dataset

| Dataset | Coverage | Empty Rate | Singleton Accuracy | Interpretation |
|---------|----------|-----------|---------------------|-----------------|
| Custom | 89.75% | 10.02% | 99.75% | In-distribution (meets target) |
| LegitPhish | 83.49% | 16.48% | 99.96% | Slight domain shift |
| PhiUSIIL | 61.49% | 38.36% | 99.76% | Significant domain shift |
| GramBeddings | 51.59% | 30.37% | 74.10% | Major domain shift |

## Evaluation Metrics
The model is evaluated using:
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

Additional conformal prediction (CP) evaluation:
- Coverage (target $\geq 90\%$)
- Average prediction set size
- Singleton rate
- Abstention rate (non-singleton predictions)
- Ambiguity rate (doubleton sets) — **0% across all datasets**
- Empty rate (abstention)
- Accuracy restricted to singleton predictions

## Limitations
- Performance and coverage on GramBeddings remain lower than on the other three datasets, indicating that the learned representation does not generalize uniformly to all URL populations.
- The formal coverage guarantee of Conformal Prediction relies on the exchangeability assumption between calibration and test data; empirical coverage on external, zero-shot datasets should be interpreted as a reliability assessment rather than a universal guarantee.
- The current probability-based nonconformity score produces only singleton or empty prediction sets, preventing the system from distinguishing between ambiguous probabilities and out-of-distribution examples.

## Future Improvements
- Adaptive or class-conditional conformal methods
- Richer nonconformity scores (e.g., novelty-aware using k-NN in embedding space)
- Explicit out-of-distribution (OOD) detection
- Ensemble architectures combining character-level representations with complementary handcrafted or Transformer-based URL features
- Adversarial and robustness-oriented training strategies
- Delayed-label monitoring for deployment environments