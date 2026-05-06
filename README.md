# MNIST - Digit Recognition

## Project Overview

This project tackles the Kaggle MNIST digit recognition challenge by comparing two fundamentally different neural network approaches built in PyTorch. A fully connected network (FC Net) treats each image as a flat 784-dimensional pixel vector, while a CNN preserves the spatial structure of the image through convolutional filters. Beyond accuracy numbers, the project includes a full error analysis — confusion matrices and misclassified sample visualization — to understand *where* and *why* each model fails.

**CNN Validation Accuracy: 99.25%**

---

## Dataset

- **Source:** [Kaggle Digit Recognizer Competition](https://www.kaggle.com/competitions/digit-recognizer)
- **Training set:** 42,000 labelled images (28×28 grayscale)
- **Validation set:** 2,000 images held out from training data
- **Test set:** 28,000 images (labels hidden)
- **Target variable:** `label` (0–9)

---

## Project Pipeline

Raw CSV → Normalize → Train FC Net → Train CNN → Compare Training Curves → Confusion Matrix → Misclassified Sample Analysis → Submission

---

## 1. Model Architecture

| | FC Net | CNN |
|---|---|---|
| Input | 784 (28×28 flat) | 1×28×28 (image) |
| Feature extraction | 3× Linear + ReLU | 2× Conv2d + MaxPool2d |
| Classifier head | Linear(128 → 10) | Linear(128 → 10) |
| Regularization | Dropout(0.2) | Dropout(0.2) |
| Optimizer | Adam lr=0.001 | Adam lr=0.001 |
| Epochs | 15 | 15 |
| **Params** | **567,434** | **421,642** |

---

## 2. Training Comparison

![Training Comparison](findings/Training%20Comparision.png)

CNN converges faster and to a lower loss. FC Net plateaus earlier and shows more variance across epochs — its pixel-level pattern matching hits a ceiling that spatial feature learning does not.

---

## 3. Confusion Matrix

![Confusion Matrix](findings/Confusion%20Matrix.png)

Rows = true label, columns = predicted label. A perfect model shows non-zero values only on the diagonal.

**FC Net** makes scattered errors across multiple digit pairs — notably 8↔1, 8↔5, and 9↔4. Some of these occur on clearly written digits that should not be ambiguous.

**CNN** produces a near-diagonal matrix. Residual errors concentrate on the single hardest pair — 4 vs 9 — which is genuinely ambiguous due to overlapping stroke structure, a challenge even for humans.

---

## 4. Misclassified Samples

![Misclassified Samples](findings/Misclassified%20Samples.png)

The qualitative gap is more revealing than the accuracy gap. FC Net's misclassified samples include cleanly written, unambiguous digits — evidence of a structural limitation rather than hard examples. CNN's remaining errors are almost entirely poorly handwritten or visually ambiguous samples. CNN has reached the point where its mistakes are the ones any reasonable classifier would struggle with.

---

## 5. Results

| Model | Params | Best Val Accuracy |
|---|---|---|
| FC Net | 567,434 | 97.65% |
| **CNN** | **421,642** | **99.25%** |

CNN achieves +1.60pp higher accuracy with 145,792 fewer parameters.

---

## Setup

```bash
pip install torch numpy pandas matplotlib seaborn scikit-learn
```

Place `train.csv` and `test.csv` in `./data/` before running. Download from the [Kaggle competition page](https://www.kaggle.com/competitions/digit-recognizer/data).

Run all cells in `MNIST.ipynb` top to bottom.
