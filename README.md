# Comparative Evaluation of CNN Architectures for Image Classification Using Transfer Learning

## Overview

This project compares six pretrained Convolutional Neural Network (CNN)
architectures using transfer learning across three image-classification
datasets: **Animals**, **Butterflies**, and **ImageNet10**.

The study includes 18 experiments (6 architectures × 3 datasets) and
evaluates performance using Accuracy, Macro-F1, and Weighted-F1.

## Objectives

-   Compare six pretrained CNN architectures on three datasets.
-   Apply transfer learning by replacing each model's original
    classifier.
-   Train the new classification head with the pretrained backbone
    frozen.
-   Fine-tune the full network.
-   Compare model performance using standard classification metrics.

## Architectures Evaluated

1.  AlexNet
2.  VGG16
3.  ResNet18
4.  ResNet34
5.  ConvNeXt-Tiny
6.  SE-ResNet50

The models use pretrained ImageNet weights, with their original
classifier layers replaced to match the target dataset's number of
classes.

## Datasets and Splits

### Animals

-   70% training, 15% validation, and 15% testing.
-   Stratified splitting is used to preserve class proportions.

### Butterflies

-   Labeled images and labels are read from `Training_set.csv`.
-   Labeled data is split into 70% training, 15% validation, and 15%
    testing using stratification.
-   The separate official `test/` directory is unlabeled and is not used
    to calculate the reported accuracy or F1-scores.
-   Reported metrics are based on the held-out 15% of the labeled data.

### ImageNet10

-   The official training data is split into 85% training and 15%
    validation.
-   The official test set is retained for testing.

## Methodology

The transfer-learning workflow has two stages.

### 1. Classification-head training

-   Load a pretrained CNN.
-   Replace its original classification layer with a task-specific
    classifier.
-   Freeze the pretrained backbone.
-   Train the new classification head.

### 2. Fine-tuning

-   Unfreeze the network and fine-tune the full model.
-   Use a lower learning rate for fine-tuning.
-   Monitor validation Macro-F1.
-   Use early stopping and select the checkpoint based on validation
    Macro-F1.

## Preprocessing and Augmentation

### Training

-   EXIF orientation correction
-   Resize
-   RandomResizedCrop to 224 × 224
-   Random horizontal flip
-   ColorJitter
-   Optional RandAugment
-   Tensor conversion
-   ImageNet normalization

### Validation and testing

-   EXIF orientation correction
-   Resize
-   CenterCrop to 224 × 224
-   Tensor conversion
-   ImageNet normalization

Random augmentation is applied only to training data. Evaluation
transformations are deterministic.

## Training Configuration

  Parameter                               Configuration
  --------------------------------------- ---------------------------------------------
  Input size                              224 × 224
  Batch size                              64
  Head-training epochs                    5
  Fine-tuning epochs                      Up to 10
  Head learning rate                      0.001
  Fine-tuning learning rate               0.0001
  SE-ResNet50 fine-tuning learning rate   0.00001
  Optimizer                               AdamW
  Weight decay                            0.0001
  Loss                                    CrossEntropyLoss with label smoothing = 0.1
  Early-stopping patience                 5
  Random seed                             42
  Device                                  CUDA when available
  Checkpoint selection                    Validation Macro-F1

## Evaluation Metrics

-   **Accuracy:** Proportion of correctly classified images.
-   **Macro-F1:** Unweighted average of the class-wise F1-scores; every
    class contributes equally.
-   **Weighted-F1:** Average of class-wise F1-scores weighted by each
    class's sample count.

## Results

### Overall comparison

Mean scores across the three datasets:

  Model             Mean Accuracy   Mean Macro-F1   Mean Weighted-F1
  --------------- --------------- --------------- ------------------
  ConvNeXt-Tiny        **96.19%**      **0.9619**         **0.9617**
  ResNet34                 93.78%          0.9375             0.9373
  ResNet18                 93.11%          0.9302             0.9300
  VGG16                    91.84%          0.9173             0.9174
  SE-ResNet50              89.31%          0.8901             0.8903
  AlexNet                  85.73%          0.8551             0.8549

### Accuracy by dataset

  -----------------------------------------------------------------------------
  Dataset       Best model         Best accuracy Lowest model   Lowest accuracy
  ------------- --------------- ---------------- ------------- ----------------
  Animals       ConvNeXt-Tiny             94.92% AlexNet                 77.57%

  Butterflies   ConvNeXt-Tiny             94.26% SE-ResNet50             81.44%

  ImageNet10    ConvNeXt-Tiny             99.40% AlexNet                 94.80%
  -----------------------------------------------------------------------------

### Key observations

-   ConvNeXt-Tiny achieved the highest mean Accuracy, Macro-F1, and
    Weighted-F1.
-   ConvNeXt-Tiny achieved the highest accuracy on all three datasets.
-   ResNet34 and ResNet18 were the next strongest models in the overall
    comparison.
-   AlexNet recorded the lowest mean accuracy among the six evaluated
    models.
-   These findings apply to the architectures, datasets, and
    experimental setup used in this project; they do not establish a
    universal ranking of CNN architectures.

## Project Structure

The following is an illustrative structure. Update it to match the
actual repository before submission.

``` text
project/
├── datamodule.py
├── models.py
├── train.py
├── evaluate.py
├── config.py
├── requirements.txt
├── README.md
├── data/
│   ├── Animals/
│   ├── Butterflies/
│   └── ImageNet10/
└── outputs/
    ├── checkpoints/
    ├── metrics/
    └── plots/
```

## Installation

Create and activate a virtual environment:

``` bash
python -m venv .venv
```

Windows PowerShell:

``` powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:

``` bash
source .venv/bin/activate
```

Install project dependencies:

``` bash
pip install -r requirements.txt
```

## Running the Project

The exact execution commands must be confirmed against the repository's
actual entry-point files and arguments. The general workflow is:

1.  Configure dataset paths and experiment settings.
2.  Prepare datasets and data splits.
3.  Train each model's classification head.
4.  Fine-tune the full network.
5.  Evaluate selected checkpoints.
6.  Review exported metrics and comparison plots.

Replace this section with the exact commands supported by the final
code. Do not assume illustrative filenames above are executable entry
points.

## Reproducibility

The experiments use random seed **42**. Results may also depend on
library versions, hardware, CUDA configuration, and data-loading
behavior. Record the environment and dependency versions with the final
submission.

## Limitations

-   Results apply to the three datasets and six architectures evaluated.
-   Mean accuracy is the arithmetic mean of the three dataset-level
    accuracies, not pooled accuracy over all images.
-   Butterflies metrics are calculated on a held-out subset of labeled
    training data, not the separate unlabeled official test directory.
-   Dataset sizes, class counts, hardware details, training duration,
    and exact run commands should be added only after verifying the
    final code and experiment outputs.

## Conclusion

This project compares six pretrained CNN architectures using transfer
learning across three image-classification datasets. Based on the
reported results, ConvNeXt-Tiny achieved the strongest overall
performance, followed by ResNet34 and ResNet18. The experiments
demonstrate a consistent workflow for adapting pretrained models and
comparing their classification performance.

------------------------------------------------------------------------

**Project:** Comparative Evaluation of CNN Architectures for Image
Classification Using Transfer Learning
