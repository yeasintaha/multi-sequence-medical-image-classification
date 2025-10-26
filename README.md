# Multi-Sequence MRI Classification

This project provides a framework for training and evaluating various deep learning models for multi-sequence MRI image classification. It uses PyTorch and implements several Vision Transformer (ViT) and ConvNeXt-based architectures, including custom fusion models for handling multiple MRI sequences.

## Features

- **Multiple Architectures**: Implements and compares several models:
  - `HierarchicalFusionViT`
  - `IntermediateFusionViT`
  - `ExpertRouterFusion`
  - `MultiSequenceViTAdvanced`
  - `MultiSequenceViT`
  - `SwinTransformerMultiSequence`
  - `ViTBaseline`
  - `ConvNeXtMultiSequence`
- **Cross-Validation**: Uses 5-fold cross-validation for robust evaluation, managed by [`prepare_datasets`](prepare_dataset.py).
- **Class Imbalance Handling**: Applies class weights in the loss function to handle imbalanced datasets, calculated by [`compute_class_weights`](main_run.py).
- **Training Utilities**: Includes learning rate scheduling (`CosineAnnealingLR`), early stopping, and mixed-precision training with `GradScaler`.
- **Comprehensive Metrics**: Automatically logs and saves detailed performance metrics for each fold and provides a summary report. Metrics are saved in the `metrics/` directory.

## Project Structure

```
.
├── main_run.py             # Main script to execute the training and evaluation pipeline
├── mri_dataset.py          # PyTorch Dataset class for loading MRI data
├── prepare_dataset.py      # Prepares data for k-fold cross-validation
├── train_epoch.py          # Logic for a single training epoch
├── evaluate.py             # Logic for evaluating the model
├── computer_metrics.py     # Computes classification metrics
├── save_metrics.py         # Saves metrics to CSV files
├── other_models.py         # Implementations of baseline models
├── multiseq_vit.py         # Implementation of the MultiSequenceViT model
├── multimodelattention.py  # Implementations of advanced fusion models
└── metrics/                # Output directory for saved metrics
```

## Setup

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/yeasintaha/multi-sequence-medical-image-classification.git
    cd multi-sequence-medical-image-classification
    ```

2.  **Dataset:**
    Place your dataset in a directory (e.g., `../breast_data/`). The [`MRIDataset`](mri_dataset.py) class expects a specific structure. You may need to adjust the `data_dir` variable in [`main_run.py`](main_run.py) to point to your dataset location.

## How to Run

To start the training and evaluation process for all defined models, run the main script:

```bash
python main_run.py
```

The script will iterate through each model, perform 5-fold cross-validation, and save the trained model checkpoints and performance metrics in the `saved_model_3_cls/` and `metrics_3_cls/` directories, respectively.

## Configuration

You can configure the training process by modifying the variables in the [`train_model`](main_run.py) function in [`main_run.py`](main_run.py):

-   `BATCH_SIZE`: Set the batch size for training and validation.
-   `NUM_EPOCHS`: Define the maximum number of epochs for training.
-   `patience`: Set the number of epochs for early stopping.
-   `models`: Add or remove models from this list to control which models are trained.
-   `data_dir`, `metrics_dir`, `models_dir`: Change the paths for data, metrics, and saved models.
