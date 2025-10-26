import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import pandas as pd
import numpy as np
import logging
from collections import Counter
# import timm
from torch.cuda.amp import GradScaler
# import tifffile
from other_models import (
    ViTBaseline,
    ConvNeXtMultiSequence,
    SwinTransformerMultiSequence
)
from multiseq_vit import MultiSequenceViT
from multimodelattention import MultiSequenceViTAdvanced, HierarchicalFusionViT, IntermediateFusionViT, ExpertRouterFusion
from mri_dataset import MRIDataset
from prepare_dataset import prepare_datasets
from computer_metrics import compute_metrics
from train_epoch import train_epoch
from evaluate import evaluate
from save_metrics import save_fold_metrics, save_detailed_metrics, save_summary_metrics
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

# Set up logging
logging.basicConfig(
    filename='train_log.log',
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(message)s'
)

def compute_class_weights(df):
    labels = df['birads'].values 
    class_counts = Counter(labels)
    num_samples = len(labels)
    num_classes = 3
    weights = [num_samples / (num_classes * class_counts[i]) if i in class_counts else 0.0 for i in range(num_classes)]
    return torch.tensor(weights, dtype=torch.float32)

def train_model():
    
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        num_classes = 3
        BATCH_SIZE = 4
        class_names = ['BIRADS 2', 'BIRADS 5', 'BIRADS 6']
        models = [
            ('HierarchicalFusionViT', HierarchicalFusionViT),
            ('IntermediateFusionViT', IntermediateFusionViT),
            ('ExpertRouterFusion', ExpertRouterFusion),
            ('MultiSequenceSwinAdvanced', MultiSequenceViTAdvanced),
            ('MultiSequenceViT', MultiSequenceViT),
            ('SwinTransformerMultiSequence', SwinTransformerMultiSequence),
            ('ViTBaseline', ViTBaseline),
            ('ConvNeXtMultiSequence', ConvNeXtMultiSequence),
        ]

        fold_data = prepare_datasets()

        data_dir = '../breast_data/'
        metrics_dir = 'metrics_3_cls/'
        models_dir = 'saved_model_3_cls/'
        os.makedirs(metrics_dir, exist_ok=True)
        os.makedirs(models_dir, exist_ok=True)

        transform = transforms.Compose([
            transforms.Resize((224, 224)),
        ])
        val_transform = transforms.Compose([
            transforms.Resize((224, 224)),
        ])

        for model_name, ModelClass in models:
            print(f"\nTraining {model_name}")
            logging.info(f"Starting training for {model_name}")
            model_metrics_dir = os.path.join(metrics_dir, model_name)
            model_models_dir = os.path.join(models_dir, model_name)
            os.makedirs(model_metrics_dir, exist_ok=True)
            os.makedirs(model_models_dir, exist_ok=True)

            best_val_accuracies = []
            fold_metrics = []
            best_fold_metrics = []

            for fold, (train_df, val_df) in enumerate(fold_data, 1):
                print(f"\nFold {fold}/5")
                logging.info(f"Processing {model_name} Fold {fold}")

                # Create datasets
                train_dataset = MRIDataset(train_df, data_dir, transform=transform)
                val_dataset = MRIDataset(val_df, data_dir, transform=val_transform)

                # Create DataLoaders
                train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
                val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

                # Print statistics
                print("Training Set Statistics:")
                train_total = len(train_df)
                train_class_counts = Counter(train_df['birads'])
                print(f"Total images: {train_total}")
                for cls, count in sorted(train_class_counts.items()):
                    birads = class_names[cls]
                    print(f"{birads} (Class {cls}): {count} images")

                print("Validation Set Statistics:")
                val_total = len(val_df)
                val_class_counts = Counter(val_df['birads'])
                print(f"Total images: {val_total}")
                for cls, count in sorted(val_class_counts.items()):
                    birads = class_names[cls]
                    print(f"{birads} (Class {cls}): {count} images")

                # Initialize model
                model = ModelClass(num_classes=num_classes).to(device)
                class_weights = compute_class_weights(train_df).to(device)
                criterion = nn.CrossEntropyLoss(weight=class_weights)
                optimizer = optim.AdamW(model.parameters(), lr=5e-6, weight_decay=0.1)
                scaler = GradScaler()
                scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)

                best_val_acc = 0.0
                best_val_loss = float('inf')
                best_train_acc = 0.0
                best_train_loss = float('inf')
                patience = 5
                patience_counter = 0
                best_epoch = 0
                NUM_EPOCHS = 20

                # Metrics storage
                train_metrics = []
                val_metrics = []

                print("Training...")
                for epoch in range(NUM_EPOCHS):
                    # Train
                    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device, scaler)
                    train_metrics.append({'epoch': epoch+1, 'loss': train_loss, 'acc': train_acc})

                    # Validate
                    val_loss, val_acc, val_labels, val_preds, val_probs = evaluate(model, val_loader, criterion, device)
                    val_metrics.append({'epoch': epoch+1, 'loss': val_loss, 'acc': val_acc})

                    print(f"Epoch {epoch+1}/{NUM_EPOCHS}, Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                          f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
                    logging.info(f"{model_name} Fold {fold}, Epoch {epoch+1}: Train Loss={train_loss:.4f}, "
                                 f"Train Acc={train_acc:.4f}, Val Loss={val_loss:.4f}, Val Acc={val_acc:.4f}")

                    if val_acc > best_val_acc:
                        best_val_acc = val_acc
                        best_val_loss = val_loss
                        best_train_acc = train_acc
                        best_train_loss = train_loss
                        best_epoch = epoch + 1
                        torch.save(model.state_dict(), os.path.join(
                            model_models_dir, f"{model_name}_epoch_{best_epoch}_fold_{fold}.pth"
                        ))
                        patience_counter = 0
                        best_val_labels = val_labels
                        best_val_preds = val_preds
                        best_val_probs = val_probs
                    else:
                        patience_counter += 1
                        if patience_counter >= patience:
                            print("Early stopping")
                            logging.info(f"Early stopping at {model_name} Fold {fold}, Epoch {epoch+1}")
                            break

                    scheduler.step()

                # Save fold metrics
                save_fold_metrics(train_metrics, val_metrics, model_metrics_dir, fold)

                metrics = compute_metrics(np.array(best_val_labels), np.array(best_val_preds), np.array(best_val_probs), num_classes)
                save_detailed_metrics(metrics, fold, best_epoch, best_val_acc, best_val_loss, best_train_acc, best_train_loss, model_metrics_dir, class_names, num_classes)

                best_val_accuracies.append(best_val_acc)
                fold_metrics.append(metrics)
                best_fold_metrics.append({
                    'fold': fold,
                    'best_val_acc': best_val_acc,
                    'best_val_loss': best_val_loss,
                    'best_train_acc': best_train_acc,
                    'best_train_loss': best_train_loss
                })

            # Save summary metrics and report
            save_summary_metrics(fold_metrics, best_fold_metrics, model_metrics_dir, model_name, class_names)

    except Exception as e:
        print("hello from train_model exception")
        
        logging.error(f"Training failed with error: {str(e)}")
        raise

if __name__ == "__main__":
    torch.cuda.empty_cache()
    train_model()