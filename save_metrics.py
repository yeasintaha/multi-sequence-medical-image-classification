import pandas as pd
import numpy as np
import os

def save_fold_metrics(train_metrics, val_metrics, model_metrics_dir, fold):
    train_metrics_df = pd.DataFrame(train_metrics)
    val_metrics_df = pd.DataFrame(val_metrics)
    train_metrics_df.to_csv(os.path.join(model_metrics_dir, f"fold_{fold}_train_metrics.csv"), index=False)
    val_metrics_df.to_csv(os.path.join(model_metrics_dir, f"fold_{fold}_val_metrics.csv"), index=False)

def save_detailed_metrics(metrics, fold, best_epoch, best_val_acc, best_val_loss, best_train_acc, best_train_loss, model_metrics_dir, class_names, num_classes):
    detailed_metrics = {
        'fold': fold,
        'best_epoch': best_epoch,
        'best_val_acc': best_val_acc,
        'best_val_loss': best_val_loss,
        'best_train_acc': best_train_acc,
        'best_train_loss': best_train_loss,
        'macro_precision': metrics['macro_precision'],
        'macro_recall': metrics['macro_recall'],
        'macro_f1': metrics['macro_f1'],
        'weighted_precision': metrics['weighted_precision'],
        'weighted_recall': metrics['weighted_recall'],
        'weighted_f1': metrics['weighted_f1'],
        'macro_auc': metrics['macro_auc'],
        'balanced_acc': metrics['balanced_acc']
    }
    for i, class_name in enumerate(class_names):
        detailed_metrics[f'{class_name}_accuracy'] = metrics['class_acc'][i]
        detailed_metrics[f'{class_name}_precision'] = metrics['precision'][i]
        detailed_metrics[f'{class_name}_recall'] = metrics['recall'][i]
        detailed_metrics[f'{class_name}_f1'] = metrics['f1'][i]
        detailed_metrics[f'{class_name}_auc'] = metrics['auc'][i]
        detailed_metrics[f'{class_name}_specificity'] = metrics['specificity'][i]
        detailed_metrics[f'{class_name}_support'] = metrics['support'][i]
    # Flatten confusion matrix
    cm = metrics['cm']
    for i in range(num_classes):
        for j in range(num_classes):
            detailed_metrics[f'cm_{class_names[i]}_pred_{class_names[j]}'] = cm[i, j]

    pd.DataFrame([detailed_metrics]).to_csv(
        os.path.join(model_metrics_dir, f"fold_{fold}_detailed_metrics.csv"), index=False
    )

    # Report metrics
    print(f"Fold {fold} Best Metrics (Epoch {best_epoch}):")
    print(f"Best Validation Accuracy: {best_val_acc:.4f}")
    print(f"Corresponding Validation Loss: {best_val_loss:.4f}")
    print(f"Corresponding Training Accuracy: {best_train_acc:.4f}")
    print(f"Corresponding Training Loss: {best_train_loss:.4f}")
    print("\nClass-wise Metrics:")
    for i, class_name in enumerate(class_names):
        print(f"{class_name} (Class {i}):")
        print(f"  Accuracy: {metrics['class_acc'][i]:.4f}")
        print(f"  Precision: {metrics['precision'][i]:.4f}")
        print(f"  Recall: {metrics['recall'][i]:.4f}")
        print(f"  F1-score: {metrics['f1'][i]:.4f}")
        print(f"  AUC: {metrics['auc'][i]:.4f}")
        print(f"  Specificity: {metrics['specificity'][i]:.4f}")
        print(f"  Support: {metrics['support'][i]}")
    print("\nAggregate Metrics:")
    print(f"Macro Precision: {metrics['macro_precision']:.4f}")
    print(f"Macro Recall: {metrics['macro_recall']:.4f}")
    print(f"Macro F1-score: {metrics['macro_f1']:.4f}")
    print(f"Weighted Precision: {metrics['weighted_precision']:.4f}")
    print(f"Weighted Recall: {metrics['weighted_recall']:.4f}")
    print(f"Weighted F1-score: {metrics['weighted_f1']:.4f}")
    print(f"Macro AUC: {metrics['macro_auc']:.4f}")
    print(f"Balanced Accuracy: {metrics['balanced_acc']:.4f}")
    print("\nConfusion Matrix:")
    print(metrics['cm'])

def save_summary_metrics(fold_metrics, best_fold_metrics, model_metrics_dir, model_name, class_names):
    best_metrics_df = pd.DataFrame(best_fold_metrics)
    mean_best_metrics = {
        'mean_best_val_acc': best_metrics_df['best_val_acc'].mean(),
        'std_best_val_acc': best_metrics_df['best_val_acc'].std(),
        'mean_best_val_loss': best_metrics_df['best_val_loss'].mean(),
        'mean_best_train_acc': best_metrics_df['best_train_acc'].mean(),
        'mean_best_train_loss': best_metrics_df['best_train_loss'].mean()
    }
    pd.DataFrame([mean_best_metrics]).to_csv(
        os.path.join(model_metrics_dir, 'mean_best_metrics.csv'), index=False
    )

    # Summarize cross-validation results
    best_val_accuracies = [m['best_val_acc'] for m in best_fold_metrics]
    mean_val_acc = np.mean(best_val_accuracies)
    std_val_acc = np.std(best_val_accuracies)
    print(f"\n{model_name} Cross-Validation Results:")
    print(f"Mean Best Validation Accuracy: {mean_val_acc:.4f} ± {std_val_acc:.4f}")

    # Summarize class-wise and aggregate metrics
    print(f"\n{model_name} Mean Class-wise Metrics Across Folds:")
    for i, class_name in enumerate(class_names):
        mean_class_acc = np.mean([m['class_acc'][i] for m in fold_metrics])
        mean_precision = np.mean([m['precision'][i] for m in fold_metrics])
        mean_recall = np.mean([m['recall'][i] for m in fold_metrics])
        mean_f1 = np.mean([m['f1'][i] for m in fold_metrics])
        mean_auc = np.mean([m['auc'][i] for m in fold_metrics])
        mean_specificity = np.mean([m['specificity'][i] for m in fold_metrics])
        mean_support = np.mean([m['support'][i] for m in fold_metrics])
        print(f"{class_name} (Class {i}):")
        print(f"  Mean Accuracy: {mean_class_acc:.4f}")
        print(f"  Mean Precision: {mean_precision:.4f}")
        print(f"  Mean Recall: {mean_recall:.4f}")
        print(f"  Mean F1-score: {mean_f1:.4f}")
        print(f"  Mean AUC: {mean_auc:.4f}")
        print(f"  Mean Specificity: {mean_specificity:.4f}")
        print(f"  Mean Support: {mean_support:.1f}")

    print(f"\n{model_name} Mean Aggregate Metrics Across Folds:")
    mean_macro_precision = np.mean([m['macro_precision'] for m in fold_metrics])
    mean_macro_recall = np.mean([m['macro_recall'] for m in fold_metrics])
    mean_macro_f1 = np.mean([m['macro_f1'] for m in fold_metrics])
    mean_weighted_precision = np.mean([m['weighted_precision'] for m in fold_metrics])
    mean_weighted_recall = np.mean([m['weighted_recall'] for m in fold_metrics])
    mean_weighted_f1 = np.mean([m['weighted_f1'] for m in fold_metrics])
    mean_macro_auc = np.mean([m['macro_auc'] for m in fold_metrics])
    mean_balanced_acc = np.mean([m['balanced_acc'] for m in fold_metrics])
    print(f"Mean Macro Precision: {mean_macro_precision:.4f}")
    print(f"Mean Macro Recall: {mean_macro_recall:.4f}")
    print(f"Mean Macro F1-score: {mean_macro_f1:.4f}")
    print(f"Mean Weighted Precision: {mean_weighted_precision:.4f}")
    print(f"Mean Weighted Recall: {mean_weighted_recall:.4f}")
    print(f"Mean Weighted F1-score: {mean_weighted_f1:.4f}")
    print(f"Mean Macro AUC: {mean_macro_auc:.4f}")
    print(f"Mean Balanced Accuracy: {mean_balanced_acc:.4f}")