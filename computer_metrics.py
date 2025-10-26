import numpy as np 
from prepare_dataset import prepare_datasets
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, confusion_matrix


def compute_metrics(labels, preds, probs, num_classes=6):
    class_correct = [0] * num_classes
    class_total = [0] * num_classes
    for l, p in zip(labels, preds):
        class_correct[l] += (p == l)
        class_total[l] += 1
    class_acc = [c / t if t > 0 else 0.0 for c, t in zip(class_correct, class_total)]

    unique_labels = np.unique(labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, preds, average=None, labels=range(num_classes), zero_division=0
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        labels, preds, average='macro', labels=range(num_classes), zero_division=0
    )
    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
        labels, preds, average='weighted', labels=range(num_classes), zero_division=0
    )

    auc_scores = []
    for i in range(num_classes):
        if i in unique_labels:
            try:
                auc = roc_auc_score(labels == i, probs[:, i])
                auc_scores.append(auc)
            except ValueError:
                auc_scores.append(0.0)
        else:
            auc_scores.append(0.0)
    macro_auc = np.mean(auc_scores)

    specificity = []
    for i in range(num_classes):
        tn = sum((labels != i) & (preds != i))
        fp = sum((labels != i) & (preds == i))
        specificity.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)
    balanced_acc = np.mean([r for r, s in zip(recall, support) if s > 0])

    # Confusion Matrix
    cm = confusion_matrix(labels, preds, labels=range(num_classes))

    return {
        'class_acc': class_acc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'support': support,
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'macro_f1': macro_f1,
        'weighted_precision': weighted_precision,
        'weighted_recall': weighted_recall,
        'weighted_f1': weighted_f1,
        'auc': auc_scores,
        'macro_auc': macro_auc,
        'specificity': specificity,
        'balanced_acc': balanced_acc,
        'cm': cm
    }
