"""
evaluate.py
-----------
Evaluation utilities for shape classification models.

Functions:
    plot_confusion_matrix  — heatmap with class labels
    plot_roc_curves        — per-class ROC curves with AUC (for sklearn models)
    plot_roc_curves_keras  — per-class ROC curves for Keras CNN models
    compare_model_accuracies — grouped bar chart of train vs test accuracies
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize


# ── Confusion Matrix ──────────────────────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred, class_names: list,
                           title: str = 'Confusion Matrix',
                           figsize: tuple = (8, 6)):
    """
    Plot a labelled confusion matrix heatmap.

    Args:
        y_true:      Ground truth labels (integer-encoded)
        y_pred:      Predicted labels (integer-encoded)
        class_names: List of class name strings
        title:       Plot title
        figsize:     Figure size tuple
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=figsize)
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=class_names, yticklabels=class_names
    )
    plt.title(title, fontsize=13, fontweight='bold')
    plt.xlabel('Predicted', fontsize=11)
    plt.ylabel('True', fontsize=11)
    plt.tight_layout()
    plt.show()

    # Print per-class accuracy
    print('\nPer-class accuracy:')
    for i, name in enumerate(class_names):
        class_total = cm[i].sum()
        class_correct = cm[i, i]
        print(f'  {name}: {class_correct}/{class_total} = {class_correct/class_total:.1%}')


# ── ROC Curves (sklearn models) ───────────────────────────────────────────────

def plot_roc_curves(y_true, y_pred_prob, class_names: list,
                     title: str = 'ROC Curves',
                     figsize: tuple = (10, 7)):
    """
    Plot per-class ROC curves with AUC for a multiclass sklearn classifier.

    Args:
        y_true:       Ground truth labels (integer-encoded, 1D)
        y_pred_prob:  Predicted probabilities, shape (n_samples, n_classes)
        class_names:  List of class name strings
        title:        Plot title
        figsize:      Figure size
    """
    n_classes = len(class_names)
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))

    plt.figure(figsize=figsize)
    colors = plt.cm.tab10(np.linspace(0, 1, n_classes))

    for i, (name, color) in enumerate(zip(class_names, colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_pred_prob[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=color, lw=2,
                 label=f'{name} (AUC = {roc_auc:.3f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=1, label='Random (AUC = 0.500)')
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(title, fontsize=13, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


# ── ROC Curves (Keras CNN) ────────────────────────────────────────────────────

def plot_roc_curves_keras(generator, model, class_names: list,
                           title: str = 'ROC Curves (CNN)',
                           figsize: tuple = (10, 7)):
    """
    Plot per-class ROC curves for a Keras model with an ImageDataGenerator.

    Args:
        generator:   Keras ImageDataGenerator (validation/test)
        model:       Trained Keras model
        class_names: List of class name strings
        title:       Plot title
        figsize:     Figure size
    """
    y_true, y_score = [], []

    for batch, labels in generator:
        preds = model.predict(batch, verbose=0)
        y_true.extend(labels)
        y_score.extend(preds)
        if len(y_true) >= generator.samples:
            break

    y_true = np.array(y_true)
    y_score = np.array(y_score)

    plt.figure(figsize=figsize)
    colors = plt.cm.tab10(np.linspace(0, 1, len(class_names)))

    for i, (name, color) in enumerate(zip(class_names, colors)):
        fpr, tpr, _ = roc_curve(y_true[:, i], y_score[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=color, lw=2,
                 label=f'{name} (AUC = {roc_auc:.3f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=1)
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(title, fontsize=13, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


# ── Model Comparison Bar Chart ────────────────────────────────────────────────

def compare_model_accuracies(model_names: list,
                               train_accs: list,
                               test_accs: list,
                               title: str = 'Model Accuracy Comparison',
                               figsize: tuple = (11, 6)):
    """
    Grouped bar chart comparing train and test accuracies across models.

    Args:
        model_names: List of model name strings
        train_accs:  List of training accuracy floats
        test_accs:   List of test accuracy floats
        title:       Chart title
        figsize:     Figure size
    """
    import pandas as pd

    x = np.arange(len(model_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=figsize)
    bars1 = ax.bar(x - width / 2, train_accs, width,
                   label='Train', color='steelblue', alpha=0.85)
    bars2 = ax.bar(x + width / 2, test_accs, width,
                   label='Test', color='darkorange', alpha=0.85)

    ax.set_xlabel('Model', fontsize=12)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=30, ha='right')
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')

    # Annotate bars with accuracy values
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f'{bar.get_height():.2f}', ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f'{bar.get_height():.2f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.show()

    # Print summary table
    print(f'\n{"Model":<22} {"Train Acc":>10} {"Test Acc":>10} {"Overfit":>10}')
    print('-' * 55)
    for name, tr, te in zip(model_names, train_accs, test_accs):
        overfit = tr - te
        flag = ' ⚠' if overfit > 0.05 else ''
        print(f'{name:<22} {tr:>10.4f} {te:>10.4f} {overfit:>+9.4f}{flag}')
