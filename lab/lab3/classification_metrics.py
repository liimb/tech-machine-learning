import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc, roc_auc_score


def get_accuracy(y_true, y_pred):
    if type(y_true) is not np.ndarray:
        y_true = y_true.to_numpy()

    return np.mean(y_true == y_pred)


def get_binary_metrics(y_true, y_pred, target_class):
    y_true_bin = (y_true == target_class).astype(int)
    y_pred_bin = (y_pred == target_class).astype(int)

    tp = np.sum((y_true_bin == 1) & (y_pred_bin == 1))
    fp = np.sum((y_true_bin == 0) & (y_pred_bin == 1))
    fn = np.sum((y_true_bin == 1) & (y_pred_bin == 0))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = (
        2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    )

    return {
        "class": target_class,
        "precision": np.round(precision, 3),
        "recall": np.round(recall, 3),
        "f1": np.round(f1, 3),
        "support": np.sum(y_true == target_class),
    }


def compute_auc_binary(y_true_bin, y_score):
    desc_order = np.argsort(-y_score)
    y_sorted = y_true_bin[desc_order]

    P = np.sum(y_sorted == 1)
    N = np.sum(y_sorted == 0)
    if P == 0 or N == 0:
        return np.nan

    cum_neg = 0
    rank_sum = 0
    for val in y_sorted:
        if val == 1:
            rank_sum += cum_neg
        else:
            cum_neg += 1

    return 1 - rank_sum / (P * N)


def roc_auc_multiclass(y_true, y_prob, average=None):
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    classes = np.unique(y_true)

    auc_list = []
    supports = []

    for i, cls in enumerate(classes):
        y_true_bin = (y_true == cls).astype(int)
        auc = compute_auc_binary(y_true_bin, y_prob[:, i])
        auc_list.append(auc)
        supports.append(np.sum(y_true_bin))

    auc_array = np.array(auc_list)
    supports = np.array(supports)
    if average == "macro":
        return np.nanmean(auc_array)
    elif average == "weighted":
        return np.nansum(auc_array * (supports / np.sum(supports)))
    else:
        return auc_list


def plot_multiclass_roc(y_true, y_score, classes=None, title="ROC curve (One-vs-Rest)"):
    y_true = np.array(y_true)
    y_score = np.array(y_score)

    if classes is None:
        classes = np.unique(y_true)

    y_true_bin = label_binarize(y_true, classes=classes)

    plt.figure(figsize=(8, 6))
    auc_list = []

    for i, cls in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_score[:, i])
        roc_auc = auc(fpr, tpr)
        auc_list.append(roc_auc)
        plt.plot(fpr, tpr, lw=2, label=f"Class {cls} (AUC = {roc_auc:.2f})")

    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.show()

    macro_auc = roc_auc_score(y_true_bin, y_score, average="macro")
    weighted_auc = roc_auc_score(y_true_bin, y_score, average="weighted")

    print("AUC по классам:", {cls: round(a, 3) for cls, a in zip(classes, auc_list)})
    print("Macro AUC:", round(macro_auc, 3))
    print("Weighted AUC:", round(weighted_auc, 3))


def print_report(y_true, y_pred, y_prob=None):
    print(f"Accuracy: {np.round(get_accuracy(y_true, y_pred), 3)}")
    print()

    classes = np.unique(y_true)

    print("              precision    recall  f1-score   support    auc")
    print()

    aucs = []

    if y_prob is not None:
        aucs = roc_auc_multiclass(y_true, y_prob, average=None)

    for i, cls in enumerate(classes):
        metrics = get_binary_metrics(y_true, y_pred, cls)
        print(
            f"   class {cls}      {metrics['precision']:.3f}      {metrics['recall']:.3f}      {metrics['f1']:.3f}        {metrics['support']}         {aucs[i]:.3f}"
        )

    print()

    precisions = [
        get_binary_metrics(y_true, y_pred, cls)["precision"] for cls in classes
    ]
    recalls = [get_binary_metrics(y_true, y_pred, cls)["recall"] for cls in classes]
    f1s = [get_binary_metrics(y_true, y_pred, cls)["f1"] for cls in classes]

    macro_prec = np.mean(precisions)
    macro_rec = np.mean(recalls)
    macro_f1 = np.mean(f1s)

    supports = [np.sum(y_true == cls) for cls in classes]
    total = np.sum(supports)

    weighted_prec = np.average(precisions, weights=supports)
    weighted_rec = np.average(recalls, weights=supports)
    weighted_f1 = np.average(f1s, weights=supports)

    auc_macro = None
    auc_weighted = None

    if y_prob is not None:
        auc_macro = roc_auc_multiclass(y_true, y_prob, average="macro")
        auc_weighted = roc_auc_multiclass(y_true, y_prob, average="weighted")

    print(
        f"   macro avg      {macro_prec:.3f}      {macro_rec:.3f}      {macro_f1:.3f}        {total}      {auc_macro:.3f}"
    )
    print(
        f"   weighted avg   {weighted_prec:.3f}      {weighted_rec:.3f}      {weighted_f1:.3f}        {total}      {auc_weighted:.3f}"
    )
