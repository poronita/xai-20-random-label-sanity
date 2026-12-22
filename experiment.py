"""Shuffle the labels, train anyway, and look at the charts."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

SEED = 67


def concentration(imp, k=5):
    """Share of total positive importance held by the top k."""
    imp = np.clip(imp, 0, None)
    return float(np.sort(imp)[-k:].sum() / imp.sum()) if imp.sum() > 0 else 0.0


def run():
    X, y = load_breast_cancer(return_X_y=True)
    rng = np.random.default_rng(SEED)
    rows, charts = [], {}
    for name, labels in [("real labels", y), ("shuffled labels", rng.permutation(y))]:
        Xtr, Xte, ytr, yte = train_test_split(X, labels, random_state=SEED)
        m = RandomForestClassifier(200, random_state=SEED).fit(Xtr, ytr)
        test = permutation_importance(m, Xte, yte, n_repeats=10, random_state=SEED).importances_mean
        charts[name] = m.feature_importances_
        rows.append({"labels": name, "test_accuracy": m.score(Xte, yte),
                     "top5_share_builtin": concentration(m.feature_importances_),
                     "largest_permutation_drop": test.max()})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (name, imp) in zip(axes, charts.items()):
        ax.bar(range(10), np.sort(imp)[::-1][:10], color="#1f5fa8")
        ax.set_title(name)
    return pd.DataFrame(rows), fig


if __name__ == "__main__":
    from report import save

    save(*run())
