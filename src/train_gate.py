from __future__ import annotations
import numpy as np
from collections import Counter

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from dataset import load_examples
from features import mfcc_mean_std

def main():
    examples = load_examples("data/raw")

    X = []
    y = []

    for ex in examples:
        feat = mfcc_mean_std(str(ex.path))
        X.append(feat)
        # 1 = command, 0 = other
        y.append(0 if ex.label == "other" else 1)

    X = np.stack(X)
    y = np.array(y)

    print("Label counts:", Counter(y))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    clf = LogisticRegression(
        max_iter=5000,
        class_weight="balanced"
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    print("\nGate Accuracy:", accuracy_score(y_test, y_pred))
    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nReport:")
    print(classification_report(y_test, y_pred, digits=3))

if __name__ == "__main__":
    main()
