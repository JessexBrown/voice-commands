from __future__ import annotations
import argparse
from collections import Counter

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from dataset import load_examples
from features import mfcc_mean_std

def false_positive_rate_other(y_true, y_pred, other_idx: int) -> float:
    """
    FPR_other = fraction of 'other' examples predicted as NOT other.
    """
    mask_other = (y_true == other_idx)
    if mask_other.sum() == 0:
        return float("nan")
    fp = (y_pred[mask_other] != other_idx).sum()
    return fp / mask_other.sum()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--test_size", type=float, default=0.15)
    ap.add_argument("--val_size", type=float, default=0.15)
    args = ap.parse_args()

    examples = load_examples(args.root)
    labels = [ex.label for ex in examples]
    print("Counts:", dict(Counter(labels)))

    # Encode labels to ints
    le = LabelEncoder()
    y_all = le.fit_transform(labels)

    # Extract features
    X_all = np.stack([mfcc_mean_std(str(ex.path), sr=args.sr) for ex in examples], axis=0)

    # Train/Test split first
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X_all, y_all, test_size=args.test_size, random_state=42, stratify=y_all
    )

    # Then Train/Val split from trainval
    val_ratio_of_trainval = args.val_size / (1.0 - args.test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=val_ratio_of_trainval,
        random_state=42, stratify=y_trainval
    )

    # Model: strong baseline
    clf = LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        n_jobs=None,
    )
    clf.fit(X_train, y_train)

    # Evaluate
    for split_name, X, y in [("VAL", X_val, y_val), ("TEST", X_test, y_test)]:
        y_pred = clf.predict(X)
        acc = accuracy_score(y, y_pred)

        # “other” FPR
        if "other" in le.classes_:
            other_idx = int(np.where(le.classes_ == "other")[0][0])
            fpr_other = false_positive_rate_other(y, y_pred, other_idx)
        else:
            fpr_other = float("nan")

        print(f"\n== {split_name} ==")
        print(f"Accuracy: {acc:.3f}")
        print(f"FPR_other (other predicted as command): {fpr_other:.3f}")

        print("\nConfusion matrix (rows=true, cols=pred):")
        print("Labels:", list(le.classes_))
        print(confusion_matrix(y, y_pred))

        print("\nPer-class report:")
        print(classification_report(y, y_pred, target_names=le.classes_, digits=3))

        # ---- Threshold sweep (TEST only) ----
        if split_name == "TEST" and "other" in le.classes_:
            probs = clf.predict_proba(X)
            labels = le.classes_
            other_idx = int(np.where(labels == "other")[0][0])

            print("\nThreshold sweep (reject if p_other >= τ):")
            p_other = probs[:, other_idx]

            for t in [0.3, 0.5, 0.7, 0.85, 0.95]:
                # Predict "other" if confident enough
                y_thresh = y_pred.copy()
                y_thresh[p_other >= t] = other_idx

                mask_other = (y == other_idx)
                fpr_other_t = (
                    (y_thresh[mask_other] != other_idx).sum()
                    / (mask_other.sum() + 1e-9)
                )

                print(f"τ={t:.2f} | FPR_other={fpr_other_t:.3f}")

if __name__ == "__main__":
    main()
