from __future__ import annotations
from collections import Counter
import numpy as np

import os, pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from dataset import load_examples
from features_w2v import Wav2Vec2Embedder

import argparse




def fpr_other(y_true, y_pred, other_idx):
    mask = (y_true == other_idx)
    if mask.sum() == 0:
        return float("nan")
    return (y_pred[mask] != other_idx).sum() / (mask.sum() + 1e-9)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", default="artifacts/w2v_lr.pkl")
    args = ap.parse_args()

    examples = load_examples("data/raw")
    labels = [ex.label for ex in examples]
    paths = [str(ex.path) for ex in examples]

    print("Counts:", dict(Counter(labels)))

    le = LabelEncoder()
    y_all = le.fit_transform(labels)

    embedder = Wav2Vec2Embedder()

    print("Extracting wav2vec2 embeddings...")
    X_all = np.stack([embedder.extract(p) for p in paths], axis=0)

    # split train/val/test
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X_all, y_all, test_size=0.15, random_state=42, stratify=y_all
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size=0.15 / (1.0 - 0.15),
        random_state=42,
        stratify=y_trainval
    )

    clf = LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        n_jobs=None
    )
    clf.fit(X_train, y_train)

    os.makedirs("artifacts", exist_ok=True)
    with open(args.save, "wb") as f:
        pickle.dump({"clf": clf, "classes": le.classes_}, f)
    print(f"Saved model to {args.save}")


    for split_name, X, y in [("VAL", X_val, y_val), ("TEST", X_test, y_test)]:
        y_pred = clf.predict(X)
        acc = accuracy_score(y, y_pred)

        if "other" in le.classes_:
            other_idx = int(np.where(le.classes_ == "other")[0][0])
            fpr = fpr_other(y, y_pred, other_idx)
        else:
            fpr = float("nan")

        print(f"\n== {split_name} ==")
        print(f"Accuracy: {acc:.3f}")
        print(f"FPR_other: {fpr:.3f}")
        print("Labels:", list(le.classes_))
        print(confusion_matrix(y, y_pred))
        print(classification_report(y, y_pred, target_names=le.classes_, digits=3, zero_division=0))

        # threshold sweep
        if split_name == "TEST" and "other" in le.classes_:
            probs = clf.predict_proba(X)
            p_other = probs[:, other_idx]
            print("\nThreshold sweep (reject if p_other >= τ):")
            for t in [0.3, 0.5, 0.7, 0.85, 0.95]:
                y_thresh = y_pred.copy()
                y_thresh[p_other >= t] = other_idx
                fpr_t = fpr_other(y, y_thresh, other_idx)
                print(f"τ={t:.2f} | FPR_other={fpr_t:.3f}")

if __name__ == "__main__":
    main()
