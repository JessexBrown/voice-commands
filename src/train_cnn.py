from __future__ import annotations
import argparse
from collections import Counter
import numpy as np

import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from dataset import load_examples
from features_mel import logmel_fixed
from model_cnn import TinyKWS_CNN

def fpr_other(y_true: np.ndarray, y_pred: np.ndarray, other_idx: int) -> float:
    mask = (y_true == other_idx)
    if mask.sum() == 0:
        return float("nan")
    return (y_pred[mask] != other_idx).sum() / (mask.sum() + 1e-9)

class MelDataset(Dataset):
    def __init__(self, paths: list[str], labels: np.ndarray, sr: int, seconds: float):
        self.paths = paths
        self.labels = labels
        self.sr = sr
        self.seconds = seconds

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        mel = logmel_fixed(self.paths[idx], sr=self.sr, seconds=self.seconds)  # (M,T)
        x = torch.from_numpy(mel).unsqueeze(0)  # (1,M,T)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y

@torch.no_grad()
def predict_all(model, loader, device):
    model.eval()
    all_logits = []
    all_y = []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        all_logits.append(logits.cpu())
        all_y.append(y.cpu())
    logits = torch.cat(all_logits, dim=0)
    y_true = torch.cat(all_y, dim=0).numpy()
    probs = torch.softmax(logits, dim=1).numpy()
    y_pred = probs.argmax(axis=1)
    return y_true, y_pred, probs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--seconds", type=float, default=1.2)
    ap.add_argument("--test_size", type=float, default=0.15)
    ap.add_argument("--val_size", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    examples = load_examples(args.root)
    labels = [ex.label for ex in examples]
    paths = [str(ex.path) for ex in examples]
    print("Counts:", dict(Counter(labels)))

    le = LabelEncoder()
    y_all = le.fit_transform(labels)

    # split: trainval/test
    p_trainval, p_test, y_trainval, y_test = train_test_split(
        paths, y_all, test_size=args.test_size, random_state=42, stratify=y_all
    )
    # split: train/val (from trainval)
    val_ratio = args.val_size / (1.0 - args.test_size)
    p_train, p_val, y_train, y_val = train_test_split(
        p_trainval, y_trainval, test_size=val_ratio, random_state=42, stratify=y_trainval
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    train_ds = MelDataset(p_train, y_train, sr=args.sr, seconds=args.seconds)
    val_ds   = MelDataset(p_val,   y_val,   sr=args.sr, seconds=args.seconds)
    test_ds  = MelDataset(p_test,  y_test,  sr=args.sr, seconds=args.seconds)

    train_ld = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_ld   = DataLoader(val_ds,   batch_size=args.batch, shuffle=False)
    test_ld  = DataLoader(test_ds,  batch_size=args.batch, shuffle=False)

    model = TinyKWS_CNN(num_classes=len(le.classes_)).to(device)

    # ---- class weights to fight "predict other" collapse ----
    num_classes = len(le.classes_)
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float32)

    # inverse frequency weighting
    weights = counts.sum() / (counts + 1e-6)
    weights = weights / weights.mean()  # normalize so average weight ~ 1

    print("Train class counts:", dict(zip(le.classes_, counts.astype(int))))
    print("Class weights:", dict(zip(le.classes_, weights.round(3))))

    weights_t = torch.tensor(weights, dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights_t)


    opt = optim.Adam(model.parameters(), lr=args.lr)

    # train
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_ld:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * x.size(0)

        # quick val accuracy
        yv_true, yv_pred, _ = predict_all(model, val_ld, device)
        val_acc = accuracy_score(yv_true, yv_pred)
        print(f"Epoch {epoch:02d} | train_loss={total_loss/len(train_ds):.4f} | val_acc={val_acc:.3f}")

    # evaluate VAL + TEST
    for split_name, loader in [("VAL", val_ld), ("TEST", test_ld)]:
        y_true, y_pred, probs = predict_all(model, loader, device)
        acc = accuracy_score(y_true, y_pred)

        if "other" in le.classes_:
            other_idx = int(np.where(le.classes_ == "other")[0][0])
            fpr = fpr_other(y_true, y_pred, other_idx)
        else:
            other_idx = None
            fpr = float("nan")

        print(f"\n== {split_name} ==")
        print(f"Accuracy: {acc:.3f}")
        print(f"FPR_other (other predicted as command): {fpr:.3f}")
        print("\nConfusion matrix (rows=true, cols=pred):")
        print("Labels:", list(le.classes_))
        print(confusion_matrix(y_true, y_pred))
        print("\nPer-class report:")
        print(classification_report(y_true, y_pred, target_names=le.classes_, digits=3, zero_division=0))

        # Threshold sweep (TEST only)
        if split_name == "TEST" and other_idx is not None:
            p_other = probs[:, other_idx]
            print("\nThreshold sweep (reject if p_other >= τ):")
            for t in [0.3, 0.5, 0.7, 0.85, 0.95]:
                y_thresh = y_pred.copy()
                y_thresh[p_other >= t] = other_idx
                fpr_t = fpr_other(y_true, y_thresh, other_idx)
                print(f"τ={t:.2f} | FPR_other={fpr_t:.3f}")

if __name__ == "__main__":
    main()
