from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

class TinyKWS_CNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)

        self.dropout = nn.Dropout(0.10)
        self.fc1 = nn.Linear(64, 64)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        # x: (B, 1, n_mels, T)
        x = self.pool(F.relu(self.conv1(x)))  # -> (B,16,*,*)
        x = self.pool(F.relu(self.conv2(x)))  # -> (B,32,*,*)
        x = self.pool(F.relu(self.conv3(x)))  # -> (B,64,*,*)

        # global average pool over time/freq
        x = x.mean(dim=[2, 3])               # -> (B,64)

        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x
