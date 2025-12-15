from __future__ import annotations
import numpy as np
import sounddevice as sd

def record(seconds: float = 1.2, sr: int = 16000, device: int | None = None) -> np.ndarray:
    x = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="float32", device=device)
    sd.wait()
    x = x.squeeze()
    # light normalize
    peak = float(np.max(np.abs(x)) + 1e-9)
    x = (0.95 / peak) * x
    return x.astype(np.float32)
