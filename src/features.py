from __future__ import annotations
import numpy as np
import librosa

def mfcc_mean_std(
    wav_path: str,
    sr: int = 16000,
    n_mfcc: int = 20,
    n_fft: int = 512,
    hop_length: int = 160,
) -> np.ndarray:
    """
    Returns a fixed-size feature vector: [MFCC_means..., MFCC_stds...]
    Shape: (2 * n_mfcc,)
    """
    y, _ = librosa.load(wav_path, sr=sr, mono=True)

    # light trimming of leading/trailing silence helps a lot
    y, _ = librosa.effects.trim(y, top_db=25)

    # MFCCs over time: (n_mfcc, T)
    mfcc = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length
    )

    mu = mfcc.mean(axis=1)
    sd = mfcc.std(axis=1)

    feat = np.concatenate([mu, sd], axis=0).astype(np.float32)
    return feat
