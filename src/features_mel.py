from __future__ import annotations
import numpy as np
import librosa

def logmel_fixed(
    wav_path: str,
    sr: int = 16000,
    seconds: float = 1.2,
    n_mels: int = 64,
    n_fft: int = 512,
    hop_length: int = 160,
) -> np.ndarray:
    """
    Returns a fixed-size log-mel spectrogram with shape (n_mels, T).
    We force fixed length by padding/truncating waveform to seconds*sr.
    """
    y, _ = librosa.load(wav_path, sr=sr, mono=True)

    target_len = int(sr * seconds)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        y = y[:target_len]

    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels, power=2.0
    )
    logS = librosa.power_to_db(S, ref=np.max).astype(np.float32)

    # Normalize per-sample to help training stability
    mu = logS.mean()
    sd = logS.std() + 1e-6
    logS = (logS - mu) / sd

    return logS  # (n_mels, T)
