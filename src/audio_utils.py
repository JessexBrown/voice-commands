from __future__ import annotations
import io
import numpy as np
import soundfile as sf

def wav_bytes_from_float32(y: np.ndarray, sr: int) -> bytes:
    """
    y: mono float32 array in [-1,1]
    returns: WAV bytes (PCM 16-bit)
    """
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()
