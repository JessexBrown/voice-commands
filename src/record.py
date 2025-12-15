import argparse
import os
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

DEFAULT_CLASSES = ["open_browser", "open_game", "open_notepad", "mute_audio", "other"]

def record_clip(seconds: float, sr: int, device: int | None):
    x = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="float32", device=device)
    sd.wait()
    x = x.squeeze()
    # normalize lightly to prevent clipping from ruining features
    peak = np.max(np.abs(x)) + 1e-9
    x = 0.95 * x / peak
    return x

def next_index(folder: Path) -> int:
    existing = list(folder.glob("*.wav"))
    if not existing:
        return 0
    # filenames like 000012.wav
    nums = []
    for p in existing:
        try:
            nums.append(int(p.stem))
        except ValueError:
            pass
    return (max(nums) + 1) if nums else 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help=f"One of: {', '.join(DEFAULT_CLASSES)} (or your custom label)")
    ap.add_argument("--seconds", type=float, default=1.2)
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--device", type=int, default=None, help="Optional input device index")
    ap.add_argument("--root", default="data/raw", help="Root data folder")
    args = ap.parse_args()

    label = args.label.strip()
    out_dir = Path(args.root) / label
    out_dir.mkdir(parents=True, exist_ok=True)

    idx = next_index(out_dir)
    out_path = out_dir / f"{idx:06d}.wav"

    print(f"Recording {args.seconds:.2f}s @ {args.sr} Hz for label='{label}'")
    print("Speak AFTER the beep...")
    time.sleep(0.3)
    print("BEEP!")
    x = record_clip(args.seconds, args.sr, args.device)

    sf.write(out_path, x, args.sr)
    print(f"Saved: {out_path}")

if __name__ == "__main__":
    main()
