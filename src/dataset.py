from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

@dataclass
class Example:
    path: Path
    label: str

def load_examples(root: str = "data/raw") -> list[Example]:
    root_path = Path(root)
    if not root_path.exists():
        raise FileNotFoundError(f"Dataset root not found: {root_path.resolve()}")

    examples: list[Example] = []
    for label_dir in sorted([p for p in root_path.iterdir() if p.is_dir()]):
        label = label_dir.name
        for wav in sorted(label_dir.glob("*.wav")):
            examples.append(Example(path=wav, label=label))

    if not examples:
        raise RuntimeError(f"No .wav files found under {root_path.resolve()}")

    return examples
