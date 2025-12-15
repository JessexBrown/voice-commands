from __future__ import annotations
import numpy as np
import torch
import librosa
from transformers import Wav2Vec2Processor, Wav2Vec2Model

class Wav2Vec2Embedder:
    def __init__(self, model_name: str = "facebook/wav2vec2-base"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = Wav2Vec2Processor.from_pretrained(model_name)
        self.model = Wav2Vec2Model.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def extract(self, wav_path: str, sr: int = 16000) -> np.ndarray:
        # load audio
        y, _ = librosa.load(wav_path, sr=sr, mono=True)

        inputs = self.processor(
            y,
            sampling_rate=sr,
            return_tensors="pt",
            padding=True
        )

        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        outputs = self.model(**inputs)

        # outputs.last_hidden_state: (1, T, D)
        feats = outputs.last_hidden_state.squeeze(0)  # (T, D)

        # mean pool over time
        emb = feats.mean(dim=0).cpu().numpy()  # (D,)
        return emb.astype(np.float32)
    
    @torch.no_grad()
    def extract_from_array(self, y: np.ndarray, sr: int = 16000) -> np.ndarray:
        inputs = self.processor(
            y,
            sampling_rate=sr,
            return_tensors="pt",
            padding=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        outputs = self.model(**inputs)
        feats = outputs.last_hidden_state.squeeze(0)  # (T, D)
        emb = feats.mean(dim=0).cpu().numpy()
        return emb.astype(np.float32)

