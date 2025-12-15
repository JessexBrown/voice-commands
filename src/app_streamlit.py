from __future__ import annotations
import pickle
import numpy as np
import streamlit as st

from mic import record
from features_w2v import Wav2Vec2Embedder
from actions import dispatch_action
from audio_utils import wav_bytes_from_float32

import os, time
import soundfile as sf

from pathlib import Path
import traceback




SR = 16000
SECONDS = 1.2
MODEL_PATH = "artifacts/w2v_lr.pkl"

@st.cache_resource
def load_embedder():
    return Wav2Vec2Embedder()

@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        obj = pickle.load(f)
    return obj["clf"], np.array(obj["classes"])

def main():
    st.set_page_config(page_title="Voice Command Demo", layout="centered")
    st.title("🎙️ Voice Command Recognition Demo")
    st.write("Records a short clip from your mic and predicts one of your commands.")

    clf, classes = load_model()
    embedder = load_embedder()

    col1, col2 = st.columns(2)
    with col1:
        seconds = st.slider("Clip length (seconds)", 0.6, 2.0, SECONDS, 0.1)
    with col2:
        st.caption("Tip: speak right after clicking Record.")

    # Safety threshold option (optional)
    tau = st.slider("Reject as 'other' if p(other) ≥ τ", 0.0, 1.0, 0.30, 0.05)

    st.subheader("Execution")
    execute = st.checkbox("✅ Enable command execution (dangerous)", value=False)
    dry_run = st.checkbox("🧪 Dry run (show what would happen, don’t execute)", value=True)

    playback = st.checkbox("🔊 Playback recorded audio", value=True)


    browser_url = st.text_input("Browser URL", value="https://www.google.com")
    game_exe_path = st.text_input("Game EXE path (Windows)", value="")
    min_conf = st.slider("Minimum confidence to execute", 0.0, 1.0, 0.70, 0.05)





    if st.button("🔴 Record & Predict", type="primary"):
        st.info("Recording...")
        y = record(seconds=seconds, sr=SR)

        st.session_state["last_audio"] = y
        st.session_state["last_sr"] = SR
        st.session_state["last_seconds"] = seconds


        # Playback for debugging
        wav_bytes = wav_bytes_from_float32(y, SR)
        if playback:
            st.subheader("Recorded clip (playback)")
            st.audio(wav_bytes, format="audio/wav")

        st.info("Embedding (wav2vec2) + predicting...")
        emb = embedder.extract_from_array(y, sr=SR).reshape(1, -1)

        probs = clf.predict_proba(emb)[0]
        top_p = float(np.max(probs))
        pred_idx = int(np.argmax(probs))
        pred_label = str(classes[pred_idx])

        st.session_state["last_pred_label"] = pred_label
        st.session_state["last_top_p"] = float(np.max(probs))
        st.session_state["last_probs"] = probs


        # apply reject rule
        if "other" in classes:
            other_idx = int(np.where(classes == "other")[0][0])
            if probs[other_idx] >= tau:
                pred_label = "other"

        st.success(f"Prediction: **{pred_label}**")

        # show probabilities table
        st.subheader("Probabilities")
        for label, p in sorted(zip(classes, probs), key=lambda x: x[1], reverse=True):
            st.write(f"- `{label}`: **{p:.3f}**")

        st.subheader("Action")
        st.write(f"Top confidence: **{top_p:.3f}**")

        if pred_label == "other":
            st.info("Rejected as 'other' — no action will run.")
        else:
            if not execute:
                st.warning("Execution is disabled. Enable it to run actions.")
            elif top_p < min_conf:
                st.warning(f"Confidence {top_p:.3f} < {min_conf:.2f}. Not executing.")
            else:
                # Preview & execute
                st.write(f"Predicted command: `{pred_label}`")
                if dry_run:
                    st.info("Dry run enabled: would execute this action, but not running it.")
                else:
                    res = dispatch_action(
                        pred_label,
                        browser_url=browser_url,
                        game_exe_path=game_exe_path
                    )
                    if res.ok:
                        st.success(res.message)
                    else:
                        st.error(res.message)

    st.divider()
    st.subheader("Debug")

    # Show where the app is running from
    cwd = Path.cwd()
    st.caption(f"Working directory: `{cwd}`")

    if "last_audio" not in st.session_state:
        st.caption("Record something first to enable saving.")
    else:
        true_label = st.text_input(
            "Optional: true label (for later)",
            value="",
            placeholder="e.g. open_browser / other"
        )

        if st.button("💾 Save last recorded clip", type="secondary"):
            try:
                debug_dir = cwd / "debug_wavs"
                debug_dir.mkdir(parents=True, exist_ok=True)

                pred = st.session_state.get("last_pred_label", "unknown")
                conf = float(st.session_state.get("last_top_p", 0.0))
                ts = int(time.time())

                def clean(s: str) -> str:
                    return "".join(c for c in s if c.isalnum() or c in "-_")

                pred_clean = clean(str(pred))
                true_clean = clean(str(true_label))

                true_part = f"__true-{true_clean}" if true_clean else ""
                out_path = debug_dir / f"{ts}__pred-{pred_clean}{true_part}__p-{conf:.3f}.wav"

                y_save = st.session_state["last_audio"]
                sr_save = int(st.session_state["last_sr"])

                sf.write(str(out_path), y_save, sr_save)

                st.success(f"Saved file: `{out_path}`")
                # show what's in the folder
                files = sorted([p.name for p in debug_dir.glob("*.wav")])
                st.write(f"debug_wavs contains {len(files)} wav file(s):")
                st.code("\n".join(files) if files else "(none)")

            except Exception as e:
                st.error(f"Save failed: {e}")
                st.code(traceback.format_exc())





if __name__ == "__main__":
    main()
