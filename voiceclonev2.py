"""
Voice Clone v2 - Streamlit front end.

Routing:
  Malayalam, Tamil          -> your own IndicF5 ZeroGPU Space (secret INDIC_SPACE)
  English, Arabic, European -> ResembleAI/Chatterbox-Multilingual-TTS (public ZeroGPU Space)

Secrets (.streamlit/secrets.toml or Streamlit Cloud settings):
  HF_TOKEN    = "hf_..."                      # your free HF read token (uses your daily GPU quota)
  INDIC_SPACE = "your-username/indic-voice-clone"
"""
import io
import os
import random
import re
import tempfile

import librosa
import numpy as np
import soundfile as sf
import streamlit as st
from gradio_client import Client, handle_file

SR = 24000
CHATTERBOX_SPACE = "ResembleAI/Chatterbox-Multilingual-TTS"

st.set_page_config(page_title="Voice Clone", page_icon="🎙️")


# ---------------------------- config ----------------------------
def secret(name):
    try:
        val = st.secrets.get(name)
        if val:
            return val
    except Exception:
        pass
    return os.environ.get(name)


HF_TOKEN = secret("HF_TOKEN")
INDIC_SPACE = secret("INDIC_SPACE")

# display name -> (language code, engine)
LANGS = {
    "Malayalam": ("ml", "indic"),
    "Tamil": ("ta", "indic"),
    "English": ("en", "cb"),
    "Arabic": ("ar", "cb"),
    "Hindi": ("hi", "cb"),
    "French": ("fr", "cb"),
    "German": ("de", "cb"),
    "Spanish": ("es", "cb"),
    "Italian": ("it", "cb"),
    "Portuguese": ("pt", "cb"),
    "Dutch": ("nl", "cb"),
    "Polish": ("pl", "cb"),
    "Russian": ("ru", "cb"),
    "Swedish": ("sv", "cb"),
    "Danish": ("da", "cb"),
    "Norwegian": ("no", "cb"),
    "Finnish": ("fi", "cb"),
    "Greek": ("el", "cb"),
    "Turkish": ("tr", "cb"),
}
CHUNK_CHARS = {"cb": 250, "indic": 400}


# ---------------------------- audio helpers ----------------------------
def cut_at_pause(y, sr, max_sec):
    """Shorten audio to <= max_sec, cutting at a pause rather than mid-word."""
    max_len = int(max_sec * sr)
    if len(y) <= max_len:
        return y
    intervals = librosa.effects.split(y, top_db=35)
    ends = [e for _, e in intervals if e <= max_len]
    cut = ends[-1] if ends and ends[-1] > 3 * sr else max_len
    return y[:cut]


def prepare_reference(raw_bytes, suffix, denoise, max_sec):
    """Mono 24 kHz, trim silence, optional denoise, cut length, normalise loudness."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(raw_bytes)
        src = f.name
    try:
        y, _ = librosa.load(src, sr=SR, mono=True)
    finally:
        os.remove(src)

    y, _ = librosa.effects.trim(y, top_db=35)
    if denoise:
        import noisereduce as nr
        y = nr.reduce_noise(y=y, sr=SR, stationary=True, prop_decrease=0.8)
    if max_sec:
        y = cut_at_pause(y, SR, max_sec)

    rms = float(np.sqrt(np.mean(y ** 2))) if len(y) else 0.0
    if rms > 0:
        y = y * (10 ** (-20 / 20) / rms)          # about -20 dBFS
    peak = float(np.abs(y).max()) if len(y) else 0.0
    if peak > 0.98:
        y = y * (0.98 / peak)
    y = y.astype(np.float32)

    out = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    sf.write(out, y, SR)
    return out, len(y) / SR


def split_long(sentence, max_chars):
    out = []
    while len(sentence) > max_chars:
        cut = sentence.rfind(",", 0, max_chars)
        if cut < max_chars // 2:
            cut = sentence.rfind(" ", 0, max_chars)
        if cut <= 0:
            cut = max_chars - 1
        out.append(sentence[: cut + 1].strip())
        sentence = sentence[cut + 1:].strip()
    if sentence:
        out.append(sentence)
    return out


def chunk_text(text, max_chars):
    text = re.sub(r"[ \t]+", " ", text.strip())
    sentences = [s.strip() for s in re.split(r"(?<=[.!?।॥؟])\s+|\n+", text) if s.strip()]
    chunks, cur = [], ""
    for s in sentences:
        for piece in split_long(s, max_chars):
            if cur and len(cur) + 1 + len(piece) > max_chars:
                chunks.append(cur)
                cur = piece
            else:
                cur = f"{cur} {piece}".strip()
    if cur:
        chunks.append(cur)
    return chunks


def find_audio(result):
    items = result if isinstance(result, (list, tuple)) else [result]
    for x in items:
        if isinstance(x, dict):
            x = x.get("path") or x.get("value") or x.get("name")
        if isinstance(x, str) and x.lower().endswith((".wav", ".mp3", ".flac", ".ogg", ".m4a")):
            return x
    return None


def load_audio(path):
    y, sr = sf.read(path, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return y.astype(np.float32)


def join_audio(chunks, gap_sec=0.2):
    fade = int(0.01 * SR)
    silence = np.zeros(int(gap_sec * SR), dtype=np.float32)
    out = []
    for i, c in enumerate(chunks):
        c = c.copy()
        if len(c) > 2 * fade:
            c[:fade] *= np.linspace(0, 1, fade)
            c[-fade:] *= np.linspace(1, 0, fade)
        if i:
            out.append(silence)
        out.append(c)
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def to_wav_bytes(y):
    buf = io.BytesIO()
    sf.write(buf, y, SR, format="WAV")
    return buf.getvalue()


# ---------------------------- backends ----------------------------
@st.cache_resource(show_spinner=False)
def get_client(space_id):
    if not HF_TOKEN:
        return Client(space_id)
    try:
        return Client(space_id, token=HF_TOKEN)        # gradio_client 2.x
    except TypeError:
        return Client(space_id, hf_token=HF_TOKEN)     # gradio_client 1.x


def run_chatterbox(chunks, code, ref_path, exaggeration, temperature, cfg, seed, tick):
    client = get_client(CHATTERBOX_SPACE)
    outs = []
    for c in chunks:
        r = client.predict(c, code, handle_file(ref_path), exaggeration, temperature, seed, cfg,
                           api_name="/generate_tts_audio")
        path = find_audio(r)
        if not path:
            raise RuntimeError(f"unexpected response: {r}")
        outs.append(load_audio(path))
        tick()
    return join_audio(outs)


def run_indic(chunks, code, ref_path, ref_text, tick):
    client = get_client(INDIC_SPACE)
    outs = []
    for c in chunks:
        r = client.predict(c, handle_file(ref_path), ref_text or "", code, api_name="/synthesize")
        path = find_audio(r[0] if isinstance(r, (list, tuple)) else r)
        if not path:
            raise RuntimeError(f"unexpected response: {r}")
        if isinstance(r, (list, tuple)) and len(r) > 1 and not ref_text:
            ref_text = r[1]      # reuse the auto transcript for the remaining chunks
        outs.append(load_audio(path))
        tick()
    return join_audio(outs), ref_text


def friendly_error(e):
    msg = str(e)
    low = msg.lower()
    if "quota" in low or "gpu" in low and "exceed" in low:
        return "Daily free GPU quota used up. It resets every 24 hours."
    if "sleeping" in low or "building" in low or "503" in low:
        return "The backend Space is waking up or rebuilding. Wait a minute and retry."
    if "401" in low or "403" in low or "unauthorized" in low:
        return "Access denied. Check HF_TOKEN in secrets."
    return msg


# ---------------------------- UI ----------------------------
st.title("🎙️ Voice Clone")
st.caption("Short reference voice + text → the text spoken in that voice.")

if "history" not in st.session_state:
    st.session_state.history = []
if "ref_text" not in st.session_state:
    st.session_state.ref_text = ""

lang_name = st.selectbox("Language of the text", list(LANGS), index=0)
code, engine = LANGS[lang_name]
indic_ready = engine != "indic" or bool(INDIC_SPACE)
if not indic_ready:
    st.warning("Malayalam and Tamil need your own IndicF5 Space. Add INDIC_SPACE to secrets once it's deployed.")
if not HF_TOKEN:
    st.info("Tip: add a free HF_TOKEN in secrets so requests use your own GPU quota.")

st.subheader("1. Reference voice")
st.write("6–12 seconds of clean speech works best. No music.")
tab_up, tab_mic = st.tabs(["Upload", "Record"])
with tab_up:
    uploaded = st.file_uploader("Upload audio", type=["wav", "mp3", "m4a", "ogg", "flac"])
with tab_mic:
    recorded = st.audio_input("Record your voice")
ref = recorded or uploaded
if ref:
    st.audio(ref)
denoise = st.checkbox("Reduce background noise", value=False,
                      help="Helps with fan or room noise. Leave off for clean recordings.")

ref_text = ""
if engine == "indic":
    ref_text = st.text_area(
        "Exact words spoken in the reference (optional)",
        value=st.session_state.ref_text,
        help="Leave blank to auto-transcribe. If the auto transcript has mistakes, fix it here for better results.",
    )

st.subheader("2. Text to speak")
text = st.text_area("Text", height=150, max_chars=3000, placeholder="Type what the cloned voice should say...")

with st.expander("Delivery and options"):
    takes = st.slider("Number of takes", 1, 3, 1, help="Each take uses GPU quota.")
    if engine == "cb":
        exaggeration = st.slider("Emotion / expressiveness", 0.25, 2.0, 0.5, 0.05,
                                 help="0.5 is neutral. Higher is more dramatic; very high can be unstable.")
        pace = st.slider("Pace / guidance", 0.2, 1.0, 0.5, 0.05,
                         help="Lower gives slower, more deliberate speech.")
        temperature = st.slider("Variation", 0.05, 2.0, 0.8, 0.05)
        cross_lang = st.checkbox("Reference voice is in a different language",
                                 help="Removes the reference's accent from the output.")
    else:
        st.caption("Emotion follows the reference clip. Record the reference in the mood you want.")

consent = st.checkbox("I confirm this is my own voice, or I have the speaker's permission to clone it.")

can_run = bool(ref and text.strip() and consent and indic_ready)
if st.button("Generate", type="primary", disabled=not can_run):
    ref_path = None
    try:
        suffix = os.path.splitext(getattr(ref, "name", "ref.wav"))[1] or ".wav"
        keep_full = engine == "indic" and ref_text.strip()
        max_sec = None if keep_full else (12 if engine == "indic" else 15)
        with st.spinner("Preparing reference..."):
            ref_path, dur = prepare_reference(ref.getvalue(), suffix, denoise, max_sec)
        if dur < 3:
            st.warning(f"Reference is only {dur:.1f}s after trimming. Results may be poor.")

        chunks = chunk_text(text, CHUNK_CHARS[engine])
        total = len(chunks) * takes
        bar = st.progress(0.0, text="Generating... the first request can take a minute.")
        done = [0]

        def tick():
            done[0] += 1
            bar.progress(done[0] / total, text=f"Generating {done[0]}/{total}")

        results = []
        for t in range(takes):
            if engine == "cb":
                seed = random.randint(1, 2**31 - 1)
                cfg = 0.0 if cross_lang else pace
                audio = run_chatterbox(chunks, code, ref_path, exaggeration, temperature, cfg, seed, tick)
            else:
                audio, used = run_indic(chunks, code, ref_path, ref_text.strip(), tick)
                if not ref_text.strip() and used:
                    st.session_state.ref_text = used
                    ref_text = used
            results.append(audio)
        bar.empty()

        st.success("Done!")
        if engine == "indic" and st.session_state.ref_text:
            st.caption(f"Reference transcript used: {st.session_state.ref_text}")
        for i, audio in enumerate(results, 1):
            wav = to_wav_bytes(audio)
            label = f"{lang_name} – take {i}" if takes > 1 else lang_name
            st.markdown(f"**{label}**")
            st.audio(wav, format="audio/wav")
            st.download_button("Download", wav, f"cloned_{code}_{i}.wav", "audio/wav", key=f"dl_{i}")
            st.session_state.history.insert(0, (f"{label}: {text.strip()[:40]}", wav))
        st.session_state.history = st.session_state.history[:5]
    except Exception as e:
        st.error(friendly_error(e))
    finally:
        if ref_path and os.path.exists(ref_path):
            os.remove(ref_path)

if st.session_state.history:
    with st.expander("Recent generations"):
        for i, (label, wav) in enumerate(st.session_state.history):
            st.caption(label)
            st.audio(wav, format="audio/wav")

st.divider()
st.caption("Only clone voices you own or have permission to use. Do not use for impersonation or fraud.")
