import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tempfile

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# Windows PC: keep model cache on the D drive. Cloud/Linux: use default paths.
IS_WINDOWS = os.name == "nt"
if IS_WINDOWS and os.path.exists("D:\\"):
    os.environ["HF_HOME"] = r"D:\hf_cache"
    os.environ["HF_HUB_CACHE"] = r"D:\hf_cache\hub"

import streamlit as st
from dotenv import load_dotenv

from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import (
    extract_action_items,
    extract_key_decisions,
    extract_questions,
)
from core.rag_engine import build_rag_chain, ask_question

load_dotenv(override=True)

st.set_page_config(page_title="AI Video Assistant", page_icon="🎬", layout="wide")


# ---------- Pipeline ----------
def run_pipeline(source: str, language: str, status) -> dict:
    """Same steps as the CLI version, but reports progress to the UI."""
    status.update(label="Downloading / chunking audio...")
    chunks = process_input(source)
    if not chunks:
        raise ValueError(
            "No audio could be extracted from this file. Check that the file has "
            "an audio track and that ffmpeg is installed (packages.txt)."
        )

    # --- Diagnostics: show what the chunk files look like ---
    try:
        from pydub import AudioSegment
        for c in chunks[:5]:
            seg = AudioSegment.from_file(c)
            st.write(
                f"Chunk `{os.path.basename(str(c))}`: "
                f"{os.path.getsize(c) / 1024:.0f} KB, "
                f"{seg.duration_seconds:.1f} s, "
                f"loudest peak {seg.max_dBFS:.1f} dBFS"
            )
    except Exception as diag_err:
        st.write(f"Diagnostics failed: {diag_err}")

    status.update(label="Transcribing audio...")
    transcript = transcribe_all(chunks, language)
    if not transcript or not str(transcript).strip():
        raise ValueError(
            "Transcription returned no text. The audio may be silent or too short, "
            "or the transcription step failed on the server (check Whisper / "
            "SARVAM_API_KEY / ffmpeg)."
        )

    status.update(label="Generating title...")
    title = generate_title(transcript)

    status.update(label="Summarizing...")
    summary = summarize(transcript)

    status.update(label="Extracting action items, decisions, questions...")
    action_items = extract_action_items(transcript)
    decisions = extract_key_decisions(transcript)
    questions = extract_questions(transcript)

    status.update(label="Building RAG index for chat...")
    rag_chain = build_rag_chain(transcript)

    return {
        "title": title,
        "transcript": transcript,
        "summary": summary,
        "action_items": action_items,
        "key_decisions": decisions,
        "open_questions": questions,
        "rag_chain": rag_chain,
    }


# ---------- Session state ----------
if "result" not in st.session_state:
    st.session_state.result = None
if "messages" not in st.session_state:
    st.session_state.messages = []


# ---------- Sidebar: input ----------
with st.sidebar:
    st.header("🎬 Input")

    # On the hosted version, default to file upload (YouTube often blocks cloud servers)
    default_mode = 0 if IS_WINDOWS else 1
    input_mode = st.radio("Source type", ["YouTube URL", "Upload file"], index=default_mode)
    language = st.selectbox("Language", ["english", "hinglish"])

    source = None

    if input_mode == "YouTube URL":
        source = st.text_input("YouTube URL").strip() or None
        if not IS_WINDOWS:
            st.caption(
                "⚠️ YouTube blocks downloads from cloud servers, so this may fail "
                "on the hosted version. Use **Upload file** for reliable results."
            )
    else:
        uploaded = st.file_uploader(
            "Audio / video file",
            type=["mp3", "wav", "m4a", "mp4", "mkv", "webm", "ogg"],
        )
        if uploaded is not None:
            # Save to a temp file so process_input can take a path
            suffix = os.path.splitext(uploaded.name)[1]
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded.getbuffer())
                source = tmp.name

    run_clicked = st.button("🚀 Analyze", type="primary", use_container_width=True)

    if st.session_state.result and st.button("🗑️ Reset", use_container_width=True):
        st.session_state.result = None
        st.session_state.messages = []
        st.rerun()


# ---------- Run ----------
if run_clicked:
    if not source:
        st.sidebar.error("Please provide a YouTube URL or upload a file.")
    else:
        st.session_state.messages = []
        with st.status("Starting AI Video Assistant...", expanded=True) as status:
            try:
                st.session_state.result = run_pipeline(source, language, status)
                status.update(label="Done!", state="complete", expanded=False)
            except Exception as e:
                status.update(label="Failed", state="error")
                msg = str(e)
                if "403" in msg or "forbidden" in msg.lower() or "blocked" in msg.lower():
                    st.error(
                        "YouTube blocked the download from this server. "
                        "Please choose **Upload file** in the sidebar and upload the "
                        "audio/video instead."
                    )
                else:
                    st.error(f"Pipeline failed: {e}")


# ---------- Main view ----------
st.title("AI Video Assistant")

result = st.session_state.result
if result is None:
    st.info("Enter a YouTube URL or upload a file in the sidebar, then click **Analyze**.")
else:
    st.subheader(f"📌 {result['title']}")

    tab_summary, tab_items, tab_chat, tab_transcript = st.tabs(
        ["📋 Summary", "✅ Insights", "💬 Chat", "📝 Transcript"]
    )

    with tab_summary:
        st.markdown(result["summary"])

    with tab_items:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("#### ✅ Action Items")
            st.markdown(result["action_items"])
        with col2:
            st.markdown("#### 🔑 Key Decisions")
            st.markdown(result["key_decisions"])
        with col3:
            st.markdown("#### ❓ Open Questions")
            st.markdown(result["open_questions"])

    with tab_chat:
        # Replay history
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        if question := st.chat_input("Ask something about the video..."):
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    answer = ask_question(result["rag_chain"], question)
                st.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})

    with tab_transcript:
        st.text_area("Full transcript", result["transcript"], height=400)
        st.download_button(
            "⬇️ Download transcript",
            result["transcript"],
            file_name="transcript.txt",
        )