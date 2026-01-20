import streamlit as st
from transformers import pipeline
import PyPDF2
import docx
from deep_translator import GoogleTranslator
from gtts import gTTS
import io

# ---------------------------
# Page configuration
# ---------------------------
st.set_page_config(
    page_title="AI Document Summariser",
    layout="wide"
)

st.title("📄 Summarise your documents with AI Assistance.")
st.write(
    "Upload a PDF or DOCX file to generate an English summary, "
    "translate it to Tamil and Malayalam, and listen to the audio."
)

# ---------------------------
# Load summariser (cached)
# ---------------------------
@st.cache_resource
def load_summariser():
    return pipeline(
        "summarization",
        model="sshleifer/distilbart-cnn-12-6"
    )

with st.spinner("Loading AI summariser (first time only)..."):
    summariser = load_summariser()

# ---------------------------
# Translators (lightweight)
# ---------------------------
ta_translator = GoogleTranslator(source="en", target="ta")
ml_translator = GoogleTranslator(source="en", target="ml")

# ---------------------------
# File uploader
# ---------------------------
uploaded_file = st.file_uploader(
    "📤 Upload PDF or DOCX file",
    type=["pdf", "docx"]
)

# ---------------------------
# Helper functions
# ---------------------------
def extract_text(file):
    if file.name.lower().endswith(".pdf"):
        reader = PyPDF2.PdfReader(file)
        return " ".join(
            page.extract_text()
            for page in reader.pages
            if page.extract_text()
        )
    else:
        document = docx.Document(file)
        return " ".join(p.text for p in document.paragraphs)

def speak_text(text, lang):
    """
    Convert text to speech using gTTS.
    Limit text length to avoid errors.
    """
    tts = gTTS(text=text[:300], lang=lang)
    audio_bytes = io.BytesIO()
    tts.write_to_fp(audio_bytes)
    audio_bytes.seek(0)
    return audio_bytes

# ---------------------------
# Main logic
# ---------------------------
if uploaded_file:
    text = extract_text(uploaded_file)

    if not text.strip():
        st.error("❌ Could not extract text from the document.")
    else:
        st.success("✅ Text extracted successfully.")

        if st.button("🚀 Generate Summary, Translation & Audio"):
            # ---- Summarisation ----
            with st.spinner("Summarising document..."):
                summary = summariser(
                    text[:4000],   # safe limit
                    max_length=130,
                    min_length=60,
                    do_sample=False
                )[0]["summary_text"]

            st.subheader("📄 English Summary")
            st.write(summary)

            st.subheader("🔊 Listen (English)")
            st.audio(speak_text(summary, "en"), format="audio/mp3")

            # ---- Translation ----
            with st.spinner("Translating..."):
                tamil = ta_translator.translate(summary)
                malayalam = ml_translator.translate(summary)

            st.subheader("🇮🇳 Tamil Summary")
            st.write(tamil)
            st.subheader("🔊 Listen (Tamil)")
            st.audio(speak_text(tamil, "ta"), format="audio/mp3")

            st.subheader("🇮🇳 Malayalam Summary")
            st.write(malayalam)
            st.subheader("🔊 Listen (Malayalam)")
            st.audio(speak_text(malayalam, "ml"), format="audio/mp3")

st.markdown("---")

