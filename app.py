"""PDF Q&A Chatbot: ask questions about a PDF using an LLM.

Pipeline: PDF -> text -> chunks -> TF-IDF retrieval -> prompt -> LLM answer.
"""
import os

import requests
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Groq exposes an OpenAI-compatible API; we call it with plain HTTP requests.
BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
CHUNK_SIZE = 800     # characters per chunk
CHUNK_OVERLAP = 150  # overlap so answers aren't cut at chunk edges
TOP_K = 4            # number of chunks sent to the LLM


def extract_text(file) -> str:
    reader = PdfReader(file)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    chunks, start = [], 0
    while start < len(text):
        chunk = text[start:start + size].strip()
        if chunk:
            chunks.append(chunk)
        start += size - overlap
    return chunks


@st.cache_resource(show_spinner=False)
def build_index(chunks_tuple):
    chunks = list(chunks_tuple)
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(chunks)
    return vectorizer, matrix


def retrieve(question, chunks, vectorizer, matrix, k=TOP_K):
    q_vec = vectorizer.transform([question])
    scores = cosine_similarity(q_vec, matrix).flatten()
    top = scores.argsort()[::-1][:k]
    return [(chunks[i], float(scores[i])) for i in top if scores[i] > 0]


PREFERRED = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant",
             "openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3-32b"]
SKIP = ("whisper", "orpheus", "guard", "tts", "playai")


@st.cache_data(show_spinner=False, ttl=600)
def list_models(api_key):
    """Ask Groq which models your key can use right now."""
    resp = requests.get(f"{BASE_URL}/models",
                        headers={"Authorization": f"Bearer {api_key}"}, timeout=30)
    resp.raise_for_status()
    ids = [m["id"] for m in resp.json()["data"]]
    return [i for i in ids if not any(s in i for s in SKIP)]


def ask_llm(api_key, model, question, context_chunks):
    context = "\n\n---\n\n".join(c for c, _ in context_chunks)
    system = (
        "You answer questions using ONLY the provided document excerpts. "
        "If the answer is not in the excerpts, say you could not find it in the document. "
        "Keep answers clear and concise."
    )
    user = f"Document excerpts:\n{context}\n\nQuestion: {question}"
    resp = requests.post(
        f"{BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": 0.2,
        },
        timeout=60,
    )
    if not resp.ok:
        raise RuntimeError(f"{resp.status_code}: {resp.text[:300]}")
    return resp.json()["choices"][0]["message"]["content"]


st.set_page_config(page_title="PDF Q&A Chatbot", page_icon="📄")
st.title("📄 PDF Q&A Chatbot")
st.caption("Upload a PDF and ask questions about it.")

api_key = os.getenv("LLM_API_KEY") or st.sidebar.text_input(
    "API key", type="password", help="Free key from console.groq.com/keys")
uploaded = st.file_uploader("Upload a PDF", type="pdf")

if "history" not in st.session_state:
    st.session_state.history = []

if uploaded and api_key:
    text = extract_text(uploaded)
    if not text.strip():
        st.error("No text found. This may be a scanned PDF.")
        st.stop()
    chunks = chunk_text(text)
    vectorizer, matrix = build_index(tuple(chunks))
    st.sidebar.success(f"Indexed {len(chunks)} chunks")
    try:
        models = list_models(api_key)
    except Exception as e:
        st.error(f"Could not fetch models. Check your API key. ({e})")
        st.stop()
    default = next((m for m in [MODEL] + PREFERRED if m in models), models[0])
    model = st.sidebar.selectbox("Model", models, index=models.index(default))

    for role, msg in st.session_state.history:
        st.chat_message(role).write(msg)

    if question := st.chat_input("Ask something about the document"):
        st.chat_message("user").write(question)
        hits = retrieve(question, chunks, vectorizer, matrix)
        if not hits:
            answer = "I couldn't find anything relevant in the document."
        else:
            with st.spinner("Thinking..."):
                try:
                    answer = ask_llm(api_key, model, question, hits)
                except Exception as e:
                    answer = f"LLM request failed: {e}"
        st.chat_message("assistant").write(answer)
        if hits:
            with st.expander("Sources used"):
                for chunk, score in hits:
                    st.markdown(f"**Relevance {score:.2f}**")
                    st.text(chunk)
        st.session_state.history += [("user", question), ("assistant", answer)]
else:
    st.info("Add your API key (sidebar) and upload a PDF to begin.")
