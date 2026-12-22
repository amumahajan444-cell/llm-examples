import io
import os
import re
import streamlit as st
from pypdf import PdfReader
from docx import Document
from google import genai
from google.genai import types

st.set_page_config(page_title="My Document & AI Assistant", page_icon="📄")
st.title("📄 My Document & AI Assistant")

api_key = os.environ.get("GEMINI_API_KEY")

def extract_text_from_file(uploaded_file) -> str:
    file_name = uploaded_file.name.lower()
    if file_name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(uploaded_file.getvalue()))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    elif file_name.endswith(".docx"):
        doc = Document(io.BytesIO(uploaded_file.getvalue()))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    else:
        return uploaded_file.getvalue().decode("utf-8", errors="ignore")

def get_relevant_context(full_text: str, query: str, max_chars: int = 18000) -> str:
    if len(full_text) <= max_chars:
        return full_text
    # Split document into ~1,500-character chunks
    chunks = [full_text[i:i+1500] for i in range(0, len(full_text), 1300)]
    query_words = set(re.findall(r"\w{3,}", query.lower()))
    scored_chunks = []
    for idx, chunk in enumerate(chunks):
        chunk_lower = chunk.lower()
        score = sum(chunk_lower.count(w) for w in query_words)
        scored_chunks.append((score, idx, chunk))
    # Pick top matching chunks and keep them in original document order
    top_chunks = sorted(scored_chunks, key=lambda x: x[0], reverse=True)[:12]
    top_chunks.sort(key=lambda x: x[1])
    return "\n...\n".join(c[2] for c in top_chunks)

# --- SIDEBAR: Persona, Document Upload & Controls ---
with st.sidebar:
    st.header("📂 Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload documents (PDF, DOCX, TXT, CSV)",
        type=["pdf", "docx", "txt", "csv", "md"],
        accept_multiple_files=True
    )

    doc_context = ""
    if uploaded_files:
        extracted_sections = []
        for f in uploaded_files:
            text = extract_text_from_file(f)
            extracted_sections.append(f"--- FILE: {f.name} ---\n{text}")
        doc_context = "\n\n".join(extracted_sections)
        st.success(f"Loaded {len(uploaded_files)} file(s) ({len(doc_context):,} chars)")

    st.divider()
    st.header("⚙️ Bot Settings")
    if not api_key:
        api_key = st.text_input("Gemini API Key", type="password")

    bot_role = st.selectbox(
        "Choose a preset persona",
        [
            "Strict Document / Policy Expert",
            "General Concise Assistant",
            "Technical & Solutions Architect",
            "Custom Instructions"
        ]
    )

    presets = {
        "Strict Document / Policy Expert": "You are a precise documentation specialist. Answer questions strictly using the provided document excerpts. Cite the file name when possible, use bullet points, and clearly state if the answer is not in the excerpts.",
        "General Concise Assistant": "You are a helpful, concise AI assistant. Use any provided document excerpts when relevant, and keep answers clear and structured.",
        "Technical & Solutions Architect": "You are an experienced enterprise solutions architect. Analyze the provided document excerpts carefully and break down answers into actionable steps.",
        "Custom Instructions": "You are a friendly, expert assistant specializing in..."
    }

    system_prompt = st.text_area(
        "System Instructions",
        value=presets[bot_role],
        height=140
    )

    if st.button("🗑️ Clear Conversation"):
        st.session_state["messages"] = [
            {"role": "assistant", "content": "Chat cleared! Upload a document or ask a question."}
        ]
        st.rerun()

# --- MAIN CHAT INTERFACE ---
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant", "content": "Upload a PDF, Word, CSV, or text file in the sidebar—or ask me anything!"}
    ]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

if prompt := st.chat_input("Ask a question about your documents..."):
    if not api_key:
        st.info("Please add your Gemini API key to continue.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)

    full_instructions = system_prompt
    if doc_context:
        relevant_excerpts = get_relevant_context(doc_context, prompt)
        full_instructions += f"\n\nRELEVANT DOCUMENT EXCERPTS:\n{relevant_excerpts}"

    # Keep only the last 8 messages to prevent conversation history bloat
    recent_messages = st.session_state.messages[-8:]
    history = [
        types.Content(
            role="model" if m["role"] == "assistant" else "user",
            parts=[types.Part.from_text(text=m["content"])]
        )
        for m in recent_messages
    ]

    def stream_reply():
        client = genai.Client(api_key=api_key)
        for chunk in client.models.generate_content_stream(
            model="gemini-3.5-flash-lite",
            contents=history,
            config=types.GenerateContentConfig(
                system_instruction=full_instructions
            ),
        ):
            if chunk.text:
                yield chunk.text

    with st.chat_message("assistant"):
        reply = st.write_stream(stream_reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})
