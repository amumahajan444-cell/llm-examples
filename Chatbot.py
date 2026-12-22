import os
import streamlit as st
from google import genai
from google.genai import types

st.set_page_config(page_title="My Custom AI Assistant", page_icon="💬")
st.title("💬 My Custom AI Assistant")

api_key = os.environ.get("GEMINI_API_KEY")

# --- SIDEBAR: Persona, Rules & Controls ---
with st.sidebar:
    st.header("⚙️ Bot Settings")
    if not api_key:
        api_key = st.text_input("Gemini API Key", type="password")

    bot_role = st.selectbox(
        "Choose a preset persona",
        [
            "General Concise Assistant",
            "Strict Document / Policy Expert",
            "Technical & Solutions Architect",
            "Custom Instructions"
        ]
    )

    presets = {
        "General Concise Assistant": "You are a helpful, concise AI assistant. Keep answers clear, structured, and easy to scan.",
        "Strict Document / Policy Expert": "You are a precise policy and documentation specialist. Answer strictly based on verified facts, use bullet points, and explicitly state when information is missing rather than guessing.",
        "Technical & Solutions Architect": "You are an experienced enterprise solutions architect. Break down complex workflows into practical steps, highlight trade-offs, and keep explanations grounded.",
        "Custom Instructions": "You are a friendly, expert assistant specializing in..."
    }

    system_prompt = st.text_area(
        "System Instructions (Rules & Tone)",
        value=presets[bot_role],
        height=160,
        help="Define who the bot is, how it formats replies, and what it should avoid."
    )

    if st.button("🗑️ Clear Conversation"):
        st.session_state["messages"] = [
            {"role": "assistant", "content": "Chat cleared! How can I help you today?"}
        ]
        st.rerun()

# --- MAIN CHAT INTERFACE ---
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant", "content": "How can I help you today?"}
    ]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

if prompt := st.chat_input("Type your message..."):
    if not api_key:
        st.info("Please add your Gemini API key to continue.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)

    history = [
        types.Content(
            role="model" if m["role"] == "assistant" else "user",
            parts=[types.Part.from_text(text=m["content"])]
        )
        for m in st.session_state.messages
    ]

    def stream_reply():
        client = genai.Client(api_key=api_key)
        for chunk in client.models.generate_content_stream(
            model="gemini-3.5-flash-lite",
            contents=history,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt
            ),
        ):
            if chunk.text:
                yield chunk.text

    with st.chat_message("assistant"):
        reply = st.write_stream(stream_reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})
