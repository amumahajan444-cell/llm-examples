import os
import streamlit as st
from google import genai
from google.genai import types

st.title("💬 My AI Chatbot")

api_key = os.environ.get("GEMINI_API_KEY")

if not api_key:
    with st.sidebar:
        api_key = st.text_input("Gemini API Key", type="password")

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
                system_instruction="You are a helpful, concise AI assistant."
            ),
        ):
            if chunk.text:
                yield chunk.text

    with st.chat_message("assistant"):
        reply = st.write_stream(stream_reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})
