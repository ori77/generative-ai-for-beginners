import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)
client = OpenAI()

st.title("Luna Chat")
persona = st.sidebar.text_area("System prompt", "You are a friendly, concise tutor.")
if st.sidebar.button("New chat") or "history" not in st.session_state:
    st.session_state.history = []

for m in st.session_state.history:
    st.chat_message(m["role"]).write(m["content"])

if prompt := st.chat_input("Ask something"):
    st.session_state.history.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)

    def stream():
        with client.responses.create(
            model="gpt-6-luna",
            instructions=persona,
            input=st.session_state.history[-20:],
            stream=True,
            store=False,
        ) as events:
            for e in events:
                if e.type == "response.output_text.delta":
                    yield e.delta

    with st.chat_message("assistant"):
        reply = st.write_stream(stream())
    st.session_state.history.append({"role": "assistant", "content": reply})