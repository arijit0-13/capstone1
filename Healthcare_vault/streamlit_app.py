# streamlit_app.py
import streamlit as st
import requests

API_URL = "http://localhost:8000"

st.title("Healthcare Regulation Vault — Chat")
session_id = st.session_state.get("session_id", "user1")
if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    if m["role"] == "user":
        st.chat_message("user").write(m["content"])
    else:
        st.chat_message("assistant").write(m["content"])

if prompt := st.chat_input("Ask about HIPAA / privacy"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    # call backend
    r = requests.post(f"{API_URL}/query", json={"session_id": session_id, "question": prompt})
    ans = r.json().get("answer", "")
    st.session_state.messages.append({"role": "assistant", "content": ans})
    st.experimental_rerun()
