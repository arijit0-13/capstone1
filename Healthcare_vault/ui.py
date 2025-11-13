import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

# Streamlit page config
st.set_page_config(page_title="Healthcare Vault RAG Chat", page_icon="💊", layout="wide")

st.title("💊 Healthcare Vault — Local RAG Chat (Mistral + Ollama)")

st.markdown("""
Chat with your healthcare PDFs — all running **locally** using Ollama + LangChain.  
Uploads and embeddings stay on your device 🔒.
""")

# Sidebar for document operations
st.sidebar.header("📂 Document Tools")

uploaded_file = st.sidebar.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file is not None:
    with st.spinner("📤 Uploading PDF..."):
        response = requests.post(f"{API_URL}/upload", files={"file": uploaded_file.getvalue()})
        if response.ok:
            st.sidebar.success("✅ Upload complete!")
        else:
            st.sidebar.error(f"❌ Upload failed: {response.text}")

if st.sidebar.button("🧠 Ingest PDFs"):
    with st.spinner("Embedding and saving FAISS index..."):
        response = requests.post(f"{API_URL}/ingest")
        if response.ok:
            st.sidebar.success(response.json().get("message", "✅ Ingestion complete!"))
        else:
            st.sidebar.error(f"❌ Ingestion failed: {response.text}")

# --- Chat Section ---
st.subheader("💬 Ask Questions")

# Initialize session state for history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of dicts: {"role": "user"/"assistant", "content": text}

# Display chat messages
for msg in st.session_state.chat_history:
    if msg["role"] == "user":
        st.chat_message("user").markdown(msg["content"])
    else:
        st.chat_message("assistant").markdown(msg["content"])

# Chat input
if query := st.chat_input("Ask about your PDF..."):
    # Show user message immediately
    st.chat_message("user").markdown(query)
    st.session_state.chat_history.append({"role": "user", "content": query})

    # Prepare context (recent exchanges)
    conversation_context = "\n".join(
        [f"{m['role'].capitalize()}: {m['content']}" for m in st.session_state.chat_history[-5:]]
    )

    with st.spinner("🤔 Thinking..."):
        try:
            response = requests.post(
                f"{API_URL}/query",
                data={"query": f"{conversation_context}\n\nUser: {query}\nAssistant:"},
            )
            data = response.json()

            if "response" in data:
                answer = data["response"]
                st.chat_message("assistant").markdown(answer)
                st.session_state.chat_history.append({"role": "assistant", "content": answer})
            elif "error" in data:
                error_msg = data["error"]
                st.chat_message("assistant").markdown(f"⚠️ Error: {error_msg}")
            else:
                st.chat_message("assistant").markdown("⚠️ Unexpected response from backend.")
        except Exception as e:
            st.chat_message("assistant").markdown(f"❌ Failed to connect to backend: {str(e)}")

# Clear history button
if st.sidebar.button("🧹 Clear Chat History"):
    st.session_state.chat_history = []
    st.sidebar.success("Chat history cleared.")
