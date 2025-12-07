import streamlit as st
import requests

BACKEND_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Repo Assistant", layout="wide")
st.title("NFON / Multi-Repo Code Assistant")

# Sidebar: repo management
st.sidebar.header("Repository Management")

if "repos" not in st.session_state:
    st.session_state.repos = []

# Fetch repos from backend
try:
    resp = requests.get(f"{BACKEND_URL}/repos", timeout=5)
    st.session_state.repos = resp.json()
except Exception:
    st.sidebar.warning("Could not load repo list from backend.")

repo_names = [r["repo_id"] for r in st.session_state.repos]
selected_repo = st.sidebar.selectbox("Select repo", options=repo_names or ["<none>"])

st.sidebar.subheader("Ingest new GitHub repo")
new_repo_url = st.sidebar.text_input("GitHub URL", "")
new_repo_name = st.sidebar.text_input("Optional display name", "")

if st.sidebar.button("Ingest repo"):
    if not new_repo_url:
        st.sidebar.error("Please enter a GitHub URL.")
    else:
        with st.spinner("Ingesting repository..."):
            try:
                resp = requests.post(
                    f"{BACKEND_URL}/ingest_repo",
                    json={"repo_url": new_repo_url, "name": new_repo_name or None},
                    timeout=60 * 10,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    st.sidebar.success(f"Repo ingested: {data['repo_id']}")
                else:
                    st.sidebar.error(f"Error: {resp.text}")
            except Exception as e:
                st.sidebar.error(f"Exception: {e}")

st.write("---")

if not repo_names:
    st.info("No repositories ingested yet. Add one in the sidebar.")
else:
    st.write(f"### Chatting about repo: `{selected_repo}`")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    user_message = st.text_input("Ask a question about this repo:", "")

    if st.button("Send") and user_message and selected_repo != "<none>":
        with st.spinner("Thinking..."):
            try:
                resp = requests.post(
                    f"{BACKEND_URL}/chat",
                    json={"repo_id": selected_repo, "message": user_message},
                    timeout=60,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    st.session_state.chat_history.append(
                        {
                            "user": user_message,
                            "answer": data.get("answer", ""),
                            "mode": data.get("mode", ""),
                            "sources": data.get("sources", []),
                        }
                    )
                else:
                    st.error(f"Error from backend: {resp.text}")
            except Exception as e:
                st.error(f"Exception calling backend: {e}")

    # Display chat history
    for turn in st.session_state.chat_history:
        st.markdown(f"**You:** {turn['user']}")
        st.markdown(f"**Assistant ({turn['mode']}):** {turn['answer']}")
        if turn["sources"]:
            with st.expander("Sources"):
                st.json(turn["sources"])
        st.write("---")