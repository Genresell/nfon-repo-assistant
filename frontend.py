"""
frontend.py

Responsibilities:
- Provide a Streamlit UI to:
  - Ingest GitHub repos
  - Select an ingested repo
  - Ask questions and display answers

This module does NOT contain business logic; it only calls the backend API.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Optional

import os
import requests
import streamlit as st


@dataclass
class RepoSummary:
    repo_id: str
    name: str
    url: str


class BackendClient:
    """
    HTTP client for the FastAPI backend.
    """

    def __init__(self, base_url: str) -> None:
        self._base_url = base_url.rstrip("/")

    def ingest_repo(self, repo_url: str, name: Optional[str] = None) -> str:
        payload = {"repo_url": repo_url, "name": name}
        resp = requests.post(f"{self._base_url}/ingest_repo", json=payload, timeout=600)
        resp.raise_for_status()
        data = resp.json()
        return data["repo_id"]

    def list_repos(self) -> List[RepoSummary]:
        resp = requests.get(f"{self._base_url}/repos", timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return [RepoSummary(**repo) for repo in data]

    def chat(self, repo_id: str, message: str) -> Dict:
        payload = {"repo_id": repo_id, "message": message}
        resp = requests.post(f"{self._base_url}/chat", json=payload, timeout=120)
        resp.raise_for_status()
        return resp.json()


def _get_backend_client() -> BackendClient:
    base_url = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
    return BackendClient(base_url=base_url)


def main() -> None:
    st.set_page_config(page_title="NFON Repo Assistant", layout="wide")
    st.title("NFON Repo Assistant – Hybrid KG + RAG")

    backend = _get_backend_client()

    # Sidebar: ingestion & repo selection
    with st.sidebar:
        st.header("Repository Control")

        if "repos" not in st.session_state:
            st.session_state["repos"] = []

        # Refresh repo list
        if st.button("🔄 Refresh Repos"):
            st.session_state["repos"] = backend.list_repos()

        # Initial load
        if not st.session_state["repos"]:
            st.session_state["repos"] = backend.list_repos()

        repos: List[RepoSummary] = st.session_state["repos"]

        repo_options = {f"{r.name} ({r.repo_id})": r for r in repos}
        selected_label = None
        if repo_options:
            selected_label = st.selectbox("Select Repo", list(repo_options.keys()))
        else:
            st.info("No repos ingested yet.")

        st.markdown("---")
        st.subheader("Ingest New Repo")

        new_repo_url = st.text_input("GitHub URL", placeholder="https://github.com/org/repo.git")
        new_repo_name = st.text_input("Display Name (optional)")

        if st.button("Ingest Repo"):
            if not new_repo_url:
                st.error("Please provide a GitHub URL.")
            else:
                with st.spinner("Ingesting repository... this may take a few minutes."):
                    try:
                        repo_id = backend.ingest_repo(new_repo_url, new_repo_name or None)
                        st.success(f"Ingested repo: {repo_id}")
                        st.session_state["repos"] = backend.list_repos()
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"Failed to ingest repo: {exc}")

    # Main: chat interface
    st.header("Chat with the Repository")

    if not repo_options:
        st.warning("Please ingest a repo first.")
        return

    selected_repo = repo_options[selected_label] if selected_label else None
    st.write(f"**Selected Repo:** `{selected_repo.repo_id}` – {selected_repo.url}")

    user_input = st.text_area("Ask a question about this repo:", height=120)

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    if st.button("Ask"):
        if not user_input.strip():
            st.warning("Please enter a question.")
        elif not selected_repo:
            st.warning("Please select a repository.")
        else:
            with st.spinner("Thinking..."):
                try:
                    response = backend.chat(selected_repo.repo_id, user_input)
                    st.session_state["chat_history"].append(
                        {
                            "question": user_input,
                            "answer": response.get("answer", ""),
                            "mode": response.get("mode", "unknown"),
                            "sources": response.get("sources", []),
                        }
                    )
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Error while querying backend: {exc}")

    # Display chat history
    for item in reversed(st.session_state["chat_history"]):
        st.markdown(f"**You:** {item['question']}")
        st.markdown(f"**Assistant ({item['mode']}):** {item['answer']}")
        if item["sources"]:
            with st.expander("Sources"):
                st.json(item["sources"])
        st.markdown("---")


if __name__ == "__main__":
    main()