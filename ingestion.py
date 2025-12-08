"""
ingestion.py

Responsibilities:
- Clone a GitHub repository locally
- Build a Neo4j knowledge graph (Repo, File, Commit, Author, Endpoint)
- Build embeddings and persist them in ChromaDB

This module does NOT know about FastAPI or Streamlit.
It exposes a RepoIngestionService that can be composed by the backend.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, Iterable, List

import git
from neo4j import Driver
import chromadb
from chromadb import PersistentClient
from sentence_transformers import SentenceTransformer

from config import SETTINGS

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RepoInfo:
    """Metadata about an ingested repository."""
    repo_id: str
    name: str
    url: str
    local_path: Path


class RepoIngestionService:
    """
    Orchestrates repository ingestion:
    - Cloning
    - Graph construction (Neo4j)
    - Embedding construction (ChromaDB)
    """

    def __init__(
        self,
        neo4j_driver: Driver,
        chroma_client: PersistentClient,
        repos_root: Optional[Path] = None,
    ) -> None:
        """
        Parameters
        ----------
        neo4j_driver : Driver
            Neo4j driver instance.
        chroma_client : PersistentClient
            ChromaDB persistent client.
        repos_root : Path, optional
            Root folder where repos will be cloned. Defaults to ./repos.
        """
        self._neo4j_driver = neo4j_driver
        self._collection = chroma_client.get_or_create_collection("repos")
        # Use embedding model name from SETTINGS
        self._embedding_model = SentenceTransformer(SETTINGS.embedding_model_name)
        self._repos_root = (repos_root or Path("repos")).absolute()
        self._repos_root.mkdir(parents=True, exist_ok=True)

    # ---------- Public API ----------

    def ingest_repo(self, repo_url: str, name: Optional[str] = None) -> RepoInfo:
        """
        High-level ingestion:
        - Clone repo (or pull latest if already cloned)
        - Build knowledge graph in Neo4j
        - Build vector embeddings in ChromaDB

        Returns
        -------
        RepoInfo
            Information about the ingested repository.
        """
        repo_info = self._clone_repo(repo_url, name)
        logger.info("Cloned repo %s to %s", repo_info.repo_id, repo_info.local_path)

        self._build_knowledge_graph(repo_info)
        logger.info("Built Neo4j graph for %s", repo_info.repo_id)

        self._build_embeddings(repo_info)
        logger.info("Built embeddings for %s", repo_info.repo_id)

        return repo_info

    # ---------- Cloning ----------

    def _clone_repo(self, repo_url: str, display_name: Optional[str]) -> RepoInfo:
        """
        Clone or reuse an existing local checkout of the repository.
        repo_id is derived from the GitHub "owner/name" pattern.
        """
        repo_id = self._derive_repo_id(repo_url)
        repo_path = self._repos_root / repo_id

        if repo_path.exists():
            logger.info("Repo %s already exists locally at %s, pulling latest", repo_id, repo_path)
            repo = git.Repo(repo_path)
            repo.remotes.origin.pull()
        else:
            logger.info("Cloning repo %s to %s", repo_url, repo_path)
            git.Repo.clone_from(repo_url, repo_path)

        name = display_name or repo_id
        return RepoInfo(
            repo_id=repo_id,
            name=name,
            url=repo_url,
            local_path=repo_path,
        )

    @staticmethod
    def _derive_repo_id(repo_url: str) -> str:
        """
        Convert GitHub URL to a stable repo_id, e.g.
        https://github.com/NFON-AG/Service-Portal-API.git -> NFON-AG/Service-Portal-API
        """
        stripped = repo_url.rstrip("/").removesuffix(".git")
        parts = stripped.split("/")
        if len(parts) < 2:
            raise ValueError(f"Cannot derive repo_id from URL: {repo_url}")
        owner, repo = parts[-2], parts[-1]
        return f"{owner}/{repo}"

    # ---------- Knowledge Graph ----------

    def _build_knowledge_graph(self, repo_info: RepoInfo) -> None:
        """
        Build or update the Neo4j knowledge graph for a repository.
        Creates Repo, File, Commit, Author nodes and their relationships.
        """
        from datetime import datetime

        with self._neo4j_driver.session() as session:
            # Repo node
            session.run(
                """
                MERGE (r:Repo {repo_id: $repo_id})
                SET r.name = $name, r.url = $url
                """,
                repo_id=repo_info.repo_id,
                name=repo_info.name,
                url=repo_info.url,
            )

            # File nodes
            for file_path in self._iter_source_files(repo_info.local_path):
                relative_path = str(file_path.relative_to(repo_info.local_path))
                language = file_path.suffix.lstrip(".").lower()

                session.run(
                    """
                    MATCH (r:Repo {repo_id: $repo_id})
                    MERGE (f:File {path: $path, repo_id: $repo_id})
                    SET f.language = $language
                    MERGE (r)-[:HAS_FILE]->(f)
                    """,
                    repo_id=repo_info.repo_id,
                    path=relative_path,
                    language=language,
                )

            # Commits & authors (simplified, limited for performance)
            repo = git.Repo(repo_info.local_path)
            for commit in repo.iter_commits(max_count=200):
                commit_date = datetime.fromtimestamp(commit.committed_date).isoformat()

                # Commit node
                session.run(
                    """
                    MATCH (r:Repo {repo_id: $repo_id})
                    MERGE (c:Commit {hash: $hash, repo_id: $repo_id})
                    SET c.message = $message, c.date = $date
                    MERGE (r)-[:HAS_COMMIT]->(c)
                    """,
                    repo_id=repo_info.repo_id,
                    hash=commit.hexsha,
                    message=commit.message[:500],
                    date=commit_date,
                )

                # Author node + relationship
                author_email = commit.author.email if commit.author else None
                author_name = commit.author.name if commit.author else None
                if author_email:
                    session.run(
                        """
                        MERGE (a:Author {email: $email})
                        SET a.name = COALESCE($name, a.name)
                        WITH a
                        MATCH (c:Commit {hash: $hash, repo_id: $repo_id})
                        MERGE (c)-[:AUTHORED_BY]->(a)
                        """,
                        repo_id=repo_info.repo_id,
                        hash=commit.hexsha,
                        email=author_email,
                        name=author_name,
                    )

                # Files touched by the commit (approximate, using stats)
                for file_path in commit.stats.files.keys():
                    session.run(
                        """
                        MATCH (c:Commit {hash: $hash, repo_id: $repo_id})
                        MATCH (f:File {path: $path, repo_id: $repo_id})
                        MERGE (c)-[:TOUCHED_FILE]->(f)
                        """,
                        repo_id=repo_info.repo_id,
                        hash=commit.hexsha,
                        path=file_path,
                    )

            # TODO: Endpoint extraction can be added here if needed

    @staticmethod
    def _iter_source_files(root: Path) -> Iterable[Path]:
        """
        Yield files that are likely to be useful as code/doc sources.
        """
        include_suffixes = {
            ".py", ".js", ".ts", ".tsx", ".java", ".cs", ".go",
            ".rb", ".php", ".rs", ".md", ".yaml", ".yml", ".json",
        }
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix.lower() in include_suffixes:
                yield path

    # ---------- Embeddings / RAG ----------

    def _build_embeddings(self, repo_info: RepoInfo) -> None:
        """
        Build vector embeddings for code/document chunks and store them in ChromaDB.
        """
        documents: List[str] = []
        metadatas: List[Dict] = []
        ids: List[str] = []

        for file_path in self._iter_source_files(repo_info.local_path):
            relative_path = str(file_path.relative_to(repo_info.local_path))
            try:
                text = file_path.read_text(encoding="utf-8", errors="ignore")
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to read file %s: %s", file_path, exc)
                continue

            chunks = self._chunk_text(text)
            for idx, chunk in enumerate(chunks):
                doc_id = f"{repo_info.repo_id}:{relative_path}:{idx}"
                documents.append(chunk)
                metadatas.append(
                    {
                        "repo_id": repo_info.repo_id,
                        "file_path": relative_path,
                        "chunk_index": idx,
                    }
                )
                ids.append(doc_id)

        if not documents:
            logger.warning("No documents to index for repo %s", repo_info.repo_id)
            return

        embeddings = self._embedding_model.encode(documents, show_progress_bar=True)

        self._collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids,
            embeddings=embeddings,
        )

    @staticmethod
    def _chunk_text(text: str, chunk_size: int = 800, overlap: int = 200) -> List[str]:
        """
        Simple sliding-window chunking for text.
        Splits on whitespace to approximate tokens.
        """
        tokens = text.split()
        if not tokens:
            return []

        chunks: List[str] = []
        start = 0
        while start < len(tokens):
            end = min(len(tokens), start + chunk_size)
            chunk = " ".join(tokens[start:end])
            chunks.append(chunk)
            if end == len(tokens):
                break
            start = end - overlap

        return chunks