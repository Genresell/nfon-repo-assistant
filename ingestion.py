import os
import re
from pathlib import Path
from typing import Optional, List, Dict

from git import Repo
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer
import chromadb

from config import (
    REPOS_DIR,
    VECTOR_DB_DIR,
    NEO4J_URI,
    NEO4J_USER,
    NEO4J_PASSWORD,
    EMBEDDING_MODEL_NAME,
)


class RepoInfo:
    def __init__(self, url: str, name: Optional[str] = None):
        self.url = url
        self.name = name or self._derive_name(url)
        self.repo_id = self.name

    @staticmethod
    def _derive_name(url: str) -> str:
        # e.g. https://github.com/NFON-AG/CTI-API.git -> NFON-AG/CTI-API
        s = url.rstrip("/").replace(".git", "")
        return "/".join(s.split("/")[-2:])


def clone_repo(repo_info: RepoInfo) -> Path:
    target_dir = REPOS_DIR / repo_info.repo_id.replace("/", "__")
    if target_dir.exists():
        # Pull latest changes
        repo = Repo(target_dir)
        repo.remotes.origin.pull()
    else:
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        Repo.clone_from(repo_info.url, target_dir)
    return target_dir


def detect_language(file_path: Path) -> str:
    ext = file_path.suffix.lower()
    if ext == ".py":
        return "python"
    if ext in {".js", ".jsx"}:
        return "javascript"
    if ext in {".ts", ".tsx"}:
        return "typescript"
    if ext in {".java"}:
        return "java"
    if ext in {".md"}:
        return "markdown"
    return "other"


def parse_endpoints(file_path: Path) -> List[Dict]:
    """
    Very simple endpoint extractor.
    You can extend this to match your frameworks.
    """
    endpoints = []
    text = file_path.read_text(encoding="utf-8", errors="ignore")
    # Example: @app.get("/customers")
    pattern = r'@(app|router)\.(get|post|put|delete|patch)\("([^"]+)"'
    for m in re.finditer(pattern, text):
        method = m.group(2).upper()
        path = m.group(3)
        endpoints.append(
            {"method": method, "path": path, "file_path": str(file_path)}
        )
    return endpoints


def build_neo4j_graph(repo_info: RepoInfo, repo_dir: Path) -> None:
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    with driver.session() as session:
        # Create Repo node
        session.run(
            """
            MERGE (r:Repo {repo_id: $repo_id})
            SET r.name = $name, r.url = $url
            """,
            repo_id=repo_info.repo_id,
            name=repo_info.name,
            url=repo_info.url,
        )

        # Walk files
        for root, dirs, files in os.walk(repo_dir):
            for file in files:
                fp = Path(root) / file
                # Skip large/binary-ish files
                if fp.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".pdf"}:
                    continue

                rel_path = fp.relative_to(repo_dir).as_posix()
                language = detect_language(fp)

                session.run(
                    """
                    MATCH (r:Repo {repo_id: $repo_id})
                    MERGE (f:File {path: $path, repo_id: $repo_id})
                    SET f.language = $language
                    MERGE (r)-[:HAS_FILE]->(f)
                    """,
                    repo_id=repo_info.repo_id,
                    path=rel_path,
                    language=language,
                )

                # Optionally extract endpoints for API-like repos
                for ep in parse_endpoints(fp):
                    session.run(
                        """
                        MATCH (r:Repo {repo_id: $repo_id})
                        MATCH (f:File {path: $file_path, repo_id: $repo_id})
                        MERGE (e:Endpoint {
                            method: $method,
                            path: $path,
                            repo_id: $repo_id
                        })
                        MERGE (f)-[:DECLARES_ENDPOINT]->(e)
                        MERGE (r)-[:HAS_ENDPOINT]->(e)
                        """,
                        repo_id=repo_info.repo_id,
                        file_path=rel_path,
                        method=ep["method"],
                        path=ep["path"],
                    )

                # Git history per file: last commit & author
                try:
                    repo = Repo(repo_dir)
                    commits = list(repo.iter_commits(paths=str(rel_path), max_count=5))
                    for c in commits:
                        session.run(
                            """
                            MATCH (r:Repo {repo_id: $repo_id})
                            MATCH (f:File {path: $file_path, repo_id: $repo_id})
                            MERGE (cm:Commit {hash: $hash, repo_id: $repo_id})
                            SET cm.message = $message, cm.date = $date
                            MERGE (r)-[:HAS_COMMIT]->(cm)
                            MERGE (cm)-[:TOUCHED_FILE]->(f)
                            MERGE (a:Author {email: $email})
                            SET a.name = $author
                            MERGE (cm)-[:AUTHORED_BY]->(a)
                            """,
                            repo_id=repo_info.repo_id,
                            file_path=rel_path,
                            hash=str(c.hexsha),
                            message=c.message.strip(),
                            date=c.committed_datetime.isoformat(),
                            email=c.author.email,
                            author=c.author.name,
                        )
                except Exception:
                    # If git parsing fails, just skip commit data
                    pass

    driver.close()


def chunk_file(text: str, max_chars: int = 1500) -> List[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + max_chars
        chunk = text[start:end]
        chunks.append(chunk)
        start = end
    return chunks


def build_embeddings(repo_info: RepoInfo, repo_dir: Path) -> None:
    # Create / load ChromaDB collection
    client = chromadb.PersistentClient(path=str(VECTOR_DB_DIR))
    collection = client.get_or_create_collection("repos")

    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    docs = []
    metadatas = []
    ids = []

    for root, dirs, files in os.walk(repo_dir):
        for file in files:
            fp = Path(root) / file
            if fp.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".pdf"}:
                continue

            rel_path = fp.relative_to(repo_dir).as_posix()
            try:
                text = fp.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue

            for i, chunk in enumerate(chunk_file(text)):
                doc_id = f"{repo_info.repo_id}:{rel_path}:{i}"
                docs.append(chunk)
                metadatas.append(
                    {
                        "repo_id": repo_info.repo_id,
                        "file_path": rel_path,
                        "chunk_index": i,
                    }
                )
                ids.append(doc_id)

    if docs:
        embeddings = model.encode(docs).tolist()
        collection.add(
            documents=docs,
            metadatas=metadatas,
            ids=ids,
            embeddings=embeddings,
        )


def ingest_repo(url: str, name: Optional[str] = None) -> RepoInfo:
    repo_info = RepoInfo(url=url, name=name)
    repo_dir = clone_repo(repo_info)
    build_neo4j_graph(repo_info, repo_dir)
    build_embeddings(repo_info, repo_dir)
    return repo_info


if __name__ == "__main__":
    # Quick manual test
    test_url = "https://github.com/NFON-AG/Service-Portal-API.git"
    ingest_repo(test_url)
    print("Ingestion complete.")