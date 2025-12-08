"""
backend.py

Responsibilities:
- Expose HTTP API for:
  - /ingest_repo
  - /repos
  - /chat
- Wire together ingestion, graph QA, RAG QA, and routing services.

Business logic lives in service classes to follow SOLID principles.
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional

import chromadb
from chromadb import PersistentClient
from fastapi import FastAPI, HTTPException
from neo4j import GraphDatabase, Driver
from neo4j.exceptions import CypherSyntaxError
from openai import OpenAI
from pydantic import BaseModel

from config import SETTINGS
from ingestion import RepoIngestionService, RepoInfo


# ---------- Models ----------

class QuestionType(str, Enum):
    GRAPH_METADATA = "GRAPH_METADATA"
    CODE_SEMANTICS = "CODE_SEMANTICS"


class IngestRequest(BaseModel):
    repo_url: str
    name: Optional[str] = None


class ChatRequest(BaseModel):
    repo_id: str
    message: str
    session_id: Optional[str] = None


# ---------- LLM Wrapper ----------

class LLMClient:
    """
    Thin wrapper around OpenAI client to centralize model usage.
    """

    def __init__(self, api_key: str, model: str) -> None:
        self._client = OpenAI(api_key=api_key)
        self._model = model

    def chat(self, prompt: str, temperature: float = 0.0) -> str:
        """
        Single-turn chat where we send a single user message with a prompt.
        """
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
        )
        return response.choices[0].message.content.strip()


# ---------- Services ----------

class QuestionClassifier:
    """
    Decide whether a question is better answered by the KG or RAG.

    This can be LLM-based, heuristic, or a mix.
    """

    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    def classify(self, message: str) -> QuestionType:
        prompt = f"""
You are a classifier. Classify the user's question into one of:
- GRAPH_METADATA
- CODE_SEMANTICS

GRAPH_METADATA: questions about authors, commits, history, lists of files,
endpoints, contributors, and other structural or repository-level information.

CODE_SEMANTICS: questions about how the code behaves, how functions or APIs work,
business logic, or code-level explanations.

Question: {message}

Return only one label: GRAPH_METADATA or CODE_SEMANTICS.
"""
        result = self._llm.chat(prompt, temperature=0.0).upper()
        return QuestionType.GRAPH_METADATA if "GRAPH" in result else QuestionType.CODE_SEMANTICS


class GraphQAService:
    """
    Handle KG-based question answering using Neo4j.
    """

    def __init__(self, driver: Driver, llm: LLMClient) -> None:
        self._driver = driver
        self._llm = llm

    @staticmethod
    def _clean_cypher(raw: str) -> str:
        """
        Remove markdown fences / language tags from LLM output.
        """
        text = raw.strip()

        if "```" in text:
            parts = text.split("```")
            if len(parts) >= 2:
                text = parts[1].strip()
            if "```" in text:
                text = text.split("```")[0].strip()

        if text.lower().startswith("cypher"):
            text = text[len("cypher"):].strip()

        return text

    def _generate_cypher(self, repo_id: str, question: str) -> str:
        schema = """
Nodes:
- Repo(repo_id, name, url)
- File(path, language, repo_id)
- Endpoint(method, path, repo_id)
- Commit(hash, message, date, repo_id)
- Author(name, email)

Relationships:
- (Repo)-[:HAS_FILE]->(File)
- (Repo)-[:HAS_ENDPOINT]->(Endpoint)
- (Repo)-[:HAS_COMMIT]->(Commit)
- (File)-[:DECLARES_ENDPOINT]->(Endpoint)
- (Commit)-[:TOUCHED_FILE]->(File)
- (Commit)-[:AUTHORED_BY]->(Author)
"""

        prompt = f"""
You write Cypher queries for a Neo4j database.

Schema:
{schema}

Rules:
- Always begin with: MATCH (r:Repo {{repo_id: $repo_id}})
- Use ONLY the relationships defined in the schema.
- Use simple MATCH / OPTIONAL MATCH / WHERE / RETURN clauses.
- Do NOT use subqueries, APOC, procedures or advanced features.
- Do NOT invent properties that are not in the schema.
- Use $repo_id as a parameter, do NOT inline the repo id.
- RETURN a small, useful set of columns.

VERY IMPORTANT:
- Return ONLY a valid Cypher query as plain text.
- Do NOT wrap the query in ``` code fences.
- Do NOT prefix with "cypher" or any other language tag.
- Do NOT add any explanations.

User question:
{question}
"""
        raw_query = self._llm.chat(prompt, temperature=0.0)
        return self._clean_cypher(raw_query)

    def _run_cypher(self, cypher: str, repo_id: str) -> List[Dict]:
        query = self._clean_cypher(cypher)
        print("\n=== Running Cypher ===")
        print(query)
        print("======================\n")
        try:
            with self._driver.session() as session:
                result = session.run(query, repo_id=repo_id)
                rows = [r.data() for r in result]
                print(f"Returned {len(rows)} rows from Neo4j")
                return rows
        except CypherSyntaxError as exc:
            print("Cypher syntax error:", exc)
            return []
        except Exception as exc:  # noqa: BLE001
            print("Neo4j error:", exc)
            return []

    def _explain_answer(self, question: str, rows: List[Dict]) -> str:
        prompt = f"""
You are assisting a developer in understanding a repository.

User question:
{question}

Data (rows from Neo4j):
{rows}

Explain the answer clearly based ONLY on this data.
Reference file paths, endpoints, authors, or commits if present.
If the data looks incomplete, mention that gently.
"""
        return self._llm.chat(prompt, temperature=0.3)

    def answer(self, repo_id: str, question: str) -> Optional[Dict]:
        """
        Try to answer using the graph.
        Returns a dict with answer and sources, or None if no data.
        """
        cypher = self._generate_cypher(repo_id, question)
        rows = self._run_cypher(cypher, repo_id)

        if not rows:
            return None

        answer = self._explain_answer(question, rows)
        return {"answer": answer, "sources": rows}


class RagQAService:
    """
    Handle RAG-based question answering using ChromaDB + LLM.
    """

    def __init__(self, collection: chromadb.Collection, llm: LLMClient) -> None:
        self._collection = collection
        self._llm = llm

    def answer(self, repo_id: str, question: str) -> Dict:
        results = self._collection.query(
            query_texts=[question],
            n_results=10,
            where={"repo_id": repo_id},
        )

        docs: List[str] = []
        metas: List[Dict] = []

        if results.get("documents") and results["documents"][0]:
            docs = results["documents"][0]
            metas = results["metadatas"][0]

        if docs:
            context = "\n\n---\n\n".join(
                f"File: {m['file_path']} (chunk {m['chunk_index']})\n{d}"
                for d, m in zip(docs, metas)
            )
        else:
            context = "NO_CONTEXT"

        prompt = f"""
You are an assistant helping a developer understand an internal codebase.

You are given some code and documentation snippets from the repository
as context. Your task is to answer the developer's question as helpfully
and accurately as possible.

Guidelines:
- Use the provided context as your main source of truth.
- It is okay to INFER what the repository does from:
  - file and folder names,
  - function and class names,
  - comments and docstrings,
  - API endpoints and routes.
- For high-level questions like "What does this repository do?",
  synthesize an overview from the context even if it is not written
  in a single sentence.
- Only say "I am not sure" if there is truly no relevant context at all.

Question:
{question}

Context from the repository:
{context}
"""
        answer_text = self._llm.chat(prompt, temperature=0.4)

        sources = [
            {"file_path": m["file_path"], "chunk_index": m["chunk_index"]}
            for m in metas
        ] if metas else []

        return {"answer": answer_text, "sources": sources}


class ChatService:
    """
    Orchestrates classification, GraphQA, and RAGQA.
    """

    def __init__(
        self,
        classifier: QuestionClassifier,
        graph_qa: GraphQAService,
        rag_qa: RagQAService,
    ) -> None:
        self._classifier = classifier
        self._graph_qa = graph_qa
        self._rag_qa = rag_qa

    def answer(self, repo_id: str, message: str) -> Dict:
        qtype = self._classifier.classify(message)

        if qtype == QuestionType.GRAPH_METADATA:
            graph_result = self._graph_qa.answer(repo_id, message)
            if graph_result is not None:
                graph_result["mode"] = "graph"
                return graph_result

            # Fallback case
            rag_result = self._rag_qa.answer(repo_id, message)
            rag_result["mode"] = "rag_fallback"
            return rag_result

        # Default: RAG
        rag_result = self._rag_qa.answer(repo_id, message)
        rag_result["mode"] = "rag"
        return rag_result


# ---------- App Wiring ----------

app = FastAPI(title="Repo Assistant Backend")

# Shared infrastructure
_neo4j_driver: Driver = GraphDatabase.driver(
    SETTINGS.neo4j_uri,
    auth=(SETTINGS.neo4j_user, SETTINGS.neo4j_password),
)
_chroma_client: PersistentClient = chromadb.PersistentClient(path=str(SETTINGS.vector_db_dir))
_collection = _chroma_client.get_or_create_collection("repos")
_llm_client = LLMClient(api_key=SETTINGS.openai_api_key, model=SETTINGS.openai_model)

# Services
_ingestion_service = RepoIngestionService(
    neo4j_driver=_neo4j_driver,
    chroma_client=_chroma_client,
)
_classifier = QuestionClassifier(llm=_llm_client)
_graph_qa = GraphQAService(driver=_neo4j_driver, llm=_llm_client)
_rag_qa = RagQAService(collection=_collection, llm=_llm_client)
_chat_service = ChatService(
    classifier=_classifier,
    graph_qa=_graph_qa,
    rag_qa=_rag_qa,
)

# Simple in-memory repo registry
REPOS_REGISTRY: Dict[str, Dict] = {}


@app.on_event("shutdown")
def _shutdown_event() -> None:
    _neo4j_driver.close()


# ---------- Endpoints ----------

@app.post("/ingest_repo")
def ingest_repo_endpoint(req: IngestRequest) -> Dict:
    """
    Ingest a GitHub repo: clone, build Neo4j graph, build embeddings.
    """
    repo_info: RepoInfo = _ingestion_service.ingest_repo(req.repo_url, req.name)
    REPOS_REGISTRY[repo_info.repo_id] = {
        "repo_id": repo_info.repo_id,
        "name": repo_info.name,
        "url": repo_info.url,
    }
    return {"status": "ok", "repo_id": repo_info.repo_id}


@app.get("/repos")
def list_repos() -> List[Dict]:
    """
    Return the list of ingested repos known to this backend.
    """
    return list(REPOS_REGISTRY.values())


@app.post("/chat")
def chat(req: ChatRequest) -> Dict:
    """
    Main chat endpoint:
    - Classifies question type
    - If GRAPH_METADATA: try Neo4j (graph); fallback to RAG if graph fails
    - If CODE_SEMANTICS: use RAG directly
    """
    if req.repo_id not in REPOS_REGISTRY:
        raise HTTPException(status_code=400, detail="Unknown repo_id. Ingest it first.")

    return _chat_service.answer(req.repo_id, req.message)