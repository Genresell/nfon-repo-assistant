from typing import List, Dict, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from neo4j import GraphDatabase
from neo4j.exceptions import CypherSyntaxError
import chromadb

from openai import OpenAI

from config import (
    NEO4J_URI,
    NEO4J_USER,
    NEO4J_PASSWORD,
    VECTOR_DB_DIR,
    OPENAI_API_KEY,
    OPENAI_MODEL,
)
from ingestion import ingest_repo, RepoInfo

# ----- FastAPI App -----
app = FastAPI(title="Repo Assistant Backend")

# ----- OpenAI Client -----
client = OpenAI(api_key=OPENAI_API_KEY)

# ----- Neo4j & Chroma Setup -----
neo4j_driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
chroma_client = chromadb.PersistentClient(path=str(VECTOR_DB_DIR))
collection = chroma_client.get_or_create_collection("repos")

# Simple in-memory registry of ingested repos
REPOS_REGISTRY: Dict[str, Dict] = {}


# ====== Request Models ======

class IngestRequest(BaseModel):
    repo_url: str
    name: Optional[str] = None


class ChatRequest(BaseModel):
    repo_id: str
    message: str
    session_id: Optional[str] = None


# ====== Helper: Clean Cypher from LLM ======

def clean_cypher(raw: str) -> str:
    """
    Clean LLM output so Neo4j receives pure Cypher:
    - Remove ```...``` fences
    - Remove optional 'cypher' language tag
    - Strip whitespace
    """
    text = raw.strip()

    # If it contains code fences, keep only inside the first/last fence
    if "```" in text:
        parts = text.split("```")
        # typical pattern: ```cypher\nMATCH...\n```
        # parts[1] should be "cypher\nMATCH..." or "MATCH..."
        if len(parts) >= 2:
            text = parts[1].strip()
        # If there's still another fence, strip everything after it
        if "```" in text:
            text = text.split("```")[0].strip()

    # Remove leading 'cypher' tag if present
    if text.lower().startswith("cypher"):
        text = text[len("cypher"):].strip()

    return text


# ====== Classifier (can keep or later replace with heuristics) ======

def classify_question(message: str) -> str:
    """
    Use LLM to classify question type:
    - GRAPH_METADATA (authors, commits, files, endpoints, history)
    - CODE_SEMANTICS (how code works, logic, behavior, architecture)
    """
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
    resp = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    result = resp.choices[0].message.content.strip()
    if "GRAPH" in result.upper():
        return "GRAPH_METADATA"
    return "CODE_SEMANTICS"


# ====== Cypher Generation ======

def generate_cypher(repo_id: str, question: str) -> str:
    """
    Generate a Cypher query for Neo4j using LLM.
    The query MUST filter by repo_id using $repo_id parameter.
    """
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
- RETURN a small, useful set of columns (e.g. file paths, endpoints, authors).

VERY IMPORTANT:
- Return ONLY a valid Cypher query as plain text.
- Do NOT wrap the query in ``` code fences.
- Do NOT prefix with "cypher" or any other language tag.
- Do NOT add any explanations before or after the query.

User question:
{question}
"""
    resp = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    raw_query = resp.choices[0].message.content.strip()
    return clean_cypher(raw_query)


# ====== Neo4j Execution ======

def run_cypher(cypher: str, repo_id: str) -> List[Dict]:
    """
    Run a Cypher query safely against Neo4j.
    Logs the query and catches syntax errors.
    """
    cypher_clean = clean_cypher(cypher)

    print("\n=== Running Cypher ===")
    print(cypher_clean)
    print("======================\n")
    try:
        with neo4j_driver.session() as session:
            result = session.run(cypher_clean, repo_id=repo_id)
            rows = [r.data() for r in result]
            print(f"Returned {len(rows)} rows from Neo4j")
            return rows
    except CypherSyntaxError as e:
        print("Cypher syntax error:", e)
        return []
    except Exception as e:
        print("Neo4j error:", e)
        return []


# ====== Graph Answer Explanation ======

def explain_graph_answer(question: str, rows: List[Dict]) -> str:
    """
    Use LLM to turn raw Neo4j rows into a natural language answer.
    """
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
    resp = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    return resp.choices[0].message.content.strip()


# ====== RAG Answer ======

def rag_answer(repo_id: str, question: str) -> Dict:
    """
    RAG (Retrieval-Augmented Generation) over code/doc chunks.
    Uses ChromaDB with repo_id filter to retrieve relevant chunks,
    then LLM to explain based on provided context.
    """
    results = collection.query(
        query_texts=[question],
        n_results=10,
        where={"repo_id": repo_id},
    )

    docs = []
    metas = []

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
    resp = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.4,
    )
    answer = resp.choices[0].message.content.strip()

    sources = [
        {"file_path": m["file_path"], "chunk_index": m["chunk_index"]}
        for m in metas
    ] if metas else []

    return {"answer": answer, "sources": sources}


# ====== API Endpoints ======

@app.post("/ingest_repo")
def ingest_repo_endpoint(req: IngestRequest):
    """
    Ingest a GitHub repo: clone, build Neo4j graph, build embeddings.
    """
    repo_info = ingest_repo(req.repo_url, req.name)
    REPOS_REGISTRY[repo_info.repo_id] = {
        "repo_id": repo_info.repo_id,
        "name": repo_info.name,
        "url": repo_info.url,
    }
    return {"status": "ok", "repo_id": repo_info.repo_id}


@app.get("/repos")
def list_repos():
    """
    Return the list of ingested repos known to this backend.
    """
    return list(REPOS_REGISTRY.values())


@app.post("/chat")
def chat(req: ChatRequest):
    """
    Main chat endpoint:
    - Classifies question type
    - If GRAPH_METADATA: try Neo4j (graph); fallback to RAG if graph fails
    - If CODE_SEMANTICS: use RAG directly
    """
    if req.repo_id not in REPOS_REGISTRY:
        raise HTTPException(status_code=400, detail="Unknown repo_id. Ingest it first.")

    qtype = classify_question(req.message)

    if qtype == "GRAPH_METADATA":
        cypher = generate_cypher(req.repo_id, req.message)
        rows = run_cypher(cypher, req.repo_id)

        # Fallback to RAG if graph query failed or returned no data
        if not rows:
            result = rag_answer(req.repo_id, req.message)
            result["mode"] = "rag_fallback"
            return result

        answer = explain_graph_answer(req.message, rows)
        return {"answer": answer, "sources": rows, "mode": "graph"}

    # Default path: RAG over code for semantic questions
    result = rag_answer(req.repo_id, req.message)
    result["mode"] = "rag"
    return result