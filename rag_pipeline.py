"""
rag_pipeline.py

Core RAG logic, kept separate from app.py so it can be tested or reused
(e.g. from a CLI or a notebook) without spinning up Flask.

Flow:
  1. Retrieve the k most relevant case-note chunks for a given patient
     (filtered by patient_id metadata) that match the provider's question.
  2. Build a grounded prompt: "Given ONLY these notes, answer this question."
  3. Call Gemini and return a structured-ish answer.

This is intentionally NOT using exec() or running any model-generated code -
Gemini only ever returns text here, which is the safe pattern for this kind
of tool.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma

load_dotenv()

PERSIST_DIR = Path(__file__).parent / "chroma_db"

SYSTEM_PROMPT = """You are a clinical case-note assistant. You help providers
quickly review a patient's history by summarizing two things from the
retrieved notes below:

1. Patient concerns - recurring issues, complaints, or risk signals the
   patient has raised across visits.
2. Non-continuation indicators - any signs the patient may disengage from
   care (missed appointments, expressed doubt about treatment, cost
   concerns, frustration, etc.).

Rules:
- Base your answer ONLY on the notes provided below. Do not invent details.
- If the notes don't contain enough information to answer, say so plainly.
- Be concise and use bullet points.
- This is a decision-support tool, not a diagnosis. Never suggest a
  diagnosis or treatment change - only summarize what is documented.
"""


def _get_vectorstore() -> Chroma:
    if not PERSIST_DIR.exists():
        raise RuntimeError(
            "No vector store found. Run `python ingest.py` first."
        )
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    return Chroma(persist_directory=str(PERSIST_DIR), embedding_function=embeddings)


def get_patient_insights(patient_id: str, question: str, k: int = 6) -> dict:
    """
    Retrieve relevant notes for a single patient and ask Gemini to summarize
    concerns and non-continuation risk based only on those notes.

    Returns a dict with the answer text and the source notes used, so the
    UI can show the provider exactly what the model was grounded in.
    """
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError(
            "GOOGLE_API_KEY not found. Copy .env.example to .env and add your key "
            "(get a free one at https://aistudio.google.com/app/apikey)."
        )

    vectorstore = _get_vectorstore()

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": k, "filter": {"patient_id": patient_id}}
    )
    retrieved_docs = retriever.invoke(question)

    if not retrieved_docs:
        return {
            "answer": "No case notes found for this patient.",
            "sources": [],
        }

    context = "\n\n".join(
        f"[{doc.metadata['date']}] {doc.page_content}" for doc in retrieved_docs
    )

    llm = ChatGoogleGenerativeAI(
    model="models/gemini-flash-latest",
    temperature=0.2
    )
    messages = [
        ("system", SYSTEM_PROMPT),
        (
            "human",
            f"Provider question: {question}\n\nRetrieved case notes:\n{context}",
        ),
    ]

    response = llm.invoke(messages)

    return {
        "answer": response.content,
        "sources": [
            {"date": doc.metadata["date"], "note": doc.page_content}
            for doc in retrieved_docs
        ],
    }


def list_patients() -> list[dict]:
    """Returns unique patient_id/name pairs currently in the vector store."""
    vectorstore = _get_vectorstore()
    all_docs = vectorstore.get()
    seen = {}
    for meta in all_docs["metadatas"]:
        seen[meta["patient_id"]] = meta["patient_name"]
    return [{"patient_id": pid, "patient_name": name} for pid, name in seen.items()]
