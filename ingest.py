"""
ingest.py

Run this ONCE (and again any time data/sample_notes.json changes) to build
the vector database that the app queries at runtime.

What it does:
1. Loads case notes from data/sample_notes.json
2. Splits each note into a LangChain Document, tagged with patient_id + date
   metadata (so we can filter retrieval to a single patient later)
3. Embeds each document using Gemini embeddings
4. Persists everything to a local ChromaDB folder (./chroma_db)
"""

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.docstore.document import Document

load_dotenv()

DATA_PATH = Path(__file__).parent / "data" / "sample_notes.json"
PERSIST_DIR = Path(__file__).parent / "chroma_db"


def load_documents() -> list[Document]:
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        patients = json.load(f)

    documents = []
    for patient in patients:
        for visit in patient["visits"]:
            documents.append(
                Document(
                    page_content=visit["note"],
                    metadata={
                        "patient_id": patient["patient_id"],
                        "patient_name": patient["patient_name"],
                        "date": visit["date"],
                    },
                )
            )
    return documents


def main():
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError(
            "GOOGLE_API_KEY not found. Copy .env.example to .env and add your key "
            "(get a free one at https://aistudio.google.com/app/apikey)."
        )

    documents = load_documents()
    print(f"Loaded {len(documents)} case note entries.")

    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

    print("Embedding and storing in ChromaDB (this calls the Gemini API)...")
    Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=str(PERSIST_DIR),
    )

    print(f"Done. Vector store persisted to {PERSIST_DIR}")


if __name__ == "__main__":
    main()
