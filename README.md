# CaseNotes Insights

A RAG-based (Retrieval-Augmented Generation) tool that helps clinical
providers quickly surface **patient concerns** and **non-continuation
(dropout) risk indicators** from case note history, instead of manually
re-reading every past visit note.

Built with: Flask, LangChain, ChromaDB, Google Gemini (`gemini-2.0-flash`) +
Gemini embeddings (`text-embedding-004`).

> ⚠️ Uses **synthetic** sample data only (`data/sample_notes.json`). This is
> a portfolio/demo project — do not connect it to real patient data without
> proper HIPAA-compliant infrastructure, access controls, and clinical
> oversight.

## How it works

1. Case notes are chunked and embedded, then stored in a local ChromaDB
   vector store (`chroma_db/`).
2. When a provider asks a question about a specific patient, the app
   retrieves only that patient's most relevant notes (filtered by
   `patient_id` metadata).
3. Gemini is given ONLY those retrieved notes and asked to summarize
   concerns/continuation risk — it is explicitly instructed not to invent
   information beyond what's in the notes (this is what "grounding" means
   in RAG, and it's what keeps the answers honest).

## Setup (VS Code / local machine)

### 1. Clone / open the folder in VS Code

### 2. Create a virtual environment
```bash
python -m venv venv
```
Activate it:
- **Windows:** `venv\Scripts\activate`
- **Mac/Linux:** `source venv/bin/activate`

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add your Google (Gemini) API key
```bash
cp .env.example .env
```
Open `.env` and paste your key from https://aistudio.google.com/app/apikey
into `GOOGLE_API_KEY=`. This is the same free-tier Gemini API you likely
already used for TextifyAI.

> Note: Gemini's free tier has rate limits (requests per minute), not a hard
> cost — if you hit a `ResourceExhausted` error while testing, wait a
> minute and retry. It should comfortably handle the small sample dataset
> and a normal amount of interview-demo testing.

### 5. Build the vector store (run once)
```bash
python ingest.py
```
You should see `Loaded 10 case note entries.` and a confirmation that the
`chroma_db/` folder was created.

### 6. Run the app
```bash
python app.py
```
Open **http://127.0.0.1:5000** in your browser.

### 7. Try it
- Select "Riya Sharma"
- Ask: *"Has this patient shown any signs of disengaging from care?"*
- It should surface the missed appointment, the "not sure this is helping"
  comment, and the questioning of continued sessions — grounded in the
  actual retrieved notes, which you can expand and check under "Source
  notes used."

## Project structure
```
casenotes-insights/
├── app.py              # Flask routes
├── rag_pipeline.py      # Retrieval + prompt + Gemini call (core RAG logic)
├── ingest.py             # One-time script: embeds notes into ChromaDB
├── data/
│   └── sample_notes.json # Synthetic patient case notes
├── templates/
│   ├── index.html
│   └── setup_error.html
├── static/
│   └── style.css
├── requirements.txt
└── .env.example
```

## Extending this for interviews / your own use
- **Swap in your own notes**: edit `data/sample_notes.json` following the
  same structure, then re-run `python ingest.py`.
- **Add voice input**: OpenAI Whisper can transcribe an uploaded audio file
  to text, which then gets passed as the `question` — this was intentionally
  left out of v1 to keep the RAG pipeline the focus, but it's a natural
  next step once the core flow is solid.
- **Talking points for interviews**: be ready to explain *why* RAG is used
  here instead of just asking Gemini directly (grounding — it prevents the
  model from inventing clinical details that aren't in the actual notes),
  and what the `patient_id` metadata filter is protecting against
  (one patient's notes leaking into another patient's answer).

## Known limitations (be upfront about these if asked)
- No authentication/user accounts — anyone running the app locally sees all
  patients. A real deployment would need proper access control per provider.
- ChromaDB here runs locally/embedded — a production version would need a
  hosted vector DB and proper backup/persistence strategy.
- No conversation memory — each question is independent; it doesn't
  remember earlier questions in the same session.
