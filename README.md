# Chat with your PDF — RAG demo

Flow: PDF → chunks → embeddings → ChromaDB → retrieve → LLM answer

## Setup

```bash
cd rag-pdf
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then edit .env and add your key
```

Place your PDF at `rag-pdf/sample.pdf`.

## Run

```bash
python app.py
```

Then type a question, e.g. `Summarize the chapter on Making Simple Decisions`
