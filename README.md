# Job-Candidate RAG Matching System

An AI-powered recruitment matching engine that semantically matches 
job descriptions to candidate profiles using embeddings and cosine similarity.

## How It Works

1. Job descriptions and candidate profiles are converted to embeddings 
   using Sentence Transformers
2. Cosine similarity scores are computed between job and candidate embeddings
3. Candidates are ranked by relevance and returned via a REST API

## Tech Stack

- Python 3.11
- Sentence Transformers (all-MiniLM-L6-v2)
- FastAPI
- ChromaDB (next phase)
- AWS SageMaker (deployment phase)

## Run Locally

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

## API Usage

```bash
curl -X POST "http://127.0.0.1:8000/match" \
-H "Content-Type: application/json" \
-d '{"job_description": "Looking for ML engineer with Python and AWS"}'
```

## Sample Response

```json
{
  "matches": [
    {"name": "Alice", "score": 0.53},
    {"name": "Bob", "score": 0.47}
  ]
}
```